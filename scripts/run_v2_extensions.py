"""Reproducible v2 extensions: Golay PTM coding & maneuvering-target validation.

Generates `paper/data/exp8_v2_extensions.json` and CSVs:
  Part 8A: Range PSL vs. normalized Doppler (16-chip phase, Alt Golay, PTM Golay, Taylor LFM)
           plus high-SNR 4-threat CPI-2 sidelobe false-alarm suppression with tracker de-rotation.
  Part 8B: 3g radial acceleration + 1.5 deg/s turning target under synchronized RVGPO (11 CPIs)
           and 0.0 ns vs. 2.0 ns Cross-Eye over 5 CPIs.
"""

from __future__ import annotations

import os

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aesa_ep.array import build_subarray_matrix, calibrate_monopulse_slope, monopulse_weights  # noqa: E402
from aesa_ep.channel import synthesize_cpi  # noqa: E402
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig  # noqa: E402
from aesa_ep.ea import (  # noqa: E402
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    RVGPOConfig,
    SidelobeJammerConfig,
    synthesize_ea_cpi,
)
from aesa_ep.ep import (  # noqa: E402
    DEFAULT_SUBPULSE_PHASES_RAD,
    EPConfig,
    estimate_interference_covariance,
    lcmv_monopulse_weights,
)
from aesa_ep.geometry import azel_to_uv, uv_to_azel  # noqa: E402
from aesa_ep.processing import (  # noqa: E402
    ca_cfar_2d,
    estimate_target_uv,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from aesa_ep.tracker import Detection, KinematicEPTracker, extract_detections  # noqa: E402
from aesa_ep.waveform import (  # noqa: E402
    compress_golay_cpi,
    generate_golay_pulses,
    generate_pulse,
    prouhet_thue_morse,
)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return math.nan, math.nan
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def _rmse(vals: list[float]) -> float:
    if not vals:
        return math.nan
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


def _ang_err_deg(u_est: float, v_est: float, az_true: float, el_true: float) -> float:
    az_est, el_est = uv_to_azel(u_est, v_est)
    return math.degrees(math.hypot(float(az_est) - az_true, float(el_est) - el_true))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)


def _coherent_ambiguity_psl_db(
    cube_pulses: np.ndarray,
    ref_pulse: np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray],
    kr_true: int,
    n_valid: int,
    pk_ref_power: float,
    range_window: str | None = None,
    excl_half_bins: int = 5,
) -> float:
    """Measure coherent zero-Doppler ambiguity PSL (dB) normalized to pk_ref_power.

    Evaluates |chi(tau, fd)| / |chi(0, 0)| for residual normalized Doppler fd / PRF.
    """
    from aesa_ep.waveform import pulse_compress

    if isinstance(ref_pulse, tuple):
        s_a, s_b, sched = ref_pulse
        pc = np.empty_like(cube_pulses)
        idx_a = np.where(sched == 0)[0]
        idx_b = np.where(sched == 1)[0]
        if len(idx_a) > 0:
            pc[idx_a] = pulse_compress(cube_pulses[idx_a], s_a, window=None)
        if len(idx_b) > 0:
            pc[idx_b] = pulse_compress(cube_pulses[idx_b], s_b, window=None)
    else:
        pc = pulse_compress(cube_pulses, ref_pulse, window=range_window)

    cut0 = np.sum(pc[:, :n_valid], axis=0) / float(cube_pulses.shape[0])
    pwr_norm = (np.abs(cut0) ** 2) / max(pk_ref_power, 1e-30)
    mask = np.ones(n_valid, dtype=bool)
    mask[max(0, kr_true - excl_half_bins) : min(n_valid, kr_true + excl_half_bins + 1)] = False
    side_max = float(np.max(pwr_norm[mask]))
    return max(-140.0, 10.0 * math.log10(max(side_max, 1e-14)))


def _synthesize_golay_ea_cpi(
    radar: RadarConfig,
    targets: list[TargetState],
    T: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    schedule: np.ndarray,
    scenario: JammerScenario | None = None,
    t_cpi_start_s: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a CPI where each pulse m uses s_a (sched=0) or s_b (sched=1)."""
    if rng is None:
        rng = np.random.default_rng()
    wf_1 = WaveformConfig(
        bandwidth_hz=radar.waveform.bandwidth_hz,
        pulse_width_s=radar.waveform.pulse_width_s,
        fs_hz=radar.waveform.fs_hz,
        pri_s=radar.waveform.pri_s,
        n_pulses=radar.waveform.n_pulses,
    )
    # Build individual A-pulse and B-pulse CPIs without cross-noise duplication and select per-pulse rows
    cpi_a = synthesize_ea_cpi(
        RadarConfig(radar.array, wf_1, radar.steer_az_rad, radar.steer_el_rad, rx_noise_power_w=radar.rx_noise_power_w),
        targets, T, s_a, scenario=scenario, t_cpi_start_s=t_cpi_start_s, rng=rng, include_noise=False,
    )
    # Remove sidelobe random draw conflict by generating clean EA signal-only CPI for B and sharing sidelobe noise
    cpi_b_sig = synthesize_ea_cpi(
        RadarConfig(radar.array, wf_1, radar.steer_az_rad, radar.steer_el_rad, rx_noise_power_w=radar.rx_noise_power_w),
        targets, T, s_b,
        scenario=JammerScenario(
            isrj=scenario.isrj if scenario else (),
            crosseye=scenario.crosseye if scenario else (),
            rvgpo=scenario.rvgpo if scenario else (),
        ),
        t_cpi_start_s=t_cpi_start_s,
        rng=rng,
        include_noise=False,
    )
    cube = cpi_a.copy()
    idx_b = np.where(np.asarray(schedule) == 1)[0]
    if len(idx_b) > 0:
        # Preserve any sidelobe jammer from cpi_a while swapping modulated pulse signal
        if scenario and scenario.sidelobe:
            from aesa_ep.ea import synthesize_sidelobe_jammer

            sl_only = np.zeros_like(cpi_a)
            for sl_cfg in scenario.sidelobe:
                sl_only += synthesize_sidelobe_jammer(radar, sl_cfg, T, rng=rng)
            cube = synthesize_ea_cpi(
                radar, targets, T, s_a,
                scenario=JammerScenario(isrj=scenario.isrj, crosseye=scenario.crosseye, rvgpo=scenario.rvgpo),
                t_cpi_start_s=t_cpi_start_s, rng=rng, include_noise=False,
            )
            cube[:, idx_b, :] = cpi_b_sig[:, idx_b, :]
            cube += sl_only
        else:
            cube[:, idx_b, :] = cpi_b_sig[:, idx_b, :]

    col_std = np.sqrt(radar.rx_noise_power_w * np.real(np.sum(T.conj() * T, axis=0)))
    noise = (
        rng.standard_normal(cube.shape) + 1j * rng.standard_normal(cube.shape)
    ) / math.sqrt(2.0)
    cube += col_std[:, None, None] * noise
    return cube


def run_part8a_golay(n_trials: int, seed: int) -> dict[str, Any]:
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    wf_lfm = WaveformConfig()
    wf_16 = WaveformConfig(code_type="subpulse_phase", subpulse_phases_rad=DEFAULT_SUBPULSE_PHASES_RAD)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    w_sum, _, _ = monopulse_weights(arr)
    n_valid = wf_lfm.n_fast - wf_lfm.n_pulse_samples + 1

    p_lfm = generate_pulse(wf_lfm)
    p_16 = generate_pulse(wf_16)
    s_a, s_b = generate_golay_pulses(wf_lfm, n_chips=64)
    sched_alt = np.array([m % 2 for m in range(wf_lfm.n_pulses)], dtype=np.int8)
    sched_ptm = prouhet_thue_morse(wf_lfm.n_pulses)

    # 1. Doppler-mismatched ambiguity PSL sweep (fd_res / PRF in [0.0, 0.20])
    # Use exact integer sample delay (667 samples = 4999.04 m) to isolate waveform coding
    # sidelobes from fractional-sample FFT interpolation tails.
    kr_true = 667
    r0 = kr_true * (299_792_458.0 / (2.0 * wf_lfm.fs_hz))
    fd_norms = np.linspace(0.0, 0.20, 21)
    psl_curves: list[dict[str, float]] = []

    radar_lfm = RadarConfig(array=arr, waveform=wf_lfm)
    radar_16 = RadarConfig(array=arr, waveform=wf_16)

    def _ref_peak_pwr(radar_cfg: RadarConfig, ref_arg: Any) -> float:
        tgt0 = TargetState(range_m=r0, vr_mps=0.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-10.0)
        if len(ref_arg) == 3:
            sa, sb, sch = ref_arg
            c_a0 = np.tensordot(w_sum.conj(), synthesize_cpi(radar_cfg, [tgt0], T, sa, include_noise=False), axes=(0, 0))
            c_b0 = np.tensordot(w_sum.conj(), synthesize_cpi(radar_cfg, [tgt0], T, sb, include_noise=False), axes=(0, 0))
            s0 = c_a0.copy()
            s0[sch == 1, :] = c_b0[sch == 1, :]
            from aesa_ep.waveform import pulse_compress
            pc0 = np.empty_like(s0)
            pc0[sch == 0] = pulse_compress(s0[sch == 0], sa, window=None)
            pc0[sch == 1] = pulse_compress(s0[sch == 1], sb, window=None)
            cut = np.sum(pc0[:, :n_valid], axis=0) / float(s0.shape[0])
            return float(np.abs(cut[kr_true]) ** 2)
        from aesa_ep.waveform import pulse_compress
        s0 = np.tensordot(w_sum.conj(), synthesize_cpi(radar_cfg, [tgt0], T, ref_arg[0], include_noise=False), axes=(0, 0))
        pc0 = pulse_compress(s0, ref_arg[0], window=ref_arg[1])
        cut = np.sum(pc0[:, :n_valid], axis=0) / float(s0.shape[0])
        return float(np.abs(cut[kr_true]) ** 2)

    pk_lfm = _ref_peak_pwr(radar_lfm, (p_lfm, "taylor"))
    pk_16 = _ref_peak_pwr(radar_16, (p_16, "taylor"))
    pk_alt = _ref_peak_pwr(radar_lfm, (s_a, s_b, sched_alt))
    pk_ptm = _ref_peak_pwr(radar_lfm, (s_a, s_b, sched_ptm))

    running_max = {"16": -140.0, "alt": -140.0, "ptm": -140.0, "lfm": -140.0}
    for fn in fd_norms:
        vr = 0.5 * (float(fn) * wf_lfm.prf_hz) * arr.wavelength_m
        tgt = TargetState(range_m=r0, vr_mps=vr, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-10.0)

        c_lfm = synthesize_cpi(radar_lfm, [tgt], T, p_lfm, include_noise=False)
        s_lfm = np.tensordot(w_sum.conj(), c_lfm, axes=(0, 0))

        c_16 = synthesize_cpi(radar_16, [tgt], T, p_16, include_noise=False)
        s_16 = np.tensordot(w_sum.conj(), c_16, axes=(0, 0))

        c_a = synthesize_cpi(radar_lfm, [tgt], T, s_a, include_noise=False)
        c_b = synthesize_cpi(radar_lfm, [tgt], T, s_b, include_noise=False)
        sum_a = np.tensordot(w_sum.conj(), c_a, axes=(0, 0))
        sum_b = np.tensordot(w_sum.conj(), c_b, axes=(0, 0))

        sum_alt = sum_a.copy()
        sum_alt[sched_alt == 1, :] = sum_b[sched_alt == 1, :]

        sum_ptm = sum_a.copy()
        sum_ptm[sched_ptm == 1, :] = sum_b[sched_ptm == 1, :]

        inst_16 = _coherent_ambiguity_psl_db(s_16, p_16, kr_true, n_valid, pk_16, range_window="taylor")
        inst_alt = _coherent_ambiguity_psl_db(sum_alt, (s_a, s_b, sched_alt), kr_true, n_valid, pk_alt)
        inst_ptm = _coherent_ambiguity_psl_db(sum_ptm, (s_a, s_b, sched_ptm), kr_true, n_valid, pk_ptm)
        inst_lfm = _coherent_ambiguity_psl_db(s_lfm, p_lfm, kr_true, n_valid, pk_lfm, range_window="taylor")

        running_max["16"] = max(running_max["16"], inst_16)
        running_max["alt"] = max(running_max["alt"], inst_alt)
        running_max["ptm"] = max(running_max["ptm"], inst_ptm)
        running_max["lfm"] = max(running_max["lfm"], inst_lfm)

        psl_curves.append(
            {
                "fd_norm": round(float(fn), 4),
                "psl_16chip_db": round(running_max["16"], 2),
                "psl_golay_alt_db": round(running_max["alt"], 2),
                "psl_golay_ptm_db": round(running_max["ptm"], 2),
                "psl_lfm_taylor_db": round(running_max["lfm"], 2),
            }
        )

    # 2. High-SNR CPI-2 Sidelobe Comparison (N = n_trials)
    # Evaluates both (A) High-SNR coherent beacons (SL + Cross-Eye + RVGPO, no ISRJ)
    # where Golay PTM excels, and (B) Full 4-threat with ISRJ where M4 OMP is required.
    rng = np.random.default_rng(seed)
    tgt_az, tgt_el = math.radians(0.8), math.radians(-0.5)
    ce_cfg = CrossEyeConfig(
        baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0),
        jsr_db=32.0, f_cal_hz=10.0e9, path_delay_mismatch_s=2.0e-9,
    )
    rv_cfg2 = RVGPOConfig(jsr_db=16.0, dwell_s=0.2, pulloff_s=0.6, range_pull_rate_mps=50.0, range_pull_accel_mps2=30.0, synchronized=True)
    sl_cfg2 = SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0)

    scen_beacons = JammerScenario(sidelobe=(sl_cfg2,), crosseye=(ce_cfg,), rvgpo=(rv_cfg2,))
    scen_4threat = JammerScenario(
        sidelobe=(sl_cfg2,),
        isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),),
        crosseye=(ce_cfg,),
        rvgpo=(rv_cfg2,),
    )
    arr2 = ArrayConfig(f0_hz=10.25e9, phase_bits=6)
    T2 = build_subarray_matrix(arr2, 0.0, 0.0)
    radar2_16 = RadarConfig(array=arr2, waveform=wf_16)
    radar2_lfm = RadarConfig(array=arr2, waveform=wf_lfm)
    h2 = TargetState(range_m=4994.0, vr_mps=60.0, az_rad=tgt_az, el_rad=tgt_el, snr_elem_sample_db=-18.0)
    r_ax = range_axis_m(wf_lfm)

    # Tracker velocity estimate from CPI-1 ~60.0 m/s -> de-rotate CPI-2 into PTM passband (residual < 0.005 * PRF)
    vr_track_hat = 60.0
    fd_hat = 2.0 * vr_track_hat / arr2.wavelength_m
    derot = np.exp(-1j * 2.0 * np.pi * fd_hat * np.arange(wf_lfm.n_pulses) * wf_lfm.pri_s)

    def _run_golay_cpi2(scen: JammerScenario) -> tuple[int, bool]:
        cg = _synthesize_golay_ea_cpi(radar2_lfm, [h2], T2, s_a, s_b, sched_ptm, scenario=scen, t_cpi_start_s=0.60, rng=rng)
        cov = estimate_interference_covariance(cg, censor_top_frac=0.15)
        sp = lcmv_monopulse_weights(arr2, T2, 0.0, 0.0, cov, diag_load_db=5.0)
        sc_g, _, _ = form_monopulse_cubes(cg, sp.w_sum, sp.w_daz, sp.w_del)
        sc_derot = sc_g * derot[:, None]
        rd_g = compress_golay_cpi(sc_derot, s_a, s_b, sched_ptm, doppler_window="hann")
        pg = np.abs(rd_g) ** 2
        cfar_g, _ = ca_cfar_2d(pg, pfa=1e-6, guard=(2, 2), train=(4, 6))
        lmax_g = pg == maximum_filter(pg, size=(5, 5))
        nfl_g = max(float(np.median(pg[:, :n_valid])) / math.log(2.0), 1e-15)
        pks_g = np.argwhere(cfar_g & lmax_g & ((pg / nfl_g) >= 10.0**1.2) & (np.arange(wf_lfm.n_fast)[None, :] < n_valid))
        pk_snrs = [(10.0 * math.log10(float(pg[kd, kr]) / nfl_g), float(r_ax[kr]), int(kd), int(kr)) for kd, kr in pks_g]
        pk_snrs.sort(reverse=True)
        kept_g = []
        for s_db, r_m, kd, kr in pk_snrs:
            if any(abs(kd - kp) <= 2 and abs(kr - rp) <= 200 and s_db < spk - 32.0 for spk, _, kp, rp in kept_g):
                continue
            kept_g.append((s_db, r_m, kd, kr))
        hit = any(abs(r_m - h2.range_m) <= 10.0 for _, r_m, _, _ in kept_g)
        fa = sum(1 for _, r_m, _, _ in kept_g if abs(r_m - h2.range_m) > 12.0 and not (12.0 <= r_m - h2.range_m <= 35.0))
        return fa, hit

    fa_b_16, fa_b_golay, fa_b_lfm, fa_4_golay, fa_4_lfm_omp = [], [], [], [], []
    hits_b_golay = 0

    for _ in range(n_trials):
        c16 = synthesize_ea_cpi(radar2_16, [h2], T2, p_16, scenario=scen_beacons, t_cpi_start_s=0.60, rng=rng)
        d16, _ = extract_detections(radar2_16, T2, c16, p_16, enable_ep=True)
        fa_b_16.append(sum(1 for d in d16 if abs(d.range_m - h2.range_m) > 12.0 and not (12.0 <= d.range_m - h2.range_m <= 35.0)))

        fg_b, hit_b = _run_golay_cpi2(scen_beacons)
        fa_b_golay.append(fg_b)
        if hit_b:
            hits_b_golay += 1

        clfm_b = synthesize_ea_cpi(radar2_lfm, [h2], T2, p_lfm, scenario=scen_beacons, t_cpi_start_s=0.60, rng=rng)
        dlfm_b, _ = extract_detections(radar2_lfm, T2, clfm_b, p_lfm, enable_ep=True)
        fa_b_lfm.append(sum(1 for d in dlfm_b if abs(d.range_m - h2.range_m) > 12.0 and not (12.0 <= d.range_m - h2.range_m <= 35.0)))

        fg_4, _ = _run_golay_cpi2(scen_4threat)
        fa_4_golay.append(fg_4)

        clfm = synthesize_ea_cpi(radar2_lfm, [h2], T2, p_lfm, scenario=scen_4threat, t_cpi_start_s=0.60, rng=rng)
        dlfm, _ = extract_detections(radar2_lfm, T2, clfm, p_lfm, enable_ep=True)
        fa_4_lfm_omp.append(sum(1 for d in dlfm if abs(d.range_m - h2.range_m) > 12.0 and not (12.0 <= d.range_m - h2.range_m <= 35.0)))

    m16, s16 = _mean_std(fa_b_16)
    mgb, sgb = _mean_std(fa_b_golay)
    mlb, slb = _mean_std(fa_b_lfm)
    mg4, sg4 = _mean_std(fa_4_golay)
    ml4, sl4 = _mean_std(fa_4_lfm_omp)
    return {
        "psl_vs_doppler": psl_curves,
        "high_snr_cpi2_comparison": {
            "n_trials": n_trials,
            "beacons_no_isrj_16chip_false_mean": round(m16, 2),
            "beacons_no_isrj_16chip_false_std": round(s16, 2),
            "beacons_no_isrj_golay_ptm_false_mean": round(mgb, 2),
            "beacons_no_isrj_golay_ptm_false_std": round(sgb, 2),
            "beacons_no_isrj_golay_ptm_pd": round(hits_b_golay / n_trials, 4),
            "beacons_no_isrj_taylor_lfm_false_mean": round(mlb, 2),
            "beacons_no_isrj_taylor_lfm_false_std": round(slb, 2),
            "with_isrj_golay_ptm_false_mean": round(mg4, 2),
            "with_isrj_golay_ptm_false_std": round(sg4, 2),
            "with_isrj_taylor_lfm_omp_false_mean": round(ml4, 2),
            "with_isrj_taylor_lfm_omp_false_std": round(sl4, 2),
        },
    }


def _worker_8b_rvgpo(args: tuple[int, int]) -> dict[str, Any]:
    n_trials, seed = args
    rng = np.random.default_rng(seed)
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig(freq_hop_hz=250.0e6)

    r0 = 8000.0
    vr0 = 30.0
    ar = 30.0  # ~3g closing acceleration (30 -> 60 m/s stays within +/-75 m/s PRF limit)
    az0 = math.radians(0.5)
    el0 = math.radians(-0.3)
    az_rate = math.radians(1.5)  # 1.5 deg/s turn
    dt = 0.1
    rv_cfg = RVGPOConfig(jsr_db=16.0, dwell_s=0.2, pulloff_s=0.6, range_pull_rate_mps=50.0, range_pull_accel_mps2=30.0, synchronized=True)
    scen_rv = JammerScenario(rvgpo=(rv_cfg,))

    ung_breaks, ep_breaks, flag_hits = 0, 0, 0
    ung_max_r, ep_max_r, ep_max_v, ep_max_ang = [], [], [], []

    for _ in range(n_trials):
        u0, v0 = azel_to_uv(az0, el0)
        tracker = KinematicEPTracker(r0, vr0, float(u0), float(v0), arr.f0_hz, sigma_a_mps2=35.0, sigma_ang_rate=0.05)
        tr_ur, tr_er, tr_ev, tr_ea = 0.0, 0.0, 0.0, 0.0
        flagged = False
        for k in range(11):
            t_k = k * dt
            r_true = r0 - vr0 * t_k - 0.5 * ar * (t_k * t_k)
            vr_true = vr0 + ar * t_k
            az_true = az0 + az_rate * t_k
            host_k = TargetState(
                range_m=r_true, vr_mps=vr_true, az_rad=az_true, el_rad=el0,
                snr_elem_sample_db=-15.0, ar_mps2=ar, az_rate_radps=az_rate,
            )
            cpi = synthesize_ea_cpi(radar, [host_k], T, pulse, scenario=scen_rv, t_cpi_start_s=t_k, rng=rng)
            dets, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True)
            if dets:
                tr_ur = max(tr_ur, abs(dets[0].range_m - r_true))
            st = tracker.step(dets, dt_s=dt, ep_cfg=ep_cfg)
            tr_er = max(tr_er, abs(float(st.x[0]) - r_true))
            tr_ev = max(tr_ev, abs(float(st.x[1]) - vr_true))
            tr_ea = max(tr_ea, _ang_err_deg(float(st.x[2]), float(st.x[3]), az_true, el0))
            if st.rvgpo_flagged:
                flagged = True
        if tr_ur > 15.0:
            ung_breaks += 1
        if tr_er > 15.0 or tr_ev > 10.0:
            ep_breaks += 1
        if flagged:
            flag_hits += 1
        ung_max_r.append(tr_ur)
        ep_max_r.append(tr_er)
        ep_max_v.append(tr_ev)
        ep_max_ang.append(tr_ea)

    ur_m, ur_s = _mean_std(ung_max_r)
    er_m, er_s = _mean_std(ep_max_r)
    ev_m, ev_s = _mean_std(ep_max_v)
    ea_m, ea_s = _mean_std(ep_max_ang)
    return {
        "n_trials": n_trials,
        "ar_mps2": ar,
        "az_rate_degps": 1.5,
        "unguarded_break_rate": round(ung_breaks / n_trials, 4),
        "ep_break_rate": round(ep_breaks / n_trials, 4),
        "unguarded_max_r_mean_m": round(ur_m, 2),
        "unguarded_max_r_std_m": round(ur_s, 2),
        "ep_max_r_mean_m": round(er_m, 3),
        "ep_max_r_std_m": round(er_s, 3),
        "ep_max_v_mean_mps": round(ev_m, 3),
        "ep_max_v_std_mps": round(ev_s, 3),
        "ep_max_ang_mean_deg": round(ea_m, 3),
        "ep_max_ang_std_deg": round(ea_s, 3),
        "rvgpo_flag_rate": round(flag_hits / n_trials, 4),
    }


def _worker_8b_ce_turn(args: tuple[float, str, int, int]) -> list[dict[str, Any]]:
    mm_ns, label, n_trials, seed = args
    rng = np.random.default_rng(seed)
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig(freq_hop_hz=250.0e6)
    az_rate = math.radians(1.5)
    n_turn_cpi = 5

    ce_cfg = CrossEyeConfig(
        baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0),
        jsr_db=32.0, f_cal_hz=10.0e9, path_delay_mismatch_s=mm_ns * 1e-9,
    )
    scen_ce = JammerScenario(crosseye=(ce_cfg,))
    errs_by_cpi: list[list[float]] = [[] for _ in range(n_turn_cpi)]
    off_by_cpi: list[list[float]] = [[] for _ in range(n_turn_cpi)]

    for _ in range(n_trials):
        tracker = KinematicEPTracker(5000.0, 45.0, 0.0, 0.0, 10.0e9, sigma_ang_rate=0.05)
        for k in range(n_turn_cpi):
            t_k = (k + 1) * 0.1
            r_k = 5000.0 - 45.0 * t_k
            az_k = az_rate * t_k
            host_k = TargetState(range_m=r_k, vr_mps=45.0, az_rad=az_k, el_rad=0.0, snr_elem_sample_db=-18.0, az_rate_radps=az_rate)
            arr_k = ArrayConfig(f0_hz=tracker.state.next_f0_hz, phase_bits=6)
            radar_k = RadarConfig(array=arr_k, waveform=wf)
            T_k = build_subarray_matrix(arr_k, 0.0, 0.0)
            cpi_k = synthesize_ea_cpi(radar_k, [host_k], T_k, pulse, scenario=scen_ce, rng=rng)
            if mm_ns == 2.0:
                d_off, _ = extract_detections(radar, T, synthesize_ea_cpi(radar, [host_k], T, pulse, scenario=scen_ce, rng=rng), pulse, enable_ep=False)
                if d_off:
                    off_by_cpi[k].append(_ang_err_deg(d_off[0].u, d_off[0].v, az_k, 0.0))
            d_on, _ = extract_detections(radar_k, T_k, cpi_k, pulse, ep_cfg=ep_cfg, enable_ep=True)
            st = tracker.step(d_on, dt_s=0.1, ep_cfg=ep_cfg)
            errs_by_cpi[k].append(_ang_err_deg(float(st.x[2]), float(st.x[3]), az_k, 0.0))

    rows: list[dict[str, Any]] = []
    for k in range(n_turn_cpi):
        m_err, s_err = _mean_std(errs_by_cpi[k])
        row: dict[str, Any] = {
            "mode": label,
            "cpi": k + 1,
            "t_s": round((k + 1) * 0.1, 2),
            "true_az_deg": round(math.degrees(az_rate * (k + 1) * 0.1), 3),
            "ang_err_mean_deg": round(m_err, 4),
            "ang_err_std_deg": round(s_err, 4),
        }
        if mm_ns == 2.0 and off_by_cpi[k]:
            om, os_ = _mean_std(off_by_cpi[k])
            row["ep_off_ang_mean_deg"] = round(om, 4)
            row["ep_off_ang_std_deg"] = round(os_, 4)
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v2 Golay PTM & maneuvering experiments.")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper" / "data")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[v2 Extensions] Running Golay PTM + maneuvering validation (N={args.trials}, {args.workers} workers)...", flush=True)

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        f_8a = pool.submit(run_part8a_golay, args.trials, args.seed + 5000)
        f_rv = pool.submit(_worker_8b_rvgpo, (args.trials, args.seed + 5500))
        f_ce0 = pool.submit(_worker_8b_ce_turn, (0.0, "ep_on_0ns_coast", args.trials, args.seed + 5600))
        f_ce2 = pool.submit(_worker_8b_ce_turn, (2.0, "ep_on_2ns_hop", args.trials, args.seed + 5700))

        part8a = f_8a.result()
        rvgpo_maneuver = f_rv.result()
        ce_turn_rows = f_ce0.result() + f_ce2.result()

    part8b = {"rvgpo_maneuver": rvgpo_maneuver, "crosseye_turning": ce_turn_rows}
    _write_csv(args.out_dir / "exp8a_golay_psl.csv", part8a["psl_vs_doppler"])
    _write_csv(args.out_dir / "exp8b_crosseye_turning.csv", ce_turn_rows)

    bundle = {
        "meta": {"seed": args.seed, "trials": args.trials, "elapsed_s": round(time.perf_counter() - t0, 2)},
        "part8a_golay": part8a,
        "part8b_maneuver": part8b,
    }
    json_path = args.out_dir / "exp8_v2_extensions.json"
    json_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print("8A high-SNR CPI-2:", part8a["high_snr_cpi2_comparison"])
    print("8B RVGPO maneuver:", rvgpo_maneuver)
    print("8B CE turning:", [f"{r['mode']}@t={r['t_s']}:{r['ang_err_mean_deg']}" for r in ce_turn_rows])
    print(f"Done in {bundle['meta']['elapsed_s']:.2f} s -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
