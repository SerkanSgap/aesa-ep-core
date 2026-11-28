"""Reproducible IEEE paper experiments and ablation benchmarks for aesa-ep-core.

Generates `paper_results.json` and per-experiment CSV tables for:
  Exp 1: Analytical V&V verification benchmarks
  Exp 2: Sidelobe noise jamming vs. T/R failure degradation (Monte Carlo)
  Exp 3: 4-way ISRJ ablation + LS-MMF ISL + 16-subpulse phase coding (Monte Carlo)
  Exp 4: Coupled sidelobe-to-Cross-Eye P_perp ablation, 2-CPI agility, and 180 deg horizon
  Exp 5: Synchronized RVGPO 11-CPI engagement (Monte Carlo)
  Exp 6: Look-down 3x16 AMF JDL-STAP + simultaneous 4-threat engagement
"""

from __future__ import annotations

import os

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.fft import fft, fftshift
from scipy.ndimage import binary_dilation, maximum_filter, median_filter

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aesa_ep.array import (  # noqa: E402
    array_pattern_uv,
    build_subarray_matrix,
    calibrate_monopulse_slope,
    monopulse_weights,
    quantize_phase,
    subarray_steering_vector,
)
from aesa_ep.benchmark import _ang_err_deg, _match_target, _random_tr_health, _rmse  # noqa: E402
from aesa_ep.channel import synthesize_cpi  # noqa: E402
from aesa_ep.clutter import (  # noqa: E402
    ClutterConfig,
    analytical_clutter_covariance,
    clutter_depression_sin_cos,
    synthesize_clutter_cpi,
)
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig  # noqa: E402
from aesa_ep.constants import C_LIGHT  # noqa: E402
from aesa_ep.ea import (  # noqa: E402
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    RVGPOConfig,
    SidelobeJammerConfig,
    crosseye_theoretical_gain,
    generate_isrj_waveform,
    synthesize_crosseye,
    synthesize_ea_cpi,
)
from aesa_ep.ep import (  # noqa: E402
    DEFAULT_SUBPULSE_PHASES_RAD,
    EPConfig,
    analyze_crosseye_wavefront,
    design_mismatched_filter,
    detect_and_mitigate_isrj_slice,
    estimate_interference_covariance,
    lcmv_monopulse_weights,
)
from aesa_ep.geometry import azel_to_uv, element_positions, uv_to_azel  # noqa: E402
from aesa_ep.processing import (  # noqa: E402
    _doppler_window,
    ca_cfar_2d,
    complex_monopulse_ratio,
    estimate_target_uv,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from aesa_ep.stap import (  # noqa: E402
    STAPConfig,
    brennan_clutter_rank,
    jdl_stap_rd_map,
    optimal_stap_sinr_loss,
)
from aesa_ep.tracker import Detection, KinematicEPTracker, extract_detections  # noqa: E402
from aesa_ep.waveform import generate_pulse, pulse_compress  # noqa: E402


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return math.nan, math.nan
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        return None if (isinstance(val, float) and not math.isfinite(val)) else val
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _extract_cfar_from_rd(
    rd_sum: np.ndarray,
    wf: WaveformConfig,
    wavelength_m: float,
    pfa: float = 1e-6,
) -> list[Detection]:
    """Run standardized 2D CA-CFAR + local maximum peak extraction on an RD map."""
    power_map = np.abs(rd_sum) ** 2
    n_valid = wf.n_fast - wf.n_pulse_samples + 1
    cfar_det, _ = ca_cfar_2d(power_map, pfa=pfa, guard=(2, 2), train=(4, 6))
    local_max = power_map == maximum_filter(power_map, size=(5, 5))
    peaks = np.argwhere(cfar_det & local_max & (np.arange(wf.n_fast)[None, :] < n_valid))
    noise_floor = max(float(np.median(power_map[:, :n_valid])) / math.log(2.0), 1e-15)
    r_ax = range_axis_m(wf)
    v_ax = velocity_axis_mps(wf, wavelength_m)
    dr = C_LIGHT / (2.0 * wf.fs_hz)
    amp_map = np.abs(rd_sum)

    dets: list[Detection] = []
    for kd_i, kr_i in peaks:
        kd, kr = int(kd_i), int(kr_i)
        snr_lin = max(float(power_map[kd, kr]) / noise_floor, 1.0)
        snr_db = 10.0 * math.log10(snr_lin)
        if snr_db < 12.0:
            continue
        r_est = float(r_ax[kr])
        if 0 < kr < n_valid - 1:
            ym, y0, yp = amp_map[kd, kr - 1], amp_map[kd, kr], amp_map[kd, kr + 1]
            denom = ym - 2.0 * y0 + yp
            if denom < -1e-12 and min(ym, yp) > 0.25 * y0:
                delta_k = max(-0.5, min(0.5, 0.5 * (ym - yp) / denom))
                r_est = (kr + delta_k) * dr
        v_est = float(v_ax[kd])
        if 0 < kd < wf.n_pulses - 1:
            vm, v0a, vp = amp_map[kd - 1, kr], amp_map[kd, kr], amp_map[kd + 1, kr]
            denom_v = vm - 2.0 * v0a + vp
            if denom_v < -1e-12 and min(vm, vp) > 0.25 * v0a:
                delta_kd = max(-0.5, min(0.5, 0.5 * (vm - vp) / denom_v))
                v_est = float(v_ax[kd] + delta_kd * float(v_ax[1] - v_ax[0]))
        dets.append(
            Detection(
                range_m=r_est,
                vr_mps=v_est,
                u=0.0,
                v=0.0,
                snr_db=snr_db,
                im_az=0.0,
                im_el=0.0,
                wf_residual=0.0,
                crosseye_flag=False,
                isrj_flag=True,
                kd=kd,
                kr=kr,
            )
        )
    dets.sort(key=lambda d: d.snr_db, reverse=True)
    return dets


def _isrj_m2_naive_blanking(
    radar: RadarConfig,
    T: np.ndarray,
    cpi_sub: np.ndarray,
    ref_pulse: np.ndarray,
) -> list[Detection]:
    """Baseline M2: global fixed-threshold blanking + fixed 4-tap dilation + MF."""
    wf = radar.waveform
    w_sum, _, _ = monopulse_weights(radar.array)
    sum_cube = np.tensordot(w_sum.conj(), cpi_sub, axes=(0, 0))
    w_d = _doppler_window("hann", wf.n_pulses)
    doppler_fast = fftshift(fft(sum_cube * w_d[:, None], axis=0), axes=0)
    rd_map = pulse_compress(doppler_fast, ref_pulse, window="taylor")

    row_max_pow = np.max(np.abs(rd_map) ** 2, axis=1)
    med_pow = max(float(np.median(row_max_pow)), 1e-15)
    cand_bins = np.where(row_max_pow > 20.0 * med_pow)[0]

    for kd in cand_bins:
        y = doppler_fast[kd]
        p_raw = np.abs(y) ** 2
        noise_est = max(float(np.median(p_raw)) / math.log(2.0), 1e-15)
        jam_mask = binary_dilation(p_raw > 6.0 * noise_est, iterations=4)
        clean_mask = ~jam_mask
        if np.any(clean_mask):
            rd_map[kd] = pulse_compress(y * clean_mask, ref_pulse, window="taylor")
    return _extract_cfar_from_rd(rd_map, wf, radar.array.wavelength_m)


def _isrj_m3_pulse_support_lsmmf(
    radar: RadarConfig,
    cpi_sub: np.ndarray,
    ref_pulse: np.ndarray,
    ep_cfg: EPConfig,
    mmf_cache: dict[bytes, tuple[np.ndarray, float]] | None = None,
) -> list[Detection]:
    """Ablation M3: pulse-support blanking + LS ISL-minimizing mismatched filter."""
    wf = radar.waveform
    w_sum, _, _ = monopulse_weights(radar.array)
    sum_cube = np.tensordot(w_sum.conj(), cpi_sub, axes=(0, 0))
    w_d = _doppler_window("hann", wf.n_pulses)
    doppler_fast = fftshift(fft(sum_cube * w_d[:, None], axis=0), axes=0)
    rd_map = pulse_compress(doppler_fast, ref_pulse, window="taylor")

    row_max_pow = np.max(np.abs(rd_map) ** 2, axis=1)
    med_pow = max(float(np.median(row_max_pow)), 1e-15)
    cand_bins = np.where(row_max_pow > 20.0 * med_pow)[0]
    n_pulse = len(ref_pulse)

    reports: dict[int, np.ndarray] = {}
    for kd in cand_bins:
        res = detect_and_mitigate_isrj_slice(
            doppler_fast[kd],
            ref_pulse,
            power_ratio_thresh=ep_cfg.isrj_power_ratio_thresh,
            max_peaks=ep_cfg.isrj_omp_max_peaks,
            snr_thresh_db=ep_cfg.isrj_omp_snr_thresh_db,
            fallback_range_window="taylor",
        )
        if not res.isrj_detected:
            continue
        y = doppler_fast[kd]
        p_smooth = median_filter(np.abs(y) ** 2, size=3)
        k0 = int(np.argmax(np.convolve(p_smooth, np.ones(n_pulse, dtype=np.float64), mode="valid")))
        mask_seg = res.clean_mask[k0 : k0 + n_pulse]
        if float(np.mean(mask_seg)) > 0.08:
            cache_key = mask_seg.tobytes()
            if mmf_cache is not None and cache_key in mmf_cache:
                w_norm = mmf_cache[cache_key][0]
            else:
                w_mmf = design_mismatched_filter(ref_pulse, mask_seg, reg=1e-3)
                g = ref_pulse * mask_seg
                gain = max(float(np.real(np.vdot(w_mmf, g))), 1e-9)
                w_norm = w_mmf / gain
                if mmf_cache is not None:
                    mmf_cache[cache_key] = (w_norm, gain)
            rd_map[kd] = pulse_compress(y * res.clean_mask, w_norm, window=None)
        else:
            rd_map[kd] = pulse_compress(y * res.clean_mask, ref_pulse, window="taylor")
        reports[int(kd)] = res.clean_mask

    if reports:
        nb_masks: dict[int, np.ndarray] = {}
        for kd_src, m_src in reports.items():
            for kd_nb in range(max(0, kd_src - 5), min(wf.n_pulses, kd_src + 6)):
                if kd_nb in reports or row_max_pow[kd_nb] >= 0.2 * row_max_pow[kd_src]:
                    continue
                if kd_nb not in nb_masks:
                    nb_masks[kd_nb] = m_src.copy()
                else:
                    nb_masks[kd_nb] &= m_src
        for kd_nb, nb_mask in nb_masks.items():
            rd_map[kd_nb] = pulse_compress(doppler_fast[kd_nb] * nb_mask, ref_pulse, window="taylor")

    return _extract_cfar_from_rd(rd_map, wf, radar.array.wavelength_m)


def run_exp1_vv() -> list[dict[str, Any]]:
    """Experiment 1: Closed-form analytical vs. simulated verification table."""
    rows: list[dict[str, Any]] = []
    cfg_u = ArrayConfig(phase_bits=None, taper="uniform")
    T_u = build_subarray_matrix(cfg_u, 0.0, 0.0)
    w_sum, _, _ = monopulse_weights(cfg_u)

    u_grid = np.linspace(-0.5, 0.5, 20001)
    pat = np.abs(array_pattern_uv(cfg_u, T_u, w_sum, u_grid, np.zeros_like(u_grid)))
    pat /= np.max(pat)
    idx_3db = np.where(pat >= 1.0 / math.sqrt(2.0))[0]
    bw_meas = math.degrees(2.0 * math.asin(float(u_grid[idx_3db[-1]])))
    bw_theo = math.degrees(0.886 / (cfg_u.nx * cfg_u.spacing_lambda))
    rows.append({"metric": "3-dB beamwidth (deg)", "measured": round(bw_meas, 4), "theory": round(bw_theo, 4), "delta": round(abs(bw_meas - bw_theo), 4)})

    cfg_t = ArrayConfig(phase_bits=None, taper="taylor", taylor_nbar=4, taylor_sll_db=30.0)
    T_t = build_subarray_matrix(cfg_t, 0.0, 0.0)
    u_sll = np.linspace(-0.95, 0.95, 8001)
    pat_db = 20.0 * np.log10(np.abs(array_pattern_uv(cfg_t, T_t, w_sum, u_sll, np.zeros_like(u_sll))) + 1e-15)
    pat_db -= np.max(pat_db)
    sll_meas = float(np.max(pat_db[np.abs(u_sll) > 0.18]))
    rows.append({"metric": "Taylor SLL (dB)", "measured": round(sll_meas, 3), "theory": -30.0, "delta": round(abs(sll_meas - (-30.0)), 3)})

    cfg_q = ArrayConfig(phase_bits=6, taper="uniform")
    u0, v0 = azel_to_uv(math.radians(17.3), math.radians(-9.7))
    x, y = element_positions(cfg_q)
    ideal_ph = cfg_q.k0 * (x * float(u0) + y * float(v0))
    q_ph = quantize_phase(ideal_ph, 6)
    rms_deg = math.degrees(float(np.sqrt(np.mean(np.angle(np.exp(1j * (q_ph - ideal_ph))) ** 2))))
    rms_theo = math.degrees((2.0 * math.pi / 64.0) / math.sqrt(12.0))
    rows.append({"metric": "6-bit phase RMS (deg)", "measured": round(rms_deg, 4), "theory": round(rms_theo, 4), "delta": round(abs(rms_deg - rms_theo), 4)})

    wf = WaveformConfig()
    pulse = generate_pulse(wf)
    radar = RadarConfig(array=cfg_u, waveform=wf, rx_noise_power_w=1.0)
    dr = C_LIGHT / (2.0 * wf.fs_hz)
    r0 = 800 * dr
    vr = 0.5 * (12.0 * wf.prf_hz / wf.n_pulses) * cfg_u.wavelength_m
    tgt_snr = TargetState(range_m=r0, vr_mps=vr, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-15.0)
    cpi_s = synthesize_cpi(radar, [tgt_snr], T_u, pulse, include_noise=False)
    sum_s, _, _ = form_monopulse_cubes(cpi_s, w_sum, w_sum, w_sum)
    rd_s = range_doppler_map(sum_s, pulse, doppler_window=None)
    cpi_n = synthesize_cpi(radar, [], T_u, pulse, rng=np.random.default_rng(123), include_noise=True)
    sum_n, _, _ = form_monopulse_cubes(cpi_n, w_sum, w_sum, w_sum)
    rd_n = range_doppler_map(sum_n, pulse, doppler_window=None)
    n_valid = wf.n_fast - wf.n_pulse_samples + 1
    snr_meas_db = 10.0 * math.log10(float(np.max(np.abs(rd_s) ** 2)) / float(np.mean(np.abs(rd_n[:, :n_valid]) ** 2)))
    snr_theo_db = -15.0 + 10.0 * math.log10(wf.n_pulse_samples * wf.n_pulses * cfg_u.n_elem)
    rows.append({"metric": "Coherent CPI SNR (dB)", "measured": round(snr_meas_db, 3), "theory": round(snr_theo_db, 3), "delta": round(abs(snr_meas_db - snr_theo_db), 3)})

    T_id = build_subarray_matrix(cfg_u, 0.0, 0.0)
    w_s, w_da, w_de = monopulse_weights(cfg_u)
    k_u, _ = calibrate_monopulse_slope(cfg_u, T_id, w_s, w_da, w_de, 0.0, 0.0)
    host = TargetState(range_m=5000.0, vr_mps=40.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-15.0)
    ce_cfg = CrossEyeConfig(baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=30.0)
    theta_e = 0.5 * ce_cfg.baseline_m / host.range_m
    g_re_th, g_im_th = crosseye_theoretical_gain(ce_cfg.amp_ratio, ce_cfg.phase_rad)
    cpi_ce = synthesize_crosseye(RadarConfig(array=cfg_u, waveform=wf), host, ce_cfg, T_id, pulse)
    sc_ce, dac_ce, _ = form_monopulse_cubes(cpi_ce, w_s, w_da, w_de)
    rds_ce = range_doppler_map(sc_ce, pulse, doppler_window=None)
    rdda_ce = range_doppler_map(dac_ce, pulse, doppler_window=None)
    kd_c, kr_c = np.unravel_index(int(np.argmax(np.abs(rds_ce))), rds_ce.shape)
    m_ce = complex_monopulse_ratio(rdda_ce[kd_c, kr_c], rds_ce[kd_c, kr_c])
    g_re_meas = float(np.real(m_ce)) / (k_u * theta_e)
    g_im_meas = float(np.imag(m_ce)) / (k_u * theta_e)
    rows.append({"metric": "Cross-Eye Re(Gc)", "measured": round(g_re_meas, 3), "theory": round(g_re_th, 3), "delta": round(abs(g_re_meas - g_re_th), 3)})
    rows.append({"metric": "Cross-Eye Im(Gc)", "measured": round(g_im_meas, 3), "theory": round(g_im_th, 3), "delta": round(abs(g_im_meas - g_im_th), 3)})

    j_wave, _ = generate_isrj_waveform(pulse, wf, ISRJConfig(slice_width_s=1.0e-6, n_repeats=1, jsr_db=15.0))
    rx_isrj = np.zeros(wf.n_fast, dtype=np.complex128)
    rx_isrj[400 : 400 + len(j_wave)] = j_wave
    pc_isrj = np.abs(pulse_compress(rx_isrj, pulse))
    isrj_ratio_meas = 20.0 * math.log10(float(pc_isrj[410] / pc_isrj[420]))
    isrj_ratio_theo = 20.0 * math.log10(2.0 / math.pi)
    rows.append({"metric": "ISRJ n=+-1/n=0 ratio (dB)", "measured": round(isrj_ratio_meas, 3), "theory": round(isrj_ratio_theo, 3), "delta": round(abs(isrj_ratio_meas - isrj_ratio_theo), 3)})

    arr1 = ArrayConfig(nx=8, ny=1, sub_nx=8, sub_ny=1, spacing_lambda=0.5, phase_bits=None)
    wf1 = WaveformConfig(n_pulses=8, pri_s=100.0e-6)
    cl1 = ClutterConfig(platform_speed_mps=75.0, platform_alt_m=0.0, cnr_elem_db=25.0)
    r_cl = analytical_clutter_covariance(RadarConfig(array=arr1, waveform=wf1), cl1, build_subarray_matrix(arr1, 0.0, 0.0), n_pulses_st=8, include_noise=False)
    eigs = np.linalg.eigvalsh(r_cl)
    rank_meas = int(np.sum(eigs > 1e-3 * float(np.max(eigs))))
    rank_theo = brennan_clutter_rank(arr1.n_sub, wf1.n_pulses, 2.0 * cl1.platform_speed_mps * wf1.pri_s / arr1.dx_m)
    rows.append({"metric": "Brennan clutter rank (N=8,M=8)", "measured": rank_meas, "theory": rank_theo, "delta": abs(rank_meas - rank_theo)})
    return rows


def _worker_exp2_cell(args: tuple[float, float, int, int]) -> dict[str, Any]:
    jnr_db, fail_frac, n_trials, cell_seed = args
    rng = np.random.default_rng(cell_seed)
    arr = ArrayConfig(phase_bits=6, taper="uniform")
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig()
    tgt = TargetState(range_m=7500.0, vr_mps=55.0, az_rad=math.radians(1.0), el_rad=math.radians(-0.6), snr_elem_sample_db=-18.0)
    sl_cfg = SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=jnr_db)
    scen = JammerScenario(sidelobe=(sl_cfg,))
    uj, vj = azel_to_uv(sl_cfg.az_rad, sl_cfg.el_rad)

    off_noises, on_noises = [], []
    off_hits, on_hits = 0, 0
    off_ang_errs, on_ang_errs = [], []
    null_depths_db = []

    for _ in range(n_trials):
        health = _random_tr_health(arr, fail_frac, rng)
        T = build_subarray_matrix(arr, 0.0, 0.0, tr_health=health)
        cpi = synthesize_ea_cpi(radar, [tgt], T, pulse, scenario=scen, rng=rng)
        det_off, tel_off = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=False)
        det_on, tel_on = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True)
        off_noises.append(float(tel_off["noise_floor_db"]))
        on_noises.append(float(tel_on["noise_floor_db"]))

        sp = tel_on["spatial_ep"]
        w_unif, _, _ = monopulse_weights(arr)
        pat_off_j = abs(float(np.abs(array_pattern_uv(arr, T, w_unif, np.array([float(uj)]), np.array([float(vj)]))[0])))
        pat_off_0 = abs(float(np.abs(array_pattern_uv(arr, T, w_unif, np.array([0.0]), np.array([0.0]))[0])))
        pat_on_j = abs(float(np.abs(array_pattern_uv(arr, T, sp.w_sum, np.array([float(uj)]), np.array([float(vj)]))[0])))
        pat_on_0 = abs(float(np.abs(array_pattern_uv(arr, T, sp.w_sum, np.array([0.0]), np.array([0.0]))[0])))
        g_off_j = 20.0 * math.log10(max(pat_off_j / max(pat_off_0, 1e-12), 1e-12))
        g_on_j = 20.0 * math.log10(max(pat_on_j / max(pat_on_0, 1e-12), 1e-12))
        null_depths_db.append(g_off_j - g_on_j)

        m_off = _match_target(det_off, tgt.range_m, tgt.vr_mps)
        if m_off is not None:
            off_hits += 1
            off_ang_errs.append(_ang_err_deg(m_off.u, m_off.v, tgt.az_rad, tgt.el_rad))
        m_on = _match_target(det_on, tgt.range_m, tgt.vr_mps)
        if m_on is not None:
            on_hits += 1
            on_ang_errs.append(_ang_err_deg(m_on.u, m_on.v, tgt.az_rad, tgt.el_rad))

    off_n_m, off_n_s = _mean_std(off_noises)
    on_n_m, on_n_s = _mean_std(on_noises)
    _, on_a_s = _mean_std(on_ang_errs)
    null_m, null_s = _mean_std(null_depths_db)
    return {
        "jnr_elem_db": jnr_db,
        "tr_fail_frac": fail_frac,
        "n_trials": n_trials,
        "ep_off_noise_mean_db": round(off_n_m, 3),
        "ep_off_noise_std_db": round(off_n_s, 3),
        "ep_on_noise_mean_db": round(on_n_m, 3),
        "ep_on_noise_std_db": round(on_n_s, 3),
        "ep_off_pd": round(off_hits / n_trials, 4),
        "ep_on_pd": round(on_hits / n_trials, 4),
        "ep_off_ang_rmse_deg": round(_rmse(off_ang_errs), 4) if off_ang_errs else None,
        "ep_on_ang_rmse_deg": round(_rmse(on_ang_errs), 4) if on_ang_errs else None,
        "ep_on_ang_std_deg": round(on_a_s, 4) if on_ang_errs else None,
        "lcmv_null_gain_mean_db": round(null_m, 2),
        "lcmv_null_gain_std_db": round(null_s, 2),
    }


def _exp2_pattern_slice() -> dict[str, Any]:
    """Deterministic azimuth cut at el = -4.0 deg showing LCMV nulling at az = 18.2 deg."""
    rng = np.random.default_rng(7702)
    arr = ArrayConfig(phase_bits=6, taper="uniform")
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    pulse = generate_pulse(wf)
    sl_cfg = SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=20.0)
    tgt = TargetState(range_m=7500.0, vr_mps=55.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0)

    az_deg = np.linspace(-45.0, 45.0, 361)
    u_cut, v_cut = azel_to_uv(np.radians(az_deg), np.full_like(az_deg, math.radians(-4.0)))
    w_unif, _, _ = monopulse_weights(arr)

    curves: dict[str, list[float]] = {}
    for label, fail_frac in (("0pct", 0.0), ("25pct", 0.25)):
        health = _random_tr_health(arr, fail_frac, rng)
        T = build_subarray_matrix(arr, 0.0, 0.0, tr_health=health)
        cpi = synthesize_ea_cpi(radar, [tgt], T, pulse, scenario=JammerScenario(sidelobe=(sl_cfg,)), rng=rng)
        cov = estimate_interference_covariance(cpi, censor_top_frac=0.15)
        sp = lcmv_monopulse_weights(arr, T, 0.0, 0.0, cov, diag_load_db=5.0)
        if label == "0pct":
            p_off = np.abs(array_pattern_uv(arr, T, w_unif, u_cut, v_cut))
            p0_off = abs(float(np.abs(array_pattern_uv(arr, T, w_unif, np.array([0.0]), np.array([0.0]))[0])))
            curves["unadapted_db"] = [round(float(20.0 * math.log10(max(v / p0_off, 1e-6))), 2) for v in p_off]
        p_on = np.abs(array_pattern_uv(arr, T, sp.w_sum, u_cut, v_cut))
        p0_on = abs(float(np.abs(array_pattern_uv(arr, T, sp.w_sum, np.array([0.0]), np.array([0.0]))[0])))
        curves[f"lcmv_{label}_db"] = [round(float(20.0 * math.log10(max(v / p0_on, 1e-6))), 2) for v in p_on]

    return {"az_deg": [round(float(a), 2) for a in az_deg], "jammer_az_deg": 18.2, **curves}


def _worker_exp3_cell(args: tuple[float, float, int, int, int]) -> dict[str, Any]:
    jsr_db, slice_us, n_rep, n_trials, cell_seed = args
    rng = np.random.default_rng(cell_seed)
    arr = ArrayConfig(phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig()
    tgt = TargetState(range_m=7500.0, vr_mps=50.0, az_rad=math.radians(0.8), el_rad=math.radians(-0.4), snr_elem_sample_db=-18.0)
    scen = JammerScenario(isrj=(ISRJConfig(jsr_db=jsr_db, slice_width_s=slice_us * 1e-6, n_repeats=n_rep),))

    metrics: dict[str, dict[str, Any]] = {
        m: {"hits": 0, "false": [], "r_errs": []} for m in ("M1_unadapted", "M2_naive", "M3_lsmmf", "M4_proposed")
    }
    mmf_cache: dict[bytes, tuple[np.ndarray, float]] = {}

    for _ in range(n_trials):
        cpi = synthesize_ea_cpi(radar, [tgt], T, pulse, scenario=scen, rng=rng)
        d1, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=False)
        d2 = _isrj_m2_naive_blanking(radar, T, cpi, pulse)
        d3 = _isrj_m3_pulse_support_lsmmf(radar, cpi, pulse, ep_cfg, mmf_cache=mmf_cache)
        d4, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True)

        for key, dets in (("M1_unadapted", d1), ("M2_naive", d2), ("M3_lsmmf", d3), ("M4_proposed", d4)):
            m = _match_target(dets, tgt.range_m, tgt.vr_mps)
            if m is not None:
                metrics[key]["hits"] += 1
                metrics[key]["r_errs"].append(abs(m.range_m - tgt.range_m))
            n_false = sum(
                1 for d in dets if abs(d.range_m - tgt.range_m) > 12.0 or abs(d.vr_mps - tgt.vr_mps) > 5.0
            )
            metrics[key]["false"].append(n_false)

    out: dict[str, Any] = {
        "jsr_db": jsr_db,
        "slice_width_us": slice_us,
        "n_repeats": n_rep,
        "n_trials": n_trials,
    }
    for key, rec in metrics.items():
        f_m, f_s = _mean_std(rec["false"])
        _, r_s = _mean_std(rec["r_errs"])
        out[f"{key}_pd"] = round(rec["hits"] / n_trials, 4)
        out[f"{key}_false_mean"] = round(f_m, 3)
        out[f"{key}_false_std"] = round(f_s, 3)
        out[f"{key}_range_rmse_m"] = round(_rmse(rec["r_errs"]), 3) if rec["r_errs"] else None
        out[f"{key}_range_std_m"] = round(r_s, 3) if rec["r_errs"] else None
    return out


def _worker_exp3_coding_cell(args: tuple[float, float, int, int, int]) -> dict[str, Any]:
    jsr_db, slice_us, n_rep, n_trials, cell_seed = args
    rng = np.random.default_rng(cell_seed)
    arr = ArrayConfig(phase_bits=6)
    wf_code = WaveformConfig(code_type="subpulse_phase", subpulse_phases_rad=DEFAULT_SUBPULSE_PHASES_RAD)
    radar_code = RadarConfig(array=arr, waveform=wf_code)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse_code = generate_pulse(wf_code)
    ep_cfg = EPConfig()
    tgt = TargetState(range_m=7500.0, vr_mps=50.0, az_rad=math.radians(0.8), el_rad=math.radians(-0.4), snr_elem_sample_db=-18.0)
    scen = JammerScenario(isrj=(ISRJConfig(jsr_db=jsr_db, slice_width_s=slice_us * 1e-6, n_repeats=n_rep),))
    off_hits, on_hits = 0, 0
    off_false, on_false, on_r_errs = [], [], []
    for _ in range(n_trials):
        cpi = synthesize_ea_cpi(radar_code, [tgt], T, pulse_code, scenario=scen, rng=rng)
        d_off, _ = extract_detections(radar_code, T, cpi, pulse_code, ep_cfg=ep_cfg, enable_ep=False)
        d_on, _ = extract_detections(radar_code, T, cpi, pulse_code, ep_cfg=ep_cfg, enable_ep=True)
        if _match_target(d_off, tgt.range_m, tgt.vr_mps) is not None:
            off_hits += 1
        m_on = _match_target(d_on, tgt.range_m, tgt.vr_mps)
        if m_on is not None:
            on_hits += 1
            on_r_errs.append(abs(m_on.range_m - tgt.range_m))
        off_false.append(sum(1 for d in d_off if abs(d.range_m - tgt.range_m) > 12.0 or abs(d.vr_mps - tgt.vr_mps) > 5.0))
        on_false.append(sum(1 for d in d_on if abs(d.range_m - tgt.range_m) > 12.0 or abs(d.vr_mps - tgt.vr_mps) > 5.0))
    of_m, of_s = _mean_std(off_false)
    onf_m, _ = _mean_std(on_false)
    return {
        "jsr_db": jsr_db,
        "slice_width_us": slice_us,
        "n_repeats": n_rep,
        "coded_ep_off_pd": round(off_hits / n_trials, 4),
        "coded_ep_off_false_mean": round(of_m, 3),
        "coded_ep_off_false_std": round(of_s, 3),
        "coded_ep_on_pd": round(on_hits / n_trials, 4),
        "coded_ep_on_false_mean": round(onf_m, 3),
        "coded_ep_on_range_rmse_m": round(_rmse(on_r_errs), 3) if on_r_errs else None,
    }


def _exp3_lsmmf_and_snapshot() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run deterministic LS-MMF ISL reduction benchmark and RD heatmap snapshot."""
    arr = ArrayConfig(phase_bits=6)
    wf = WaveformConfig()
    pulse = generate_pulse(wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    ep_cfg = EPConfig()
    tgt = TargetState(range_m=7500.0, vr_mps=50.0, az_rad=math.radians(0.8), el_rad=math.radians(-0.4), snr_elem_sample_db=-18.0)

    _, listen_mask = generate_isrj_waveform(pulse, wf, ISRJConfig(slice_width_s=1.0e-6, n_repeats=1))
    g = pulse * listen_mask
    g_n = g / np.linalg.norm(g)
    w_mmf = design_mismatched_filter(pulse, listen_mask, reg=1e-3)

    def _isl_db(w_rx: np.ndarray) -> float:
        corr = pulse_compress(g, w_rx, window=None)
        pk_idx = int(np.argmax(np.abs(corr)))
        side_e = float(np.sum(np.abs(corr) ** 2)) - float(np.sum(np.abs(corr[max(0, pk_idx - 1) : min(len(corr), pk_idx + 2)]) ** 2))
        main_e = float(np.abs(corr[pk_idx]) ** 2)
        return 10.0 * math.log10(max(side_e, 1e-15) / max(main_e, 1e-15))

    isl_mf_db = _isl_db(g_n)
    isl_mmf_db = _isl_db(w_mmf)
    lsmmf_summary = {
        "masked_mf_isl_db": round(isl_mf_db, 2),
        "masked_lsmmf_isl_db": round(isl_mmf_db, 2),
        "isl_reduction_db": round(isl_mf_db - isl_mmf_db, 2),
    }

    radar_lfm = RadarConfig(array=arr, waveform=wf)
    scen_snap = JammerScenario(isrj=(ISRJConfig(jsr_db=25.0, slice_width_s=0.5e-6, n_repeats=3),))
    cpi_snap = synthesize_ea_cpi(radar_lfm, [tgt], T, pulse, scenario=scen_snap, rng=np.random.default_rng(3301))
    w_sum, _, _ = monopulse_weights(arr)
    sum_cube = np.tensordot(w_sum.conj(), cpi_snap, axes=(0, 0))
    rd_off = range_doppler_map(sum_cube, pulse, doppler_window="hann", range_window="taylor")
    from aesa_ep.ep import apply_isrj_ep

    rd_on, _ = apply_isrj_ep(sum_cube, pulse, doppler_window="hann", range_window="taylor", cfg=ep_cfg)
    r_ax = range_axis_m(wf)
    v_ax = velocity_axis_mps(wf, arr.wavelength_m)
    k_lo = int(np.searchsorted(r_ax, 6500.0))
    k_hi = int(np.searchsorted(r_ax, 8500.0))
    p_off = 10.0 * np.log10(np.maximum(np.abs(rd_off[:, k_lo:k_hi]) ** 2, 1e-12))
    p_on = 10.0 * np.log10(np.maximum(np.abs(rd_on[:, k_lo:k_hi]) ** 2, 1e-12))
    floor_ref = float(np.median(np.abs(rd_on[:, : wf.n_fast - wf.n_pulse_samples + 1]) ** 2) / math.log(2.0))
    ref_db = 10.0 * math.log10(max(floor_ref, 1e-12))
    snapshot = {
        "range_km": [round(float(r_ax[k] / 1000.0), 4) for k in range(k_lo, k_hi)],
        "vel_mps": [round(float(v), 2) for v in v_ax],
        "off_db": np.round(p_off - ref_db, 2).tolist(),
        "on_db": np.round(p_on - ref_db, 2).tolist(),
    }
    return lsmmf_summary, snapshot


def _worker_exp4a_cond(args: tuple[str, float, CrossEyeConfig | None, bool, int, int]) -> dict[str, Any]:
    name, r_tgt, ce_opt, is_ce, n_trials, cell_seed = args
    rng = np.random.default_rng(cell_seed)
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig(freq_hop_hz=250.0e6)
    sl_cfg = SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0)
    host = TargetState(range_m=r_tgt, vr_mps=45.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0)
    scen = JammerScenario(sidelobe=(sl_cfg,), crosseye=(ce_opt,) if ce_opt is not None else ())
    unproj_wf, proj_wf, unproj_im, proj_im = [], [], [], []
    unproj_flags, proj_flags = 0, 0
    for _ in range(n_trials):
        cpi = synthesize_ea_cpi(radar, [host], T, pulse, scenario=scen, rng=rng)
        cov = estimate_interference_covariance(cpi, censor_top_frac=ep_cfg.censor_top_frac)
        sp = lcmv_monopulse_weights(arr, T, 0.0, 0.0, cov, diag_load_db=ep_cfg.diag_load_db)
        eigvals, eigvecs = np.linalg.eigh(cov)
        u_jam = eigvecs[:, eigvals > 4.0 * sp.noise_floor_est]
        proj_perp = np.eye(arr.n_sub, dtype=np.complex128) - u_jam @ u_jam.conj().T

        k_u, k_v = calibrate_monopulse_slope(arr, T, sp.w_sum, sp.w_daz, sp.w_del, 0.0, 0.0)
        sc, dac, dec = form_monopulse_cubes(cpi, sp.w_sum, sp.w_daz, sp.w_del)
        w_d = _doppler_window("hann", wf.n_pulses)
        df_sub = fftshift(fft(cpi * w_d[None, :, None], axis=1), axes=1)
        rd_s = range_doppler_map(sc, pulse, doppler_window="hann", range_window="taylor")
        rd_da = range_doppler_map(dac, pulse, doppler_window="hann", range_window="taylor")
        rd_de = range_doppler_map(dec, pulse, doppler_window="hann", range_window="taylor")
        rd_sub = pulse_compress(df_sub, pulse, window="taylor")

        n_valid = wf.n_fast - wf.n_pulse_samples + 1
        pwr = np.abs(rd_s[:, :n_valid]) ** 2
        kd, kr = np.unravel_index(int(np.argmax(pwr)), pwr.shape)
        noise_fl = max(float(np.median(pwr)) / math.log(2.0), 1e-15)
        snr_lin = max(float(pwr[kd, kr]) / noise_fl, 1.0)
        u_e, v_e, im_a, im_e = estimate_target_uv(rd_da[kd, kr], rd_de[kd, kr], rd_s[kd, kr], 0.0, 0.0, k_u, k_v)
        z_sub = rd_sub[:, kd, kr]

        res_no = analyze_crosseye_wavefront(arr, T, z_sub, u_e, v_e, im_a, im_e, snr_lin, ep_cfg=ep_cfg, proj_perp=None)
        res_p = analyze_crosseye_wavefront(arr, T, z_sub, u_e, v_e, im_a, im_e, snr_lin, ep_cfg=ep_cfg, proj_perp=proj_perp)
        unproj_wf.append(res_no.wf_residual)
        proj_wf.append(res_p.wf_residual)
        unproj_im.append(res_no.im_metric)
        proj_im.append(res_p.im_metric)
        if res_no.detected:
            unproj_flags += 1
        if res_p.detected:
            proj_flags += 1

    uw_m, uw_s = _mean_std(unproj_wf)
    pw_m, pw_s = _mean_std(proj_wf)
    im_m, _ = _mean_std(proj_im)
    return {
        "condition": name,
        "is_crosseye": is_ce,
        "n_trials": n_trials,
        "unproj_wf_res_mean": round(uw_m, 4),
        "unproj_wf_res_std": round(uw_s, 4),
        "proj_wf_res_mean": round(pw_m, 4),
        "proj_wf_res_std": round(pw_s, 4),
        "im_metric_mean": round(im_m, 4),
        "unproj_trigger_rate": round(unproj_flags / n_trials, 4),
        "proj_trigger_rate": round(proj_flags / n_trials, 4),
    }


def _worker_exp4b_cell(args: tuple[float, float, int, int]) -> dict[str, Any]:
    jsr_db, mismatch_ns, n_trials, cell_seed = args
    rng = np.random.default_rng(cell_seed)
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig(freq_hop_hz=250.0e6)
    host1 = TargetState(range_m=5000.0, vr_mps=45.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0)
    host2 = TargetState(range_m=5000.0 - 4.5, vr_mps=45.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0)
    ce_cfg = CrossEyeConfig(
        baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0),
        jsr_db=jsr_db, f_cal_hz=10.0e9, path_delay_mismatch_s=mismatch_ns * 1e-9,
    )
    scen = JammerScenario(crosseye=(ce_cfg,))
    off_errs, cpi1_errs, cpi2_errs = [], [], []
    det_hits = 0
    for _ in range(n_trials):
        cpi1 = synthesize_ea_cpi(radar, [host1], T, pulse, scenario=scen, rng=rng)
        det_off, _ = extract_detections(radar, T, cpi1, pulse, ep_cfg=ep_cfg, enable_ep=False)
        det_on1, tel1 = extract_detections(radar, T, cpi1, pulse, ep_cfg=ep_cfg, enable_ep=True)
        if det_off:
            m_off = _match_target(det_off, host1.range_m, host1.vr_mps) or det_off[0]
            off_errs.append(_ang_err_deg(m_off.u, m_off.v, 0.0, 0.0))
        if tel1["crosseye_detected"]:
            det_hits += 1
        tracker = KinematicEPTracker(5005.0, 45.0, 0.0, 0.0, 10.0e9)
        st1 = tracker.step(det_on1, dt_s=0.1, ep_cfg=ep_cfg)
        cpi1_errs.append(_ang_err_deg(float(st1.x[2]), float(st1.x[3]), 0.0, 0.0))

        arr2 = ArrayConfig(f0_hz=st1.next_f0_hz, phase_bits=6)
        radar2 = RadarConfig(array=arr2, waveform=wf)
        T2 = build_subarray_matrix(arr2, 0.0, 0.0)
        cpi2 = synthesize_ea_cpi(radar2, [host2], T2, pulse, scenario=scen, rng=rng)
        det_on2, _ = extract_detections(radar2, T2, cpi2, pulse, ep_cfg=ep_cfg, enable_ep=True)
        st2 = tracker.step(det_on2, dt_s=0.1, ep_cfg=ep_cfg)
        cpi2_errs.append(_ang_err_deg(float(st2.x[2]), float(st2.x[3]), 0.0, 0.0))

    _, off_s = _mean_std(off_errs)
    _, cpi2_s = _mean_std(cpi2_errs)
    return {
        "jsr_db": jsr_db,
        "path_delay_mismatch_ns": mismatch_ns,
        "n_trials": n_trials,
        "ep_off_ang_rmse_deg": round(_rmse(off_errs), 4),
        "ep_off_ang_std_deg": round(off_s, 4),
        "ce_detect_rate": round(det_hits / n_trials, 4),
        "cpi1_coast_rmse_deg": round(_rmse(cpi1_errs), 4),
        "cpi2_hop_rmse_deg": round(_rmse(cpi2_errs), 4),
        "cpi2_hop_std_deg": round(cpi2_s, 4),
    }


def _worker_exp4c_cell(args: tuple[float, float, int, int]) -> dict[str, Any]:
    base_m, rng_m, n_h, cell_seed = args
    rng = np.random.default_rng(cell_seed)
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig(freq_hop_hz=250.0e6)
    host_h = TargetState(range_m=rng_m, vr_mps=45.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0)
    ce_180 = CrossEyeConfig(baseline_m=base_m, amp_ratio=0.92, phase_rad=math.radians(180.0), jsr_db=32.0)
    wf_vals, u_vals = [], []
    flags = 0
    for _ in range(n_h):
        cpi_h = synthesize_ea_cpi(radar, [host_h], T, pulse, scenario=JammerScenario(crosseye=(ce_180,)), rng=rng)
        dets_h, tel_h = extract_detections(radar, T, cpi_h, pulse, ep_cfg=ep_cfg, enable_ep=True)
        if dets_h:
            wf_vals.append(dets_h[0].wf_residual)
            u_vals.append(abs(dets_h[0].u))
        if tel_h["crosseye_detected"]:
            flags += 1
    wf_m, wf_s = _mean_std(wf_vals)
    u_m, _ = _mean_std(u_vals)
    return {
        "baseline_m": base_m,
        "range_m": rng_m,
        "u_est_abs_mean": round(u_m, 5),
        "wf_residual_mean": round(wf_m, 5),
        "wf_residual_std": round(wf_s, 5),
        "ce_detect_rate": round(flags / n_h, 4),
    }


def _worker_exp5_cell(args: tuple[float, float, int, int]) -> dict[str, Any]:
    jsr_db, pull_rate, n_trials, cell_seed = args
    rng = np.random.default_rng(cell_seed)
    arr = ArrayConfig(phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig()
    r0, vr0 = 8000.0, 50.0
    az0, el0 = math.radians(0.5), math.radians(-0.3)
    u0, v0 = azel_to_uv(az0, el0)
    dt = 0.1
    rv_cfg = RVGPOConfig(jsr_db=jsr_db, dwell_s=0.2, pulloff_s=0.6, range_pull_rate_mps=pull_rate, range_pull_accel_mps2=30.0, synchronized=True)
    scen = JammerScenario(rvgpo=(rv_cfg,))

    ung_breaks, ep_breaks, flag_hits = 0, 0, 0
    ung_max_r, ep_max_r, ep_max_v = [], [], []
    for _ in range(n_trials):
        tracker = KinematicEPTracker(r0, vr0, float(u0), float(v0), arr.f0_hz)
        tr_ung_r, tr_ung_v, tr_ep_r, tr_ep_v = 0.0, 0.0, 0.0, 0.0
        flagged = False
        for k in range(11):
            t_k = k * dt
            r_true = r0 - vr0 * t_k
            host_k = TargetState(range_m=r_true, vr_mps=vr0, az_rad=az0, el_rad=el0, snr_elem_sample_db=-15.0)
            cpi = synthesize_ea_cpi(radar, [host_k], T, pulse, scenario=scen, t_cpi_start_s=t_k, rng=rng)
            dets, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True)
            if dets:
                tr_ung_r = max(tr_ung_r, abs(dets[0].range_m - r_true))
                tr_ung_v = max(tr_ung_v, abs(dets[0].vr_mps - vr0))
            st = tracker.step(dets, dt_s=dt, ep_cfg=ep_cfg)
            tr_ep_r = max(tr_ep_r, abs(float(st.x[0]) - r_true))
            tr_ep_v = max(tr_ep_v, abs(float(st.x[1]) - vr0))
            if st.rvgpo_flagged:
                flagged = True
        if tr_ung_r > 15.0 or tr_ung_v > 10.0:
            ung_breaks += 1
        if tr_ep_r > 15.0 or tr_ep_v > 10.0:
            ep_breaks += 1
        if flagged:
            flag_hits += 1
        ung_max_r.append(tr_ung_r)
        ep_max_r.append(tr_ep_r)
        ep_max_v.append(tr_ep_v)

    ur_m, ur_s = _mean_std(ung_max_r)
    er_m, er_s = _mean_std(ep_max_r)
    ev_m, ev_s = _mean_std(ep_max_v)
    return {
        "jsr_db": jsr_db,
        "pull_rate_mps": pull_rate,
        "n_trials": n_trials,
        "unguarded_break_rate": round(ung_breaks / n_trials, 4),
        "ep_break_rate": round(ep_breaks / n_trials, 4),
        "unguarded_max_r_mean_m": round(ur_m, 2),
        "unguarded_max_r_std_m": round(ur_s, 2),
        "ep_max_r_mean_m": round(er_m, 3),
        "ep_max_r_std_m": round(er_s, 3),
        "ep_max_v_mean_mps": round(ev_m, 3),
        "ep_max_v_std_mps": round(ev_s, 3),
        "rvgpo_flag_rate": round(flag_hits / n_trials, 4),
    }


def _exp5_trajectory_snapshot(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    arr = ArrayConfig(phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig()
    r0, vr0 = 8000.0, 50.0
    az0, el0 = math.radians(0.5), math.radians(-0.3)
    u0, v0 = azel_to_uv(az0, el0)
    rv_cfg = RVGPOConfig(jsr_db=16.0, dwell_s=0.2, pulloff_s=0.6, range_pull_rate_mps=50.0, range_pull_accel_mps2=30.0, synchronized=True)
    tracker = KinematicEPTracker(r0, vr0, float(u0), float(v0), arr.f0_hz)
    t_list, r_true_l, r_ung_l, r_ep_l, v_true_l, v_ung_l, v_ep_l = [], [], [], [], [], [], []
    for k in range(11):
        t_k = k * 0.1
        r_true = r0 - vr0 * t_k
        host_k = TargetState(range_m=r_true, vr_mps=vr0, az_rad=az0, el_rad=el0, snr_elem_sample_db=-15.0)
        cpi = synthesize_ea_cpi(radar, [host_k], T, pulse, scenario=JammerScenario(rvgpo=(rv_cfg,)), t_cpi_start_s=t_k, rng=rng)
        dets, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True)
        st = tracker.step(dets, dt_s=0.1, ep_cfg=ep_cfg)
        t_list.append(round(t_k, 2))
        r_true_l.append(round(r_true, 2))
        r_ung_l.append(round(dets[0].range_m if dets else r_true, 2))
        r_ep_l.append(round(float(st.x[0]), 2))
        v_true_l.append(round(vr0, 2))
        v_ung_l.append(round(dets[0].vr_mps if dets else vr0, 2))
        v_ep_l.append(round(float(st.x[1]), 2))
    return {"t_s": t_list, "r_true_m": r_true_l, "r_unguarded_m": r_ung_l, "r_ep_m": r_ep_l, "v_true_mps": v_true_l, "v_unguarded_mps": v_ung_l, "v_ep_mps": v_ep_l}


def run_exp6_stap_and_combined(stap_trials: int, comb_trials: int, seed: int) -> dict[str, Any]:
    """Experiment 6: Look-down 3x16 AMF JDL-STAP + Simultaneous 4-threat engagement."""
    rng = np.random.default_rng(seed)
    arr = ArrayConfig(phase_bits=6)
    wf = WaveformConfig()
    cl_base = ClutterConfig(platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=25.0, ref_range_m=7500.0)
    sin_el, _ = clutter_depression_sin_cos(cl_base)
    el0 = math.asin(sin_el)
    radar = RadarConfig(array=arr, waveform=wf, steer_el_rad=el0)
    T = build_subarray_matrix(arr, 0.0, sin_el)
    w_sum, _, _ = monopulse_weights(arr)
    pulse = generate_pulse(wf)
    sl_cfg = (SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=el0, jnr_elem_db=18.0),)

    # Optimal STAP SINR loss curves (8-pulse analytical covariance)
    wf8 = WaveformConfig(n_pulses=8)
    r8 = RadarConfig(array=arr, waveform=wf8, steer_el_rad=el0)
    fd_grid = np.linspace(-0.5 * wf8.prf_hz, 0.5 * wf8.prf_hz, 161)
    r_ex_rig = analytical_clutter_covariance(r8, ClutterConfig(platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=25.0, icm_vel_std_mps=0.0, ref_range_m=7500.0), T, n_pulses_st=8, sidelobe_jammers=sl_cfg)
    r_ex_icm = analytical_clutter_covariance(r8, ClutterConfig(platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=25.0, icm_vel_std_mps=0.5, ref_range_m=7500.0), T, n_pulses_st=8, sidelobe_jammers=sl_cfg)
    loss_rig = optimal_stap_sinr_loss(r8, T, r_ex_rig, 0.0, sin_el, fd_grid, n_pulses_st=8)
    loss_icm = optimal_stap_sinr_loss(r8, T, r_ex_icm, 0.0, sin_el, fd_grid, n_pulses_st=8)

    # Monte Carlo JDL-STAP on slow target vr = 22 m/s (and ultra-slow vr = 3.2 m/s single snapshot check)
    n_valid = wf.n_fast - wf.n_pulse_samples + 1
    r_ax = range_axis_m(wf)
    v_ax = velocity_axis_mps(wf, arr.wavelength_m)

    def _sinr_db(rd: np.ndarray, kd_t: int, kr_t: int) -> float:
        pm = np.abs(rd[:, :n_valid]) ** 2
        bg = max(float(np.median(pm)) / math.log(2.0), 1e-15)
        pk = float(np.max(pm[max(0, kd_t - 2) : kd_t + 3, max(0, kr_t - 2) : kr_t + 3]))
        return 10.0 * math.log10(pk / bg)

    stap_rows: list[dict[str, Any]] = []
    stap_snapshot: dict[str, Any] | None = None
    tgt_slow = TargetState(range_m=7500.0, vr_mps=22.0, az_rad=0.0, el_rad=el0, snr_elem_sample_db=-18.0)
    kd_t = int(np.argmin(np.abs(v_ax - tgt_slow.vr_mps)))
    kr_t = int(np.argmin(np.abs(r_ax - tgt_slow.range_m)))

    for regime_name, icm_v in (("Rigid (ICM=0.0 m/s)", 0.0), ("Wind-blown (ICM=0.5 m/s)", 0.5)):
        cl = ClutterConfig(platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=25.0, icm_vel_std_mps=icm_v, ref_range_m=7500.0)
        sup_vals, conv_sinr, stap_sinr, gains = [], [], [], []
        det_hits = 0
        for trial_i in range(stap_trials):
            cpi = synthesize_ea_cpi(radar, [tgt_slow], T, pulse, scenario=JammerScenario(sidelobe=sl_cfg), rng=rng)
            cpi += synthesize_clutter_cpi(radar, cl, T, pulse, rng=rng)
            sc, _, _ = form_monopulse_cubes(cpi, w_sum, w_sum, w_sum)
            rd_c = range_doppler_map(sc, pulse, doppler_window="hann", range_window="taylor")
            rd_s, tel = jdl_stap_rd_map(radar, T, cpi, pulse, 0.0, sin_el, stap_cfg=STAPConfig())
            sc_db = _sinr_db(rd_c, kd_t, kr_t)
            ss_db = _sinr_db(rd_s, kd_t, kr_t)
            sup_vals.append(float(tel["clutter_suppression_db"]))
            conv_sinr.append(sc_db)
            stap_sinr.append(ss_db)
            gains.append(ss_db - sc_db)

            ps = np.abs(rd_s) ** 2
            bgs = max(float(np.median(ps[:, :n_valid])) / math.log(2.0), 1e-15)
            cfar, _ = ca_cfar_2d(ps, pfa=1e-6, guard=(2, 2), train=(4, 6))
            lmax = ps == maximum_filter(ps, size=(5, 5))
            pks = np.argwhere(cfar & lmax & ((ps / bgs) >= 10.0 ** 1.2) & (np.arange(wf.n_fast)[None, :] < n_valid))
            if any(abs(int(kd) - kd_t) <= 2 and abs(int(kr) - kr_t) <= 2 for kd, kr in pks):
                det_hits += 1

            if icm_v == 0.0 and trial_i == 0:
                k_lo = int(np.searchsorted(r_ax, 6500.0))
                k_hi = int(np.searchsorted(r_ax, 8500.0))
                pc_db = 10.0 * np.log10(np.maximum(np.abs(rd_c[:, k_lo:k_hi]) ** 2, 1e-15))
                ps_db = 10.0 * np.log10(np.maximum(np.abs(rd_s[:, k_lo:k_hi]) ** 2, 1e-15))
                pc_floor = float(np.median(np.abs(rd_c[:, :n_valid]) ** 2) / math.log(2.0))
                stap_snapshot = {
                    "range_km": [round(float(r_ax[k] / 1000.0), 4) for k in range(k_lo, k_hi)],
                    "vel_mps": [round(float(v), 2) for v in v_ax],
                    "conv_db": np.round(pc_db - 10.0 * math.log10(max(pc_floor, 1e-15)), 2).tolist(),
                    "stap_db": np.round(ps_db, 2).tolist(),
                }

        sm, ss = _mean_std(sup_vals)
        cm, _ = _mean_std(conv_sinr)
        stm, sts = _mean_std(stap_sinr)
        gm, gs = _mean_std(gains)
        stap_rows.append(
            {
                "regime": regime_name,
                "n_trials": stap_trials,
                "clutter_suppression_mean_db": round(sm, 2),
                "clutter_suppression_std_db": round(ss, 2),
                "conv_sinr_mean_db": round(cm, 2),
                "stap_sinr_mean_db": round(stm, 2),
                "stap_sinr_std_db": round(sts, 2),
                "sinr_gain_mean_db": round(gm, 2),
                "sinr_gain_std_db": round(gs, 2),
                "stap_pd": round(det_hits / stap_trials, 4),
            }
        )

    # Part 6B: Simultaneous 4-Threat Combined Stress (Sidelobe + Cross-Eye + ISRJ + Synchronized RVGPO)
    arr0 = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    radar0 = RadarConfig(array=arr0, waveform=wf)
    T0 = build_subarray_matrix(arr0, 0.0, 0.0)
    ep_cfg = EPConfig(freq_hop_hz=250.0e6)
    tgt_az, tgt_el = math.radians(0.8), math.radians(-0.5)
    u5, v5 = azel_to_uv(tgt_az, tgt_el)
    ce_cfg = CrossEyeConfig(baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=32.0, f_cal_hz=10.0e9, path_delay_mismatch_s=2.0e-9)
    scen4 = JammerScenario(
        sidelobe=(SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0),),
        isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),),
        crosseye=(ce_cfg,),
        rvgpo=(RVGPOConfig(jsr_db=16.0, dwell_s=0.2, pulloff_s=0.6, range_pull_rate_mps=50.0, range_pull_accel_mps2=30.0, synchronized=True),),
    )

    off_hits, on_hits = 0, 0
    off_false, on_false = [], []
    off_ang_errs, cpi1_ang_errs, cpi2_ang_errs, cpi2_r_errs = [], [], [], []
    all_flag_hits = 0

    for _ in range(comb_trials):
        r1 = 5000.0
        r2 = r1 - 6.0
        h1 = TargetState(range_m=r1, vr_mps=60.0, az_rad=tgt_az, el_rad=tgt_el, snr_elem_sample_db=-18.0)
        h2 = TargetState(range_m=r2, vr_mps=60.0, az_rad=tgt_az, el_rad=tgt_el, snr_elem_sample_db=-18.0)
        # Synthesize at t = 0.50 s so RVGPO pull-off is actively pulled ~19.5 m ahead of host skin
        cpi1 = synthesize_ea_cpi(radar0, [h1], T0, pulse, scenario=scen4, t_cpi_start_s=0.50, rng=rng)
        d_off, _ = extract_detections(radar0, T0, cpi1, pulse, ep_cfg=ep_cfg, enable_ep=False)
        d_on1, tel1 = extract_detections(radar0, T0, cpi1, pulse, ep_cfg=ep_cfg, enable_ep=True)

        m_off = _match_target(d_off, h1.range_m, h1.vr_mps)
        if m_off is not None:
            off_hits += 1
        if d_off:
            off_ang_errs.append(_ang_err_deg(d_off[0].u, d_off[0].v, tgt_az, tgt_el))
        off_false.append(sum(1 for d in d_off if abs(d.range_m - h1.range_m) > 12.0))

        tracker = KinematicEPTracker(init_range_m=r1 + 5.0, init_vr_mps=60.0, init_u=float(u5), init_v=float(v5), nominal_f0_hz=10.0e9)
        st1 = tracker.step(d_on1, dt_s=0.1, ep_cfg=ep_cfg)
        cpi1_ang_errs.append(_ang_err_deg(float(st1.x[2]), float(st1.x[3]), tgt_az, tgt_el))

        arr2 = ArrayConfig(f0_hz=st1.next_f0_hz, phase_bits=6)
        wf2 = WaveformConfig(code_type="subpulse_phase", subpulse_phases_rad=ep_cfg.subpulse_phases_rad)
        radar2 = RadarConfig(array=arr2, waveform=wf2)
        T2 = build_subarray_matrix(arr2, 0.0, 0.0)
        p2 = generate_pulse(wf2)
        cpi2 = synthesize_ea_cpi(radar2, [h2], T2, p2, scenario=scen4, t_cpi_start_s=0.60, rng=rng)
        d_on2, tel2 = extract_detections(radar2, T2, cpi2, p2, ep_cfg=ep_cfg, enable_ep=True)
        st2 = tracker.step(d_on2, dt_s=0.1, ep_cfg=ep_cfg)
        cpi2_ang_errs.append(_ang_err_deg(float(st2.x[2]), float(st2.x[3]), tgt_az, tgt_el))
        cpi2_r_errs.append(abs(float(st2.x[0]) - r2))

        m_on2 = _match_target(d_on2, r2, 60.0)
        if m_on2 is not None:
            on_hits += 1
        # Exclude true skin return and pulled RVGPO repeater return (~r2 + 19..24 m) to isolate ISRJ false targets
        on_false.append(sum(1 for d in d_on2 if (abs(d.range_m - r2) > 12.0 and not (12.0 <= (d.range_m - r2) <= 35.0))))
        if tel1["isrj_detected"] and tel1["crosseye_detected"] and tel1["spatial_ep"].jammer_present and st1.rvgpo_flagged:
            all_flag_hits += 1

    of_m, _ = _mean_std(off_false)
    onf_m, _ = _mean_std(on_false)
    combined_summary = {
        "n_trials": comb_trials,
        "ep_off_pd": round(off_hits / comb_trials, 4),
        "ep_on_cpi2_pd": round(on_hits / comb_trials, 4),
        "ep_off_ang_rmse_deg": round(_rmse(off_ang_errs), 3),
        "ep_on_cpi1_coast_ang_rmse_deg": round(_rmse(cpi1_ang_errs), 4),
        "ep_on_cpi2_hop_ang_rmse_deg": round(_rmse(cpi2_ang_errs), 4),
        "ep_on_cpi2_track_r_rmse_m": round(_rmse(cpi2_r_errs), 3),
        "ep_off_false_mean": round(of_m, 2),
        "ep_on_false_mean": round(onf_m, 2),
        "all_4_threats_flagged_rate": round(all_flag_hits / comb_trials, 4),
    }

    return {
        "sinr_loss_curves": {
            "norm_doppler": [round(float(f / wf8.prf_hz), 4) for f in fd_grid],
            "loss_rigid_db": [round(float(x), 2) for x in loss_rig],
            "loss_icm_db": [round(float(x), 2) for x in loss_icm],
        },
        "stap_monte_carlo": stap_rows,
        "stap_snapshot": stap_snapshot,
        "combined_4threat": combined_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible IEEE paper experiments.")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--rvgpo-trials", type=int, default=20)
    parser.add_argument("--stap-trials", type=int, default=20)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper" / "data")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Exp 1] Analytical V&V summary...", flush=True)
    exp1 = run_exp1_vv()
    _write_csv(args.out_dir / "exp1_vv.csv", exp1)

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        print(f"[Exp 2] Sidelobe + T/R failure (N={args.trials}, 12 cells, {args.workers} workers)...", flush=True)
        exp2_tasks = [
            (jnr, ff, args.trials, args.seed + idx)
            for idx, (jnr, ff) in enumerate(
                (jnr, ff) for jnr in (0.0, 10.0, 20.0, 30.0) for ff in (0.0, 0.10, 0.25)
            )
        ]
        exp2_rows = list(pool.map(_worker_exp2_cell, exp2_tasks))
        _write_csv(args.out_dir / "exp2_sidelobe_tr.csv", exp2_rows)
        exp2_pattern = _exp2_pattern_slice()

        print(f"[Exp 3] Mainlobe ISRJ 4-way ablation + coding (N={args.trials}, 21 cells)...", flush=True)
        exp3_tasks = [
            (jsr, sl_us, n_rep, args.trials, args.seed + 1000 + idx)
            for idx, (sl_us, n_rep, jsr) in enumerate(
                (sl_us, n_rep, jsr)
                for sl_us, n_rep in ((1.0, 1), (0.8, 2), (0.5, 3))
                for jsr in (5.0, 10.0, 15.0, 20.0, 25.0)
            )
        ]
        exp3_coding_tasks = [
            (jsr, sl_us, n_rep, args.trials, args.seed + 1500 + idx)
            for idx, (sl_us, n_rep, jsr) in enumerate(
                (sl_us, n_rep, jsr)
                for sl_us, n_rep in ((1.0, 1), (0.5, 3))
                for jsr in (10.0, 15.0, 25.0)
            )
        ]
        fut_exp3 = pool.map(_worker_exp3_cell, exp3_tasks)
        fut_exp3c = pool.map(_worker_exp3_coding_cell, exp3_coding_tasks)
        exp3_rows = list(fut_exp3)
        exp3_coding = list(fut_exp3c)
        _write_csv(args.out_dir / "exp3_isrj_ablation.csv", exp3_rows)
        exp3_lsmmf, exp3_snap = _exp3_lsmmf_and_snapshot()
        print(f"  [Exp 3 done @ {time.perf_counter() - t0:.1f}s]", flush=True)

        print(f"[Exp 4] Coupled Sidelobe + Cross-Eye ablation & agility (N={args.trials}, 27 cells)...", flush=True)
        exp4a_tasks = [
            ("Point Target + Sidelobe", 5000.0, None, False, args.trials, args.seed + 2001),
            ("Sidelobe + Cross-Eye (178 deg)", 5000.0, CrossEyeConfig(baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=32.0), True, args.trials, args.seed + 2002),
            ("Sidelobe + Cross-Eye (180 deg, 2km)", 2000.0, CrossEyeConfig(baseline_m=16.0, amp_ratio=0.92, phase_rad=math.radians(180.0), jsr_db=32.0), True, args.trials, args.seed + 2003),
        ]
        exp4b_tasks = [
            (jsr, mm, args.trials, args.seed + 2100 + idx)
            for idx, (mm, jsr) in enumerate(
                (mm, jsr) for mm in (0.0, 0.5, 2.0) for jsr in (20.0, 26.0, 32.0, 36.0)
            )
        ]
        exp4c_tasks = [
            (base_m, rng_m, 20, args.seed + 2200 + idx)
            for idx, (base_m, rng_m) in enumerate(
                (base_m, rng_m) for base_m in (14.0, 16.0) for rng_m in (2000.0, 2500.0, 3000.0, 4000.0, 5000.0, 7500.0)
            )
        ]
        exp4a_rows = list(pool.map(_worker_exp4a_cond, exp4a_tasks))
        exp4b_rows = list(pool.map(_worker_exp4b_cell, exp4b_tasks))
        exp4c_rows = list(pool.map(_worker_exp4c_cell, exp4c_tasks))
        exp4 = {
            "coupled_pperp_ablation": exp4a_rows,
            "agility_sweep": exp4b_rows,
            "phi180_horizon": exp4c_rows,
        }
        _write_csv(args.out_dir / "exp4_crosseye_coupled.csv", exp4b_rows)
        print(f"  [Exp 4 done @ {time.perf_counter() - t0:.1f}s]", flush=True)

        print(f"[Exp 5] Synchronized RVGPO 11-CPI engagement (N={args.rvgpo_trials}, 9 cells)...", flush=True)
        exp5_tasks = [
            (jsr, pr, args.rvgpo_trials, args.seed + 3000 + idx)
            for idx, (pr, jsr) in enumerate(
                (pr, jsr) for pr in (25.0, 50.0, 90.0) for jsr in (10.0, 16.0, 22.0)
            )
        ]
        exp5_rows = list(pool.map(_worker_exp5_cell, exp5_tasks))
        _write_csv(args.out_dir / "exp5_rvgpo.csv", exp5_rows)
        exp5_traj = _exp5_trajectory_snapshot(args.seed + 3500)
        print(f"  [Exp 5 done @ {time.perf_counter() - t0:.1f}s]", flush=True)

    print(f"[Exp 6] Look-down JDL-STAP (N={args.stap_trials}) + Simultaneous 4-threat (N={args.trials})...", flush=True)
    exp6 = run_exp6_stap_and_combined(args.stap_trials, args.trials, args.seed + 4000)
    _write_csv(args.out_dir / "exp6_stap_combined.csv", exp6["stap_monte_carlo"])

    bundle = {
        "meta": {
            "seed": args.seed,
            "trials": args.trials,
            "rvgpo_trials": args.rvgpo_trials,
            "stap_trials": args.stap_trials,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "exp1_vv": exp1,
        "exp2_sidelobe": {"table": exp2_rows, "pattern_slice": exp2_pattern},
        "exp3_isrj": {
            "ablation": exp3_rows,
            "subpulse_coding": exp3_coding,
            "lsmmf": exp3_lsmmf,
            "snapshot": exp3_snap,
        },
        "exp4_crosseye": exp4,
        "exp5_rvgpo": {"table": exp5_rows, "trajectory": exp5_traj},
        "exp6_stap": exp6,
    }
    json_path = args.out_dir / "paper_results.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(bundle), fh, indent=2, allow_nan=False)

    print(f"Done in {bundle['meta']['elapsed_s']:.2f} s -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
