"""Parametric Monte Carlo stress-test sweeps and serialization for aesa-ep-core."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .array import build_subarray_matrix
from .config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from .ea import (
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    RVGPOConfig,
    SidelobeJammerConfig,
    synthesize_ea_cpi,
)
from .ep import EPConfig
from .geometry import azel_to_uv, subarray_indices, uv_to_azel
from .tracker import Detection, KinematicEPTracker, extract_detections
from .waveform import generate_pulse


@dataclass(frozen=True)
class SidelobeSweepPoint:
    jnr_elem_db: float
    tr_fail_frac: float
    n_trials: int
    ep_off_noise_db: float
    ep_on_noise_db: float
    ep_off_pd: float
    ep_on_pd: float
    ep_off_ang_rmse_deg: float
    ep_on_ang_rmse_deg: float


@dataclass(frozen=True)
class ISRJSweepPoint:
    jsr_db: float
    slice_width_us: float
    n_repeats: int
    n_trials: int
    ep_off_pd: float
    ep_on_pd: float
    ep_off_false_dets: float
    ep_on_false_dets: float
    ep_on_range_rmse_m: float
    isrj_flag_rate: float


@dataclass(frozen=True)
class CrossEyeSweepPoint:
    jsr_db: float
    path_delay_mismatch_ns: float
    n_trials: int
    ep_off_ang_rmse_deg: float
    ce_detect_rate: float
    ep_on_cpi1_coast_rmse_deg: float
    ep_on_cpi2_hop_rmse_deg: float


@dataclass(frozen=True)
class RVGPOSweepPoint:
    jsr_db: float
    pull_rate_mps: float
    n_trials: int
    unguarded_break_rate: float
    ep_break_rate: float
    unguarded_max_r_err_m: float
    ep_max_r_err_m: float
    ep_max_v_err_mps: float
    rvgpo_flag_rate: float


@dataclass(frozen=True)
class StressReport:
    seed: int
    n_trials: int
    sidelobe: tuple[SidelobeSweepPoint, ...]
    isrj: tuple[ISRJSweepPoint, ...]
    crosseye: tuple[CrossEyeSweepPoint, ...]
    rvgpo: tuple[RVGPOSweepPoint, ...]


def _random_tr_health(
    arr: ArrayConfig,
    fail_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build element health mask (1.0 healthy, 0.0 failed) keeping >=2 per subarray."""
    health = np.ones(arr.n_elem, dtype=np.float64)
    n_fail = int(round(fail_frac * arr.n_elem))
    if n_fail <= 0:
        return health

    candidates: list[int] = []
    for idx_group in subarray_indices(arr):
        perm = rng.permutation(idx_group)
        candidates.extend(int(i) for i in perm[2:])

    n_fail = min(n_fail, len(candidates))
    chosen = rng.choice(candidates, size=n_fail, replace=False)
    health[chosen] = 0.0
    return health


def _ang_err_deg(u_est: float, v_est: float, az_true: float, el_true: float) -> float:
    az_est, el_est = uv_to_azel(u_est, v_est)
    return math.degrees(math.hypot(float(az_est) - az_true, float(el_est) - el_true))


def _match_target(
    dets: list[Detection],
    range_m: float,
    vr_mps: float,
    r_tol_m: float = 10.0,
    v_tol_mps: float = 4.0,
) -> Detection | None:
    matches = [
        d for d in dets if abs(d.range_m - range_m) <= r_tol_m and abs(d.vr_mps - vr_mps) <= v_tol_mps
    ]
    if not matches:
        return None
    return min(matches, key=lambda d: abs(d.range_m - range_m))


def _rmse(errs: list[float]) -> float:
    if not errs:
        return math.nan
    arr = np.asarray(errs, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


def sweep_sidelobe_tr_degradation(
    jnr_grid_db: tuple[float, ...] = (10.0, 20.0, 30.0),
    tr_fail_grid: tuple[float, ...] = (0.0, 0.10, 0.25),
    n_trials: int = 4,
    seed: int = 2026,
    ep_cfg: EPConfig | None = None,
) -> list[SidelobeSweepPoint]:
    """Sweep sidelobe jammer JNR and random T/R module failure fraction."""
    if ep_cfg is None:
        ep_cfg = EPConfig()
    rng = np.random.default_rng(seed)
    arr = ArrayConfig(phase_bits=6, taper="uniform")
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    pulse = generate_pulse(wf)

    tgt = TargetState(
        range_m=7500.0,
        vr_mps=55.0,
        az_rad=math.radians(1.0),
        el_rad=math.radians(-0.6),
        snr_elem_sample_db=-18.0,
    )

    results: list[SidelobeSweepPoint] = []
    for jnr_db in jnr_grid_db:
        sl_cfg = SidelobeJammerConfig(
            az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=jnr_db
        )
        scen = JammerScenario(sidelobe=(sl_cfg,))
        for fail_frac in tr_fail_grid:
            off_noises: list[float] = []
            on_noises: list[float] = []
            off_hits = 0
            on_hits = 0
            off_ang_errs: list[float] = []
            on_ang_errs: list[float] = []

            for _ in range(n_trials):
                health = _random_tr_health(arr, fail_frac, rng)
                T = build_subarray_matrix(arr, 0.0, 0.0, tr_health=health)
                cpi = synthesize_ea_cpi(radar, [tgt], T, pulse, scenario=scen, rng=rng)

                det_off, tel_off = extract_detections(
                    radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=False
                )
                det_on, tel_on = extract_detections(
                    radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True
                )
                off_noises.append(float(tel_off["noise_floor_db"]))
                on_noises.append(float(tel_on["noise_floor_db"]))

                m_off = _match_target(det_off, tgt.range_m, tgt.vr_mps)
                if m_off is not None:
                    off_hits += 1
                    off_ang_errs.append(_ang_err_deg(m_off.u, m_off.v, tgt.az_rad, tgt.el_rad))

                m_on = _match_target(det_on, tgt.range_m, tgt.vr_mps)
                if m_on is not None:
                    on_hits += 1
                    on_ang_errs.append(_ang_err_deg(m_on.u, m_on.v, tgt.az_rad, tgt.el_rad))

            results.append(
                SidelobeSweepPoint(
                    jnr_elem_db=float(jnr_db),
                    tr_fail_frac=float(fail_frac),
                    n_trials=n_trials,
                    ep_off_noise_db=float(np.mean(off_noises)),
                    ep_on_noise_db=float(np.mean(on_noises)),
                    ep_off_pd=off_hits / n_trials,
                    ep_on_pd=on_hits / n_trials,
                    ep_off_ang_rmse_deg=_rmse(off_ang_errs),
                    ep_on_ang_rmse_deg=_rmse(on_ang_errs),
                )
            )
    return results


def sweep_isrj_jsr_duty(
    jsr_grid_db: tuple[float, ...] = (5.0, 10.0, 15.0, 25.0),
    duty_modes: tuple[tuple[float, int], ...] = ((1.0, 1), (0.8, 2), (0.5, 3)),
    n_trials: int = 4,
    seed: int = 2026,
    ep_cfg: EPConfig | None = None,
) -> list[ISRJSweepPoint]:
    """Sweep mainlobe ISRJ JSR and slice-width / repeat duty modes."""
    if ep_cfg is None:
        ep_cfg = EPConfig()
    rng = np.random.default_rng(seed + 100)
    arr = ArrayConfig(phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)

    tgt = TargetState(
        range_m=7500.0,
        vr_mps=50.0,
        az_rad=math.radians(0.8),
        el_rad=math.radians(-0.4),
        snr_elem_sample_db=-18.0,
    )

    results: list[ISRJSweepPoint] = []
    for slice_us, n_rep in duty_modes:
        for jsr_db in jsr_grid_db:
            isrj_cfg = ISRJConfig(
                jsr_db=jsr_db, slice_width_s=slice_us * 1e-6, n_repeats=n_rep
            )
            scen = JammerScenario(isrj=(isrj_cfg,))
            off_hits = 0
            on_hits = 0
            off_false: list[int] = []
            on_false: list[int] = []
            on_r_errs: list[float] = []
            flag_hits = 0

            for _ in range(n_trials):
                cpi = synthesize_ea_cpi(radar, [tgt], T, pulse, scenario=scen, rng=rng)
                det_off, _ = extract_detections(
                    radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=False
                )
                det_on, tel_on = extract_detections(
                    radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True
                )

                if _match_target(det_off, tgt.range_m, tgt.vr_mps) is not None:
                    off_hits += 1
                m_on = _match_target(det_on, tgt.range_m, tgt.vr_mps)
                if m_on is not None:
                    on_hits += 1
                    on_r_errs.append(abs(m_on.range_m - tgt.range_m))

                off_false.append(
                    sum(
                        1
                        for d in det_off
                        if abs(d.range_m - tgt.range_m) > 12.0 or abs(d.vr_mps - tgt.vr_mps) > 5.0
                    )
                )
                on_false.append(
                    sum(
                        1
                        for d in det_on
                        if abs(d.range_m - tgt.range_m) > 12.0 or abs(d.vr_mps - tgt.vr_mps) > 5.0
                    )
                )
                if tel_on["isrj_detected"]:
                    flag_hits += 1

            results.append(
                ISRJSweepPoint(
                    jsr_db=float(jsr_db),
                    slice_width_us=float(slice_us),
                    n_repeats=int(n_rep),
                    n_trials=n_trials,
                    ep_off_pd=off_hits / n_trials,
                    ep_on_pd=on_hits / n_trials,
                    ep_off_false_dets=float(np.mean(off_false)),
                    ep_on_false_dets=float(np.mean(on_false)),
                    ep_on_range_rmse_m=_rmse(on_r_errs),
                    isrj_flag_rate=flag_hits / n_trials,
                )
            )
    return results


def sweep_crosseye_agility(
    jsr_grid_db: tuple[float, ...] = (20.0, 26.0, 32.0, 36.0),
    mismatch_grid_ns: tuple[float, ...] = (0.0, 0.5, 2.0),
    n_trials: int = 4,
    seed: int = 2026,
    ep_cfg: EPConfig | None = None,
) -> list[CrossEyeSweepPoint]:
    """Sweep Cross-Eye JSR and RF path-delay dispersion across 2-CPI frequency agility."""
    if ep_cfg is None:
        ep_cfg = EPConfig()
    rng = np.random.default_rng(seed + 200)
    wf = WaveformConfig()
    pulse = generate_pulse(wf)
    arr1 = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    radar1 = RadarConfig(array=arr1, waveform=wf)
    T1 = build_subarray_matrix(arr1, 0.0, 0.0)

    host1 = TargetState(
        range_m=5000.0, vr_mps=45.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0
    )
    host2 = TargetState(
        range_m=5000.0 - 45.0 * 0.1,
        vr_mps=45.0,
        az_rad=0.0,
        el_rad=0.0,
        snr_elem_sample_db=-18.0,
    )

    results: list[CrossEyeSweepPoint] = []
    for mismatch_ns in mismatch_grid_ns:
        for jsr_db in jsr_grid_db:
            ce_cfg = CrossEyeConfig(
                baseline_m=14.0,
                amp_ratio=0.92,
                phase_rad=math.radians(178.0),
                jsr_db=jsr_db,
                f_cal_hz=10.0e9,
                path_delay_mismatch_s=mismatch_ns * 1e-9,
            )
            scen = JammerScenario(crosseye=(ce_cfg,))

            off_errs: list[float] = []
            cpi1_errs: list[float] = []
            cpi2_errs: list[float] = []
            detect_hits = 0

            for _ in range(n_trials):
                cpi1 = synthesize_ea_cpi(radar1, [host1], T1, pulse, scenario=scen, rng=rng)
                det_off, _ = extract_detections(
                    radar1, T1, cpi1, pulse, ep_cfg=ep_cfg, enable_ep=False
                )
                det_on1, tel1 = extract_detections(
                    radar1, T1, cpi1, pulse, ep_cfg=ep_cfg, enable_ep=True
                )

                if det_off:
                    m_off = _match_target(det_off, host1.range_m, host1.vr_mps) or det_off[0]
                    off_errs.append(_ang_err_deg(m_off.u, m_off.v, 0.0, 0.0))

                if tel1["crosseye_detected"]:
                    detect_hits += 1

                tracker = KinematicEPTracker(
                    init_range_m=5005.0,
                    init_vr_mps=45.0,
                    init_u=0.0,
                    init_v=0.0,
                    nominal_f0_hz=10.0e9,
                )
                st1 = tracker.step(det_on1, dt_s=0.1, ep_cfg=ep_cfg)
                cpi1_errs.append(_ang_err_deg(float(st1.x[2]), float(st1.x[3]), 0.0, 0.0))

                arr2 = ArrayConfig(f0_hz=st1.next_f0_hz, phase_bits=6)
                radar2 = RadarConfig(array=arr2, waveform=wf)
                T2 = build_subarray_matrix(arr2, 0.0, 0.0)
                cpi2 = synthesize_ea_cpi(radar2, [host2], T2, pulse, scenario=scen, rng=rng)
                det_on2, _ = extract_detections(
                    radar2, T2, cpi2, pulse, ep_cfg=ep_cfg, enable_ep=True
                )
                st2 = tracker.step(det_on2, dt_s=0.1, ep_cfg=ep_cfg)
                cpi2_errs.append(_ang_err_deg(float(st2.x[2]), float(st2.x[3]), 0.0, 0.0))

            results.append(
                CrossEyeSweepPoint(
                    jsr_db=float(jsr_db),
                    path_delay_mismatch_ns=float(mismatch_ns),
                    n_trials=n_trials,
                    ep_off_ang_rmse_deg=_rmse(off_errs),
                    ce_detect_rate=detect_hits / n_trials,
                    ep_on_cpi1_coast_rmse_deg=_rmse(cpi1_errs),
                    ep_on_cpi2_hop_rmse_deg=_rmse(cpi2_errs),
                )
            )
    return results


def sweep_rvgpo_engagement(
    jsr_grid_db: tuple[float, ...] = (10.0, 16.0, 22.0),
    pull_rate_grid_mps: tuple[float, ...] = (25.0, 50.0, 90.0),
    n_trials: int = 2,
    seed: int = 2026,
    ep_cfg: EPConfig | None = None,
) -> list[RVGPOSweepPoint]:
    """Sweep 11-CPI synchronized RVGPO engagement across JSR and initial pull rate."""
    if ep_cfg is None:
        ep_cfg = EPConfig()
    rng = np.random.default_rng(seed + 300)
    arr = ArrayConfig(phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)

    r0 = 8000.0
    vr0 = 50.0
    az0 = math.radians(0.5)
    el0 = math.radians(-0.3)
    u0, v0 = azel_to_uv(az0, el0)
    dt = 0.1

    results: list[RVGPOSweepPoint] = []
    for pull_rate in pull_rate_grid_mps:
        for jsr_db in jsr_grid_db:
            rv_cfg = RVGPOConfig(
                jsr_db=jsr_db,
                dwell_s=0.2,
                pulloff_s=0.6,
                range_pull_rate_mps=pull_rate,
                range_pull_accel_mps2=30.0,
                synchronized=True,
            )
            scen = JammerScenario(rvgpo=(rv_cfg,))
            ung_breaks = 0
            ep_breaks = 0
            ung_r_worst = 0.0
            ep_r_worst = 0.0
            ep_v_worst = 0.0
            flagged_trials = 0

            for _ in range(n_trials):
                tracker = KinematicEPTracker(
                    init_range_m=r0,
                    init_vr_mps=vr0,
                    init_u=float(u0),
                    init_v=float(v0),
                    nominal_f0_hz=arr.f0_hz,
                )
                trial_ung_r = 0.0
                trial_ung_v = 0.0
                trial_ep_r = 0.0
                trial_ep_v = 0.0
                trial_flag = False

                for k in range(11):
                    t_k = k * dt
                    r_true = r0 - vr0 * t_k
                    host_k = TargetState(
                        range_m=r_true,
                        vr_mps=vr0,
                        az_rad=az0,
                        el_rad=el0,
                        snr_elem_sample_db=-15.0,
                    )
                    cpi = synthesize_ea_cpi(
                        radar, [host_k], T, pulse, scenario=scen, t_cpi_start_s=t_k, rng=rng
                    )
                    dets, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True)
                    if dets:
                        trial_ung_r = max(trial_ung_r, abs(dets[0].range_m - r_true))
                        trial_ung_v = max(trial_ung_v, abs(dets[0].vr_mps - vr0))
                    st = tracker.step(dets, dt_s=dt, ep_cfg=ep_cfg)
                    trial_ep_r = max(trial_ep_r, abs(float(st.x[0]) - r_true))
                    trial_ep_v = max(trial_ep_v, abs(float(st.x[1]) - vr0))
                    if st.rvgpo_flagged:
                        trial_flag = True

                if trial_ung_r > 15.0 or trial_ung_v > 10.0:
                    ung_breaks += 1
                if trial_ep_r > 15.0 or trial_ep_v > 10.0:
                    ep_breaks += 1
                if trial_flag:
                    flagged_trials += 1
                ung_r_worst = max(ung_r_worst, trial_ung_r)
                ep_r_worst = max(ep_r_worst, trial_ep_r)
                ep_v_worst = max(ep_v_worst, trial_ep_v)

            results.append(
                RVGPOSweepPoint(
                    jsr_db=float(jsr_db),
                    pull_rate_mps=float(pull_rate),
                    n_trials=n_trials,
                    unguarded_break_rate=ung_breaks / n_trials,
                    ep_break_rate=ep_breaks / n_trials,
                    unguarded_max_r_err_m=ung_r_worst,
                    ep_max_r_err_m=ep_r_worst,
                    ep_max_v_err_mps=ep_v_worst,
                    rvgpo_flag_rate=flagged_trials / n_trials,
                )
            )
    return results


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Format aligned ASCII table for terminal inspection."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))
    hdr_line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "-+-".join("-" * widths[i] for i in range(len(headers)))
    body = [
        " | ".join(val.rjust(widths[i]) if i > 0 else val.ljust(widths[i]) for i, val in enumerate(r))
        for r in rows
    ]
    return "\n".join([hdr_line, sep_line, *body])


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_csv(path: Path, items: tuple[Any, ...] | list[Any]) -> None:
    if not items:
        return
    dicts = [asdict(item) for item in items]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(dicts[0].keys()))
        writer.writeheader()
        writer.writerows(dicts)


def save_stress_report(report: StressReport, out_dir: str | Path) -> dict[str, Path]:
    """Save StressReport as sanitized JSON and per-sweep CSV files."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    json_path = dest / "stress_report.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(asdict(report)), fh, indent=2, allow_nan=False)

    paths: dict[str, Path] = {"json": json_path}
    csv_map = {
        "sidelobe": (dest / "sidelobe_tr.csv", report.sidelobe),
        "isrj": (dest / "isrj_jsr_duty.csv", report.isrj),
        "crosseye": (dest / "crosseye_agility.csv", report.crosseye),
        "rvgpo": (dest / "rvgpo_engagement.csv", report.rvgpo),
    }
    for key, (csv_path, items) in csv_map.items():
        _write_csv(csv_path, items)
        paths[key] = csv_path
    return paths
