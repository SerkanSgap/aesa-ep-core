"""Profile real-time FLOP complexity and single-core CPU latency for aesa-ep-core."""

from __future__ import annotations

import os

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np
from scipy.fft import fft, fftshift

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aesa_ep.array import build_subarray_matrix, calibrate_monopulse_slope  # noqa: E402
from aesa_ep.clutter import ClutterConfig, clutter_depression_sin_cos, synthesize_clutter_cpi  # noqa: E402
from aesa_ep.complexity import estimate_cpi_flops  # noqa: E402
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig  # noqa: E402
from aesa_ep.ea import (  # noqa: E402
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    SidelobeJammerConfig,
    synthesize_ea_cpi,
)
from aesa_ep.ep import (  # noqa: E402
    EPConfig,
    analyze_crosseye_wavefront,
    apply_isrj_ep,
    estimate_interference_covariance,
    lcmv_monopulse_weights,
)
from aesa_ep.geometry import azel_to_uv  # noqa: E402
from aesa_ep.processing import _doppler_window, ca_cfar_2d, form_monopulse_cubes  # noqa: E402
from aesa_ep.stap import STAPConfig, jdl_stap_rd_map  # noqa: E402
from aesa_ep.tracker import KinematicEPTracker, extract_detections  # noqa: E402
from aesa_ep.waveform import generate_pulse, pulse_compress  # noqa: E402


def _bench(fn: Callable[[], object], n_runs: int = 15, n_warmup: int = 2) -> tuple[float, float]:
    for _ in range(n_warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if n_runs > 1 else 0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark FLOP budget and per-stage latency.")
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper" / "data")
    args = parser.parse_args()

    arr = ArrayConfig(phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    ep_cfg = EPConfig()
    stap_cfg = STAPConfig()
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    rng = np.random.default_rng(2026)

    tgt = TargetState(
        range_m=7500.0, vr_mps=50.0, az_rad=math.radians(0.8), el_rad=math.radians(-0.4), snr_elem_sample_db=-18.0
    )
    scen = JammerScenario(
        sidelobe=(SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0),),
        isrj=(ISRJConfig(jsr_db=20.0, slice_width_s=0.5e-6, n_repeats=3),),
        crosseye=(CrossEyeConfig(baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=26.0),),
    )
    cpi = synthesize_ea_cpi(radar, [tgt], T, pulse, scenario=scen, rng=rng)

    # Precompute intermediate arrays for isolated stage benchmarks
    cov = estimate_interference_covariance(cpi, censor_top_frac=ep_cfg.censor_top_frac)
    sp = lcmv_monopulse_weights(arr, T, 0.0, 0.0, cov, diag_load_db=ep_cfg.diag_load_db)
    sum_cube, daz_cube, del_cube = form_monopulse_cubes(cpi, sp.w_sum, sp.w_daz, sp.w_del)
    w_d = _doppler_window("hann", wf.n_pulses)
    rd_sum, isrj_rep = apply_isrj_ep(sum_cube, pulse, doppler_window="hann", range_window="taylor", cfg=ep_cfg)
    pwr_map = np.abs(rd_sum) ** 2
    eigvals, eigvecs = np.linalg.eigh(cov)
    u_jam = eigvecs[:, eigvals > 4.0 * sp.noise_floor_est]
    proj_perp = np.eye(arr.n_sub, dtype=np.complex128) - u_jam @ u_jam.conj().T
    z_sub = np.ones(arr.n_sub, dtype=np.complex128)
    u0, v0 = azel_to_uv(tgt.az_rad, tgt.el_rad)
    tracker = KinematicEPTracker(7502.0, 50.0, float(u0), float(v0), arr.f0_hz)
    dets, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True)

    # Look-down STAP fixture
    cl = ClutterConfig(platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=25.0, ref_range_m=7500.0)
    sin_el, _ = clutter_depression_sin_cos(cl)
    el0 = math.asin(sin_el)
    radar_cl = RadarConfig(array=arr, waveform=wf, steer_el_rad=el0)
    T_cl = build_subarray_matrix(arr, 0.0, sin_el)
    cpi_cl = synthesize_clutter_cpi(radar_cl, cl, T_cl, pulse, rng=rng)

    def _stage_lcmv() -> None:
        c_hat = estimate_interference_covariance(cpi, censor_top_frac=ep_cfg.censor_top_frac)
        _ = lcmv_monopulse_weights(arr, T, 0.0, 0.0, c_hat, diag_load_db=ep_cfg.diag_load_db)
        _ = calibrate_monopulse_slope(arr, T, sp.w_sum, sp.w_daz, sp.w_del, 0.0, 0.0)

    def _stage_rd_2d() -> None:
        sc, dac, dec = form_monopulse_cubes(cpi, sp.w_sum, sp.w_daz, sp.w_del)
        for cube in (sc, dac, dec):
            df = fftshift(fft(cube * w_d[:, None], axis=0), axes=0)
            _ = pulse_compress(df, pulse, window="taylor")
        df_sub = fftshift(fft(cpi * w_d[None, :, None], axis=1), axes=1)
        _ = pulse_compress(df_sub, pulse, window="taylor")

    def _stage_isrj() -> None:
        _ = apply_isrj_ep(sum_cube, pulse, doppler_window="hann", range_window="taylor", cfg=ep_cfg)

    def _stage_cfar_ce_trk() -> None:
        _ = ca_cfar_2d(pwr_map, pfa=1e-6, guard=(2, 2), train=(4, 6))
        _ = analyze_crosseye_wavefront(arr, T, z_sub, float(u0), float(v0), 0.05, 0.01, 1e3, ep_cfg=ep_cfg, proj_perp=proj_perp)
        _ = tracker.step(dets, dt_s=0.1, ep_cfg=ep_cfg)

    def _stage_lcmv_rmb512() -> None:
        c_hat = estimate_interference_covariance(cpi, censor_top_frac=ep_cfg.censor_top_frac, max_snapshots=512)
        _ = lcmv_monopulse_weights(arr, T, 0.0, 0.0, c_hat, diag_load_db=ep_cfg.diag_load_db)
        _ = calibrate_monopulse_slope(arr, T, sp.w_sum, sp.w_daz, sp.w_del, 0.0, 0.0)

    def _stage_rd_lazy() -> None:
        sc = np.tensordot(sp.w_sum.conj(), cpi, axes=(0, 0))
        _ = pulse_compress(fftshift(fft(sc * w_d[:, None], axis=0), axes=0), pulse, window="taylor")

    ep_cfg_rmb = EPConfig(rmb_max_snapshots=512)
    timings = {
        "lcmv_censored": _bench(_stage_lcmv, n_runs=args.runs),
        "lcmv_rmb_512": _bench(_stage_lcmv_rmb512, n_runs=args.runs),
        "monopulse_2d_rd": _bench(_stage_rd_2d, n_runs=args.runs),
        "monopulse_1beam_lazy": _bench(_stage_rd_lazy, n_runs=args.runs),
        "isrj_masked_omp": _bench(_stage_isrj, n_runs=args.runs),
        "cfar_crosseye_tracker": _bench(_stage_cfar_ce_trk, n_runs=args.runs),
        "ep_off_end_to_end": _bench(lambda: extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=False), n_runs=args.runs),
        "ep_on_end_to_end": _bench(lambda: extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True), n_runs=args.runs),
        "ep_on_rmb512_fast": _bench(lambda: extract_detections(radar, T, cpi, pulse, ep_cfg=ep_cfg_rmb, enable_ep=True), n_runs=args.runs),
        "jdl_stap_48dof": _bench(lambda: jdl_stap_rd_map(radar_cl, T_cl, cpi_cl, pulse, 0.0, sin_el, stap_cfg=stap_cfg), n_runs=args.runs),
    }

    n_isrj_bins = max(1, len(isrj_rep))
    flops_full = estimate_cpi_flops(radar, ep_cfg, stap_cfg, n_isrj_bins=n_isrj_bins)
    flops_rmb = estimate_cpi_flops(radar, ep_cfg, stap_cfg, n_isrj_bins=n_isrj_bins, rmb_decimated_snapshots=512)
    flops_v3_lazy = estimate_cpi_flops(
        radar, ep_cfg, stap_cfg, n_isrj_bins=n_isrj_bins, lazy_peak_monopulse=True, integral_cfar=True
    )
    flops_v3_rmb = estimate_cpi_flops(
        radar,
        ep_cfg,
        stap_cfg,
        n_isrj_bins=n_isrj_bins,
        rmb_decimated_snapshots=512,
        lazy_peak_monopulse=True,
        integral_cfar=True,
    )

    rows = []
    for key in ("lcmv_censored", "monopulse_2d_rd", "isrj_masked_omp", "cfar_crosseye_tracker", "ep_on_end_to_end", "jdl_stap_48dof"):
        flop_key = "ep_total_no_stap" if key == "ep_on_end_to_end" else key
        mflops = flops_full["stages"][flop_key]["mflops"]
        gflops_s = flops_full["stages"][flop_key]["gflops_per_s"]
        lat_m, lat_s = timings[key]
        rows.append(
            {
                "stage": key,
                "mflops": mflops,
                "req_gflops_per_s_6p4ms": gflops_s,
                "python_latency_mean_ms": round(lat_m, 2),
                "python_latency_std_ms": round(lat_s, 2),
            }
        )

    bundle = {
        "n_runs": args.runs,
        "n_isrj_candidate_bins_profiled": len(isrj_rep),
        "flops_full_cpi": flops_full,
        "flops_rmb_decimated_512": flops_rmb,
        "flops_v3_lazy_full_scm": flops_v3_lazy,
        "flops_v3_optimized_rmb512": flops_v3_rmb,
        "timings_ms": {k: {"mean": round(m, 2), "std": round(s, 2)} for k, (m, s) in timings.items()},
        "table_rows": rows,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "exp7_complexity.json"
    csv_path = args.out_dir / "exp7_complexity.csv"
    json_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"CPI duration: {flops_full['cpi_duration_ms']} ms | ISRJ active bins: {len(isrj_rep)}")
    for r in rows:
        print(
            f"  {r['stage']:<22} | {r['mflops']:8.2f} MFLOPs | {r['req_gflops_per_s_6p4ms']:6.3f} GFLOP/s | "
            f"{r['python_latency_mean_ms']:6.2f} +/- {r['python_latency_std_ms']:.2f} ms"
        )
    print(f"Saved -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
