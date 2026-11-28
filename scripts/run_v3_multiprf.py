"""Reproducible v3 experiment: staggered multi-PRF Doppler unfolding under EA.

Generates `paper/data/exp9_v3_multiprf.json` and `paper/data/exp9_multiprf_sweep.csv`:
  Part 9A: Supersonic/transonic velocity sweep vr in {40, 95, 160, 260, 420} m/s
           under concurrent 18 dB sidelobe jamming + 15 dB ISRJ (1.0 us, 1x),
           comparing single-PRF (10 kHz) vs. 3-PRF staggered (10.0, 11.111, 12.5 kHz).
  Part 9B: 3g accelerating target (vr0 = 50 m/s, ar = 30 m/s^2 -> 80 m/s over 1.0 s)
           crossing the +75.0 m/s X-band 10 kHz PRF blind speed under 16 dB RVGPO.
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

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aesa_ep.array import build_subarray_matrix  # noqa: E402
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig  # noqa: E402
from aesa_ep.ea import (  # noqa: E402
    ISRJConfig,
    JammerScenario,
    RVGPOConfig,
    SidelobeJammerConfig,
    synthesize_ea_cpi,
)
from aesa_ep.ep import EPConfig  # noqa: E402
from aesa_ep.geometry import azel_to_uv, uv_to_azel  # noqa: E402
from aesa_ep.multiprf import StaggeredPRFConfig, run_staggered_prf_dwell  # noqa: E402
from aesa_ep.tracker import Detection, KinematicEPTracker, extract_detections  # noqa: E402
from aesa_ep.waveform import generate_pulse  # noqa: E402


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def _rmse(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


def _worker_9a_point(args: tuple[float, int, int]) -> dict[str, Any]:
    vr_true, n_trials, seed = args
    rng = np.random.default_rng(seed)
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    base_wf = WaveformConfig()
    T = build_subarray_matrix(arr, 0.0, 0.0)
    ep_cfg = EPConfig(rmb_max_snapshots=512)
    prf_cfg = StaggeredPRFConfig()

    scen = JammerScenario(
        sidelobe=(SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0),),
        isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),),
    )
    r0 = 6500.0
    tgt = TargetState(
        range_m=r0,
        vr_mps=vr_true,
        az_rad=math.radians(0.8),
        el_rad=math.radians(-0.5),
        snr_elem_sample_db=-18.0,
    )

    err_single: list[float] = []
    err_multi: list[float] = []
    v_single_est: list[float] = []
    v_multi_est: list[float] = []
    unfold_ok = 0
    consistent_ok = 0
    det_ok = 0

    for _ in range(n_trials):
        res = run_staggered_prf_dwell(
            arr,
            base_wf,
            [tgt],
            T,
            prf_cfg=prf_cfg,
            scenario=scen,
            ep_cfg=ep_cfg,
            enable_ep=True,
            expected_range_m=r0,
            rng=rng,
        )
        if not res["detected"] or res["unfold"] is None:
            continue
        det_ok += 1
        unf = res["unfold"]
        vs = float(res["single_prf_vr_mps"])
        vm = float(unf.vr_unfolded_mps)
        v_single_est.append(vs)
        v_multi_est.append(vm)
        err_single.append(vs - vr_true)
        err_multi.append(vm - vr_true)
        if unf.consistent:
            consistent_ok += 1
        if abs(vm - vr_true) <= 2.0:
            unfold_ok += 1

    ms, ss = _mean_std(v_single_est)
    mm, sm = _mean_std(v_multi_est)
    return {
        "vr_true_mps": vr_true,
        "mach_equiv": round(vr_true / 340.0, 2),
        "n_trials": n_trials,
        "detect_rate": round(det_ok / n_trials, 4),
        "single_prf_vr_mean_mps": round(ms, 2),
        "single_prf_vr_std_mps": round(ss, 2),
        "single_prf_rmse_mps": round(_rmse(err_single), 3),
        "multiprf_vr_mean_mps": round(mm, 2),
        "multiprf_vr_std_mps": round(sm, 2),
        "multiprf_rmse_mps": round(_rmse(err_multi), 3),
        "unfold_success_rate": round(unfold_ok / n_trials, 4),
        "consistency_rate": round(consistent_ok / n_trials, 4),
    }


def _worker_9b_crossing(args: tuple[int, int]) -> dict[str, Any]:
    n_trials, seed = args
    rng = np.random.default_rng(seed)
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    base_wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=base_wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(base_wf)
    ep_cfg = EPConfig(rmb_max_snapshots=512)
    prf_cfg = StaggeredPRFConfig()

    r0 = 8000.0
    vr0 = 50.0
    ar = 30.0  # Crosses 75.0 m/s single-PRF blind speed at t = 0.833 s -> 80.0 m/s at t = 1.0 s
    az0 = math.radians(0.5)
    el0 = math.radians(-0.3)
    az_rate = math.radians(1.5)
    dt = 0.1
    rv_cfg = RVGPOConfig(
        jsr_db=16.0, dwell_s=0.2, pulloff_s=0.6, range_pull_rate_mps=50.0, range_pull_accel_mps2=30.0, synchronized=True
    )
    scen_rv = JammerScenario(rvgpo=(rv_cfg,))

    single_max_v: list[float] = []
    multi_max_v: list[float] = []
    multi_max_r: list[float] = []
    multi_max_ang: list[float] = []
    multi_breaks = 0
    single_breaks = 0

    for _ in range(n_trials):
        u0, v0 = azel_to_uv(az0, el0)
        trk_s = KinematicEPTracker(r0, vr0, float(u0), float(v0), arr.f0_hz, sigma_a_mps2=45.0)
        trk_m = KinematicEPTracker(r0, vr0, float(u0), float(v0), arr.f0_hz, sigma_a_mps2=45.0)
        mv_s = 0.0
        mv_m = 0.0
        mr_m = 0.0
        ma_m = 0.0

        for k in range(11):
            t = k * dt
            r_true = r0 - vr0 * t - 0.5 * ar * (t * t)
            vr_true = vr0 + ar * t
            az_true = az0 + az_rate * t
            el_true = el0
            tgt_k = TargetState(
                range_m=r_true,
                vr_mps=vr_true,
                az_rad=az_true,
                el_rad=el_true,
                snr_elem_sample_db=-18.0,
                ar_mps2=ar,
                az_rate_radps=az_rate,
            )

            # A. Single-PRF EP
            cpi_s = synthesize_ea_cpi(radar, [tgt_k], T, pulse, scenario=scen_rv, t_cpi_start_s=t, rng=rng)
            dets_s, _ = extract_detections(radar, T, cpi_s, pulse, ep_cfg=ep_cfg, enable_ep=True)
            if k > 0:
                st_s = trk_s.step(dets_s, dt_s=dt, ep_cfg=ep_cfg)
                mv_s = max(mv_s, abs(float(st_s.x[1]) - vr_true))

            # B. 3-PRF Staggered EP with leading-edge range anchor from Kalman prediction
            r_pred = float(trk_m.state.x[0] - trk_m.state.x[1] * dt) if k > 0 else r0
            res_m = run_staggered_prf_dwell(
                arr,
                base_wf,
                [tgt_k],
                T,
                prf_cfg=prf_cfg,
                scenario=scen_rv,
                ep_cfg=ep_cfg,
                enable_ep=True,
                t_start_s=t,
                expected_range_m=r_pred,
                rng=rng,
            )
            if k > 0 and res_m["detected"] and res_m["unfold"] is not None:
                syn_det = Detection(
                    range_m=res_m["range_mean_m"],
                    vr_mps=res_m["unfold"].vr_unfolded_mps,
                    u=res_m["u_mean"],
                    v=res_m["v_mean"],
                    snr_db=30.0,
                    im_az=0.0,
                    im_el=0.0,
                    wf_residual=0.0,
                    crosseye_flag=False,
                    isrj_flag=False,
                    kd=0,
                    kr=0,
                )
                st_m = trk_m.step([syn_det], dt_s=dt, ep_cfg=ep_cfg)
                mr_m = max(mr_m, abs(float(st_m.x[0]) - r_true))
                mv_m = max(mv_m, abs(float(st_m.x[1]) - vr_true))
                az_est, el_est = uv_to_azel(float(st_m.x[2]), float(st_m.x[3]))
                ma_m = max(ma_m, math.degrees(math.hypot(float(az_est) - az_true, float(el_est) - el_true)))

        single_max_v.append(mv_s)
        multi_max_v.append(mv_m)
        multi_max_r.append(mr_m)
        multi_max_ang.append(ma_m)
        if mv_s > 25.0:
            single_breaks += 1
        if mr_m > 12.0 or mv_m > 10.0:
            multi_breaks += 1

    mvs, svs = _mean_std(single_max_v)
    mvm, svm = _mean_std(multi_max_v)
    mrm, srm = _mean_std(multi_max_r)
    mam, sam = _mean_std(multi_max_ang)
    return {
        "n_trials": n_trials,
        "vr_range_mps": "50.0 -> 80.0 (crosses +75.0 m/s blind speed)",
        "single_prf_vr_fold_break_rate": round(single_breaks / n_trials, 4),
        "single_prf_max_v_err_mean_mps": round(mvs, 2),
        "single_prf_max_v_err_std_mps": round(svs, 2),
        "multiprf_break_rate": round(multi_breaks / n_trials, 4),
        "multiprf_max_r_err_mean_m": round(mrm, 3),
        "multiprf_max_r_err_std_m": round(srm, 3),
        "multiprf_max_v_err_mean_mps": round(mvm, 3),
        "multiprf_max_v_err_std_mps": round(svm, 3),
        "multiprf_max_ang_err_mean_deg": round(mam, 3),
        "multiprf_max_ang_err_std_deg": round(sam, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v3 staggered multi-PRF experiments.")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper" / "data")
    args = parser.parse_args()

    t0 = time.perf_counter()
    vr_grid = [40.0, 95.0, 160.0, 260.0, 420.0]
    print(f"[v3 Multi-PRF] Running 3-PRF unfolding & blind-speed crossing (N={args.trials}, {args.workers} workers)...")

    jobs_9a = [(vr, args.trials, args.seed + 9100 + i) for i, vr in enumerate(vr_grid)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        f_9a = [pool.submit(_worker_9a_point, job) for job in jobs_9a]
        f_9b = pool.submit(_worker_9b_crossing, (args.trials, args.seed + 9200))
        sweep_rows = [f.result() for f in f_9a]
        part9b = f_9b.result()

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "meta": {"seed": args.seed, "trials": args.trials, "elapsed_s": elapsed},
        "prfs_hz": [10000.0, round(20.0e6 / 1800.0, 2), 12500.0],
        "part9a_velocity_sweep": sweep_rows,
        "part9b_blind_speed_crossing": part9b,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "exp9_v3_multiprf.json"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    csv_path = args.out_dir / "exp9_multiprf_sweep.csv"
    fieldnames = list(sweep_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sweep_rows)

    print("9A Multi-PRF sweep:", sweep_rows)
    print("9B Blind-speed crossing:", part9b)
    print(f"Done in {elapsed:.2f} s -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
