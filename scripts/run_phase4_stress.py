"""CLI runner for Phase 4 Monte Carlo EP stress-test sweeps."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

from aesa_ep.benchmark import (
    StressReport,
    format_table,
    save_stress_report,
    sweep_crosseye_agility,
    sweep_isrj_jsr_duty,
    sweep_rvgpo_engagement,
    sweep_sidelobe_tr_degradation,
)


def _fmt(val: float, spec: str) -> str:
    return "N/A" if not math.isfinite(val) else format(val, spec)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Monte Carlo EP stress sweeps.")
    parser.add_argument("--trials", type=int, default=4, help="Trials per grid point.")
    parser.add_argument("--seed", type=int, default=2026, help="Base PRNG seed.")
    parser.add_argument("--out-dir", type=str, default="outputs/phase4", help="Artifact directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rvgpo_trials = max(2, args.trials // 2)

    sl_res = sweep_sidelobe_tr_degradation(n_trials=args.trials, seed=args.seed)
    isrj_res = sweep_isrj_jsr_duty(n_trials=args.trials, seed=args.seed)
    ce_res = sweep_crosseye_agility(n_trials=args.trials, seed=args.seed)
    rv_res = sweep_rvgpo_engagement(n_trials=rvgpo_trials, seed=args.seed)

    report = StressReport(
        seed=args.seed,
        n_trials=args.trials,
        sidelobe=tuple(sl_res),
        isrj=tuple(isrj_res),
        crosseye=tuple(ce_res),
        rvgpo=tuple(rv_res),
    )
    paths = save_stress_report(report, Path(args.out_dir))
    elapsed = time.perf_counter() - t0

    print(f"Phase 4 Stress Benchmark (trials={args.trials}, rvgpo_trials={rvgpo_trials}, seed={args.seed}, elapsed={elapsed:.1f}s)")
    print("\n[1] Sidelobe Jammer + T/R Module Failure Sweep")
    print(
        format_table(
            ["JNR(dB)", "TR_Fail", "OFF_Floor", "ON_Floor", "OFF_Pd", "ON_Pd", "OFF_RMSE", "ON_RMSE"],
            [
                [
                    f"{p.jnr_elem_db:.0f}",
                    f"{100*p.tr_fail_frac:.0f}%",
                    f"{p.ep_off_noise_db:+.2f} dB",
                    f"{p.ep_on_noise_db:+.2f} dB",
                    f"{p.ep_off_pd:.2f}",
                    f"{p.ep_on_pd:.2f}",
                    _fmt(p.ep_off_ang_rmse_deg, ".3f") + " deg",
                    _fmt(p.ep_on_ang_rmse_deg, ".3f") + " deg",
                ]
                for p in sl_res
            ],
        )
    )

    print("\n[2] Mainlobe ISRJ JSR x Duty-Mode Sweep")
    print(
        format_table(
            ["Slice(us)", "Repeats", "JSR(dB)", "OFF_Pd", "ON_Pd", "OFF_False", "ON_False", "ON_R_RMSE", "FlagRate"],
            [
                [
                    f"{p.slice_width_us:.1f}",
                    f"{p.n_repeats}",
                    f"{p.jsr_db:.0f}",
                    f"{p.ep_off_pd:.2f}",
                    f"{p.ep_on_pd:.2f}",
                    f"{p.ep_off_false_dets:.1f}",
                    f"{p.ep_on_false_dets:.1f}",
                    _fmt(p.ep_on_range_rmse_m, ".2f") + " m",
                    f"{p.isrj_flag_rate:.2f}",
                ]
                for p in isrj_res
            ],
        )
    )

    print("\n[3] Cross-Eye JSR x Dispersion Sweep (2-CPI Agility)")
    print(
        format_table(
            ["Mismatch(ns)", "JSR(dB)", "OFF_RMSE", "CE_DetRate", "CPI1_Coast", "CPI2_Hop"],
            [
                [
                    f"{p.path_delay_mismatch_ns:.1f}",
                    f"{p.jsr_db:.0f}",
                    _fmt(p.ep_off_ang_rmse_deg, ".3f") + " deg",
                    f"{p.ce_detect_rate:.2f}",
                    f"{p.ep_on_cpi1_coast_rmse_deg:.3f} deg",
                    f"{p.ep_on_cpi2_hop_rmse_deg:.3f} deg",
                ]
                for p in ce_res
            ],
        )
    )

    print("\n[4] Synchronized RVGPO 11-CPI Engagement Sweep")
    print(
        format_table(
            ["Pull(m/s)", "JSR(dB)", "Ung_Brk", "EP_Brk", "Ung_MaxR", "EP_MaxR", "EP_MaxV", "FlagRate"],
            [
                [
                    f"{p.pull_rate_mps:.0f}",
                    f"{p.jsr_db:.0f}",
                    f"{p.unguarded_break_rate:.2f}",
                    f"{p.ep_break_rate:.2f}",
                    f"{p.unguarded_max_r_err_m:.1f} m",
                    f"{p.ep_max_r_err_m:.2f} m",
                    f"{p.ep_max_v_err_mps:.2f} m/s",
                    f"{p.rvgpo_flag_rate:.2f}",
                ]
                for p in rv_res
            ],
        )
    )

    print("\nSaved artifacts:")
    for key, path in paths.items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
