"""Verification tests for Phase 4 Monte Carlo stress sweeps and report export."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from aesa_ep.benchmark import (
    StressReport,
    save_stress_report,
    sweep_crosseye_agility,
    sweep_isrj_jsr_duty,
    sweep_rvgpo_engagement,
    sweep_sidelobe_tr_degradation,
)


class TestBenchmarkVV(unittest.TestCase):
    def test_sidelobe_and_tr_failure_sweep(self) -> None:
        pts = sweep_sidelobe_tr_degradation(
            jnr_grid_db=(20.0,), tr_fail_grid=(0.25,), n_trials=2, seed=42
        )
        self.assertEqual(len(pts), 1)
        p = pts[0]
        self.assertGreater(p.ep_off_noise_db, 15.0)
        self.assertLess(p.ep_on_noise_db, 2.5)
        self.assertEqual(p.ep_on_pd, 1.0)
        self.assertLess(p.ep_on_ang_rmse_deg, 0.25)

    def test_isrj_sweep_eliminates_false_targets(self) -> None:
        pts = sweep_isrj_jsr_duty(
            jsr_grid_db=(10.0, 20.0), duty_modes=((1.0, 1),), n_trials=2, seed=42
        )
        self.assertEqual(len(pts), 2)
        for p in pts:
            self.assertGreaterEqual(p.ep_off_false_dets, 2.0)
            self.assertEqual(p.ep_on_false_dets, 0.0)
            self.assertEqual(p.ep_on_pd, 1.0)
            self.assertLess(p.ep_on_range_rmse_m, 6.0)

    def test_crosseye_agility_exposes_dispersionless_vs_dispersive_cases(self) -> None:
        pts = sweep_crosseye_agility(
            jsr_grid_db=(32.0,), mismatch_grid_ns=(0.0, 2.0), n_trials=2, seed=42
        )
        self.assertEqual(len(pts), 2)
        p_flat, p_disp = pts
        self.assertEqual(p_flat.ce_detect_rate, 1.0)
        self.assertLess(p_flat.ep_on_cpi1_coast_rmse_deg, 0.15)
        self.assertGreater(p_disp.ep_off_ang_rmse_deg, 0.8)
        self.assertEqual(p_disp.ce_detect_rate, 1.0)
        self.assertLess(p_disp.ep_on_cpi2_hop_rmse_deg, 0.20)

    def test_rvgpo_engagement_sweep_prevents_track_break(self) -> None:
        pts = sweep_rvgpo_engagement(
            jsr_grid_db=(16.0,), pull_rate_grid_mps=(50.0,), n_trials=2, seed=42
        )
        self.assertEqual(len(pts), 1)
        p = pts[0]
        self.assertEqual(p.unguarded_break_rate, 1.0)
        self.assertEqual(p.ep_break_rate, 0.0)
        self.assertLess(p.ep_max_r_err_m, 8.0)

    def test_save_stress_report_writes_valid_json_and_csv(self) -> None:
        sl = sweep_sidelobe_tr_degradation(jnr_grid_db=(30.0,), tr_fail_grid=(0.0,), n_trials=1, seed=7)
        isrj = sweep_isrj_jsr_duty(jsr_grid_db=(15.0,), duty_modes=((1.0, 1),), n_trials=1, seed=7)
        ce = sweep_crosseye_agility(jsr_grid_db=(32.0,), mismatch_grid_ns=(2.0,), n_trials=1, seed=7)
        rv = sweep_rvgpo_engagement(jsr_grid_db=(16.0,), pull_rate_grid_mps=(50.0,), n_trials=1, seed=7)
        report = StressReport(seed=7, n_trials=1, sidelobe=tuple(sl), isrj=tuple(isrj), crosseye=tuple(ce), rvgpo=tuple(rv))

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_stress_report(report, Path(tmpdir))
            self.assertEqual(set(paths.keys()), {"json", "sidelobe", "isrj", "crosseye", "rvgpo"})
            data = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(data["seed"], 7)
            for key in ("sidelobe", "isrj", "crosseye", "rvgpo"):
                with paths[key].open("r", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
