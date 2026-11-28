"""Verification tests for v3 optimizations (integral CFAR, RMB SCM, lazy monopulse) and multi-PRF unfolding."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.signal import convolve2d

from aesa_ep.array import build_subarray_matrix
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.ea import ISRJConfig, JammerScenario, SidelobeJammerConfig, synthesize_ea_cpi
from aesa_ep.ep import EPConfig, estimate_interference_covariance, lcmv_monopulse_weights
from aesa_ep.geometry import uv_to_azel
from aesa_ep.multiprf import StaggeredPRFConfig, run_staggered_prf_dwell, unfold_velocity_multiprf
from aesa_ep.processing import ca_cfar_2d
from aesa_ep.tracker import extract_detections
from aesa_ep.waveform import generate_pulse


class TestV3MultiPRFRT(unittest.TestCase):
    def test_integral_image_ca_cfar_matches_convolve2d_exact(self) -> None:
        rng = np.random.default_rng(1234)
        pm = rng.exponential(scale=1.0, size=(64, 500))
        pm[20, 120] = 1e4
        pm[50, 410] = 5e3

        det_fast, thr_fast = ca_cfar_2d(pm, pfa=1e-6, guard=(2, 2), train=(4, 6))

        gd, gr, td, tr = 2, 2, 4, 6
        kernel = np.ones((2 * (gd + td) + 1, 2 * (gr + tr) + 1), dtype=np.float64)
        kernel[td : td + 2 * gd + 1, tr : tr + 2 * gr + 1] = 0.0
        tsum = convolve2d(pm, kernel, mode="same", boundary="fill", fillvalue=0.0)
        tcnt = convolve2d(np.ones_like(pm), kernel, mode="same", boundary="fill", fillvalue=0.0)
        safe = np.maximum(tcnt, 1.0)
        alpha = safe * (np.power(1e-6, -1.0 / safe) - 1.0)
        thr_ref = alpha * (tsum / safe)
        det_ref = (tcnt >= 1.0) & (pm > thr_ref)

        np.testing.assert_array_equal(det_fast, det_ref)
        rel_err = float(np.max(np.abs(thr_fast - thr_ref) / np.maximum(thr_ref, 1e-12)))
        self.assertLess(rel_err, 1e-10)

    def test_rmb_512_scm_and_lazy_monopulse_preserve_ep_accuracy(self) -> None:
        rng = np.random.default_rng(2026)
        arr = ArrayConfig(phase_bits=6)
        wf = WaveformConfig()
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        pulse = generate_pulse(wf)

        tgt = TargetState(range_m=5200.0, vr_mps=45.0, az_rad=math.radians(0.8), el_rad=math.radians(-0.4), snr_elem_sample_db=-18.0)
        scen = JammerScenario(
            sidelobe=(SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=20.0),),
            isrj=(ISRJConfig(jsr_db=18.0, slice_width_s=1.0e-6, n_repeats=1),),
        )
        cpi = synthesize_ea_cpi(radar, [tgt], T, pulse, scenario=scen, rng=rng)

        d_full, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=EPConfig(rmb_max_snapshots=None), enable_ep=True)
        d_rmb, _ = extract_detections(radar, T, cpi, pulse, ep_cfg=EPConfig(rmb_max_snapshots=512), enable_ep=True)
        self.assertGreaterEqual(len(d_full), 1)
        self.assertGreaterEqual(len(d_rmb), 1)
        az_f, el_f = uv_to_azel(d_full[0].u, d_full[0].v)
        az_r, el_r = uv_to_azel(d_rmb[0].u, d_rmb[0].v)
        self.assertLess(math.degrees(math.hypot(float(az_f) - tgt.az_rad, float(el_f) - tgt.el_rad)), 0.15)
        self.assertLess(math.degrees(math.hypot(float(az_r) - tgt.az_rad, float(el_r) - tgt.el_rad)), 0.15)

        cov_r = estimate_interference_covariance(cpi, censor_top_frac=0.15, max_snapshots=512)
        sp_r = lcmv_monopulse_weights(arr, T, 0.0, 0.0, cov_r)
        self.assertTrue(sp_r.jammer_present)

    def test_unfold_velocity_multiprf_high_speed_and_ghost_rejection(self) -> None:
        lam = 299_792_458.0 / 10.0e9
        prfs = (10_000.0, 20.0e6 / 1800.0, 12_500.0)
        periods = [0.5 * lam * f for f in prfs]

        def _wrap(vr: float, period: float) -> float:
            return ((vr + 0.5 * period) % period) - 0.5 * period

        for vr_true in (-380.0, -190.0, 95.0, 260.0, 420.0):
            meas = [_wrap(vr_true, p) + off for p, off in zip(periods, (0.2, -0.3, 0.1))]
            res = unfold_velocity_multiprf(meas, prfs, lam, v_max_mps=600.0)
            self.assertTrue(res.consistent)
            self.assertLess(abs(res.vr_unfolded_mps - vr_true), 0.5)

        # Inconsistent velocities should trigger consistency gate False
        bad = unfold_velocity_multiprf([10.0, -40.0, 55.0], prfs, lam, v_max_mps=600.0, consistency_thresh_mps=6.0)
        self.assertFalse(bad.consistent)

    def test_run_staggered_prf_dwell_under_sidelobe_and_isrj(self) -> None:
        rng = np.random.default_rng(77)
        arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
        wf = WaveformConfig()
        T = build_subarray_matrix(arr, 0.0, 0.0)
        tgt = TargetState(range_m=6500.0, vr_mps=260.0, az_rad=math.radians(0.8), el_rad=math.radians(-0.5), snr_elem_sample_db=-18.0)
        scen = JammerScenario(
            sidelobe=(SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0),),
            isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),),
        )
        res = run_staggered_prf_dwell(
            arr, wf, [tgt], T, prf_cfg=StaggeredPRFConfig(), scenario=scen, ep_cfg=EPConfig(rmb_max_snapshots=512), rng=rng
        )
        self.assertTrue(res["detected"])
        unf = res["unfold"]
        self.assertIsNotNone(unf)
        self.assertTrue(unf.consistent)
        self.assertLess(abs(unf.vr_unfolded_mps - 260.0), 2.0)


if __name__ == "__main__":
    unittest.main()
