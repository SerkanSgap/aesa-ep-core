"""Verification tests for v3 optimizations (integral CFAR, RMB SCM, lazy monopulse) and multi-PRF unfolding."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.signal import convolve2d

from aesa_ep.array import build_subarray_matrix, monopulse_weights
from aesa_ep.channel import synthesize_cpi
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.ea import CrossEyeConfig, ISRJConfig, JammerScenario, SidelobeJammerConfig, synthesize_ea_cpi
from aesa_ep.ep import EPConfig, estimate_interference_covariance, lcmv_monopulse_weights
from aesa_ep.geometry import azel_to_uv, uv_to_azel
from aesa_ep.multiprf import (
    StaggeredPRFConfig,
    keystone_compensate,
    run_staggered_prf_dwell,
    unfold_velocity_multiprf,
)
from aesa_ep.processing import ca_cfar_2d, range_doppler_map
from aesa_ep.tracker import KinematicEPTracker, extract_detections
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

    def test_circular_log_parabolic_doppler_resolves_420mps_tightly(self) -> None:
        rng = np.random.default_rng(101)
        arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
        wf = WaveformConfig()
        T = build_subarray_matrix(arr, 0.0, 0.0)
        tgt = TargetState(range_m=6500.0, vr_mps=420.0, az_rad=math.radians(0.8), el_rad=math.radians(-0.5), snr_elem_sample_db=-18.0)
        scen = JammerScenario(
            sidelobe=(SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0),),
            isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),),
        )
        res = run_staggered_prf_dwell(
            arr, wf, [tgt], T, prf_cfg=StaggeredPRFConfig(), scenario=scen, ep_cfg=EPConfig(rmb_max_snapshots=512), rng=rng
        )
        self.assertTrue(res["detected"])
        self.assertLess(abs(res["unfold"].vr_unfolded_mps - 420.0), 0.75)

    def test_keystone_compensate_identity_and_supersonic_rcm_gain(self) -> None:
        rng = np.random.default_rng(303)
        x = (rng.standard_normal((16, 400)) + 1j * rng.standard_normal((16, 400))) * 0.5
        # In the narrowband limit (f_bb / f0 -> 0, alpha -> 1), Keystone reduces to exact identity.
        np.testing.assert_allclose(keystone_compensate(x, 1.0e18, 20.0e6, fold_k=0), x, atol=1e-11)

        arr = ArrayConfig(f0_hz=10.0e9, phase_bits=None, taper="uniform")
        wf = WaveformConfig(bandwidth_hz=80.0e6, pulse_width_s=4.0e-6, fs_hz=100.0e6, pri_s=80.0e-6, n_pulses=256)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)
        tgt = TargetState(range_m=2000.0, vr_mps=600.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-24.0)
        cpi = synthesize_cpi(RadarConfig(arr, wf), [tgt], T, pulse, rng=rng)
        sc = np.tensordot(w_sum.conj(), cpi, axes=(0, 0))
        fold_k = int(round(600.0 / (0.5 * arr.wavelength_m * wf.prf_hz)))
        sk = keystone_compensate(sc, arr.f0_hz, wf.fs_hz, fold_k=fold_k)

        n_v = wf.n_fast - wf.n_pulse_samples + 1
        ru = np.abs(range_doppler_map(sc, pulse, "hann", "taylor")[:, :n_v]) ** 2
        rk = np.abs(range_doppler_map(sk, pulse, "hann", "taylor")[:, :n_v]) ** 2
        snr_u = 10.0 * math.log10(float(np.max(ru)) / max(float(np.median(ru)) / math.log(2.0), 1e-15))
        snr_k = 10.0 * math.log10(float(np.max(rk)) / max(float(np.median(rk)) / math.log(2.0), 1e-15))
        self.assertGreater(snr_k - snr_u, 3.0)

    def test_sixstate_tracker_cuts_zero_dispersion_crosseye_lag(self) -> None:
        rng = np.random.default_rng(404)
        arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
        wf = WaveformConfig()
        T = build_subarray_matrix(arr, 0.0, 0.0)
        pulse = generate_pulse(wf)
        ep_cfg = EPConfig(rmb_max_snapshots=512)
        az_rate = math.radians(1.5)
        dt = 0.1
        scen_0ns = JammerScenario(
            crosseye=(
                CrossEyeConfig(
                    baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0),
                    jsr_db=32.0, f_cal_hz=10.0e9, path_delay_mismatch_s=0.0,
                ),
            )
        )
        u_i, v_i = azel_to_uv(-2.0 * dt * az_rate, 0.0)
        t4 = KinematicEPTracker(5010.0, 50.0, float(u_i), float(v_i), arr.f0_hz, track_ang_rate=False)
        t6 = KinematicEPTracker(5010.0, 50.0, float(u_i), float(v_i), arr.f0_hz, track_ang_rate=True)
        err4, err6 = 0.0, 0.0
        for k in (-1, 0, 1, 2, 3, 4, 5):
            az_t = k * dt * az_rate
            tgt = TargetState(5000.0 - 50.0 * k * dt, 50.0, az_t, 0.0, -18.0, az_rate_radps=az_rate)
            cpi = synthesize_ea_cpi(RadarConfig(arr, wf), [tgt], T, pulse, None if k <= 0 else scen_0ns, max(0.0, k * dt), rng)
            dets, _ = extract_detections(RadarConfig(arr, wf), T, cpi, pulse, ep_cfg=ep_cfg, enable_ep=True)
            s4 = t4.step(dets, dt, ep_cfg)
            s6 = t6.step(dets, dt, ep_cfg)
            if k == 5:
                err4 = math.degrees(abs(float(uv_to_azel(float(s4.x[2]), float(s4.x[3]))[0]) - az_t))
                err6 = math.degrees(abs(float(uv_to_azel(float(s6.x[2]), float(s6.x[3]))[0]) - az_t))
        self.assertGreater(err4, 0.65)
        self.assertLess(err6, 0.30)


if __name__ == "__main__":
    unittest.main()
