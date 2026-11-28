"""Verification & validation tests for Phase 6 airborne clutter and sub-array STAP."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.ndimage import maximum_filter

from aesa_ep.array import build_subarray_matrix, monopulse_weights
from aesa_ep.clutter import (
    ClutterConfig,
    analytical_clutter_covariance,
    clutter_depression_sin_cos,
    synthesize_clutter_cpi,
)
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.constants import C_LIGHT
from aesa_ep.ea import JammerScenario, SidelobeJammerConfig, synthesize_ea_cpi
from aesa_ep.geometry import azel_to_uv
from aesa_ep.processing import (
    ca_cfar_2d,
    doppler_axis_hz,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from aesa_ep.stap import (
    STAPConfig,
    brennan_clutter_rank,
    jdl_stap_rd_map,
    optimal_stap_sinr_loss,
)
from aesa_ep.waveform import generate_pulse


class TestSTAPVV(unittest.TestCase):
    def test_brennan_rule_clutter_subspace_rank(self) -> None:
        arr = ArrayConfig(
            nx=8, ny=1, sub_nx=8, sub_ny=1, spacing_lambda=0.5, phase_bits=None
        )
        wf = WaveformConfig(n_pulses=8, pri_s=100.0e-6)
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        clutter = ClutterConfig(
            platform_speed_mps=75.0, platform_alt_m=0.0, cnr_elem_db=25.0, n_patches=181
        )
        r_cl = analytical_clutter_covariance(
            radar, clutter, T, n_pulses_st=8, include_noise=False
        )
        eigs = np.linalg.eigvalsh(r_cl)
        rank_meas = int(np.sum(eigs > 1e-3 * float(np.max(eigs))))

        beta = 2.0 * clutter.platform_speed_mps * wf.pri_s / arr.dx_m
        rank_theory = brennan_clutter_rank(arr.n_sub, wf.n_pulses, beta)
        self.assertLessEqual(abs(rank_meas - rank_theory), 2)

    def test_optimal_stap_sinr_loss_notch_and_clear_region(self) -> None:
        arr = ArrayConfig(phase_bits=6)
        wf = WaveformConfig(n_pulses=8)
        clutter = ClutterConfig(
            platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=28.0, ref_range_m=7500.0
        )
        sin_el, _ = clutter_depression_sin_cos(clutter)
        el0 = math.asin(sin_el)
        radar = RadarConfig(array=arr, waveform=wf, steer_el_rad=el0)
        T = build_subarray_matrix(arr, 0.0, sin_el)
        sl = (
            SidelobeJammerConfig(
                az_rad=math.radians(18.2), el_rad=el0, jnr_elem_db=18.0
            ),
        )
        r_ex = analytical_clutter_covariance(
            radar, clutter, T, n_pulses_st=8, sidelobe_jammers=sl, include_noise=True
        )
        loss_db = optimal_stap_sinr_loss(
            radar, T, r_ex, 0.0, sin_el, np.array([0.0, 2500.0]), n_pulses_st=8
        )
        self.assertLess(float(loss_db[0]), -25.0)
        self.assertGreater(float(loss_db[1]), -3.5)

    def test_clutter_ridge_doppler_tracks_steer_angle(self) -> None:
        arr = ArrayConfig(phase_bits=6)
        wf = WaveformConfig()
        clutter = ClutterConfig(
            platform_speed_mps=150.0, platform_alt_m=3000.0, cnr_elem_db=25.0
        )
        pulse = generate_pulse(wf)
        w_sum, _, _ = monopulse_weights(arr)
        f_ax = doppler_axis_hz(wf)
        df = wf.prf_hz / wf.n_pulses
        _, cos_el = clutter_depression_sin_cos(clutter)
        rng = np.random.default_rng(17)

        for az_deg in (0.0, 14.5):
            az_rad = math.radians(az_deg)
            radar = RadarConfig(array=arr, waveform=wf, steer_az_rad=az_rad, steer_el_rad=0.0)
            u0, v0 = azel_to_uv(az_rad, 0.0)
            T = build_subarray_matrix(arr, float(u0), float(v0))
            cpi_cl = synthesize_clutter_cpi(radar, clutter, T, pulse, rng=rng)
            sc, _, _ = form_monopulse_cubes(cpi_cl, w_sum, w_sum, w_sum)
            rd = range_doppler_map(sc, pulse, doppler_window="hann", range_window="taylor")
            mean_dopp_pow = np.mean(np.abs(rd[:, : wf.n_fast - wf.n_pulse_samples + 1]) ** 2, axis=1)
            fd_meas = float(f_ax[int(np.argmax(mean_dopp_pow))])
            fd_theo = 2.0 * clutter.platform_speed_mps * cos_el * float(u0) / arr.wavelength_m
            self.assertLess(abs(fd_meas - fd_theo), 2.0 * df)

    def _run_slow_target_stap_check(
        self, icm_vel_std_mps: float, seed: int
    ) -> tuple[float, float, int, float, float]:
        arr = ArrayConfig(phase_bits=6)
        wf = WaveformConfig()
        clutter = ClutterConfig(
            platform_speed_mps=150.0,
            platform_alt_m=1500.0,
            cnr_elem_db=30.0,
            icm_vel_std_mps=icm_vel_std_mps,
            ref_range_m=7500.0,
        )
        sin_el, _ = clutter_depression_sin_cos(clutter)
        el0 = math.asin(sin_el)
        radar = RadarConfig(array=arr, waveform=wf, steer_el_rad=el0)
        T = build_subarray_matrix(arr, 0.0, sin_el)
        w_sum, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)

        sl = SidelobeJammerConfig(
            az_rad=math.radians(18.2), el_rad=el0, jnr_elem_db=18.0
        )
        tgt = TargetState(
            range_m=7500.0, vr_mps=22.0, az_rad=0.0, el_rad=el0, snr_elem_sample_db=-18.0
        )

        rng = np.random.default_rng(seed)
        cpi = synthesize_ea_cpi(
            radar, [tgt], T, pulse, scenario=JammerScenario(sidelobe=(sl,)), rng=rng
        )
        cpi += synthesize_clutter_cpi(radar, clutter, T, pulse, rng=rng)

        sc, _, _ = form_monopulse_cubes(cpi, w_sum, w_sum, w_sum)
        rd_conv = range_doppler_map(sc, pulse, doppler_window="hann", range_window="taylor")
        rd_stap, tel = jdl_stap_rd_map(
            radar, T, cpi, pulse, 0.0, sin_el, stap_cfg=STAPConfig()
        )

        n_valid = wf.n_fast - wf.n_pulse_samples + 1
        r_ax = range_axis_m(wf)
        v_ax = velocity_axis_mps(wf, arr.wavelength_m)
        kd_t = int(np.argmin(np.abs(v_ax - tgt.vr_mps)))
        kr_t = int(np.argmin(np.abs(r_ax - tgt.range_m)))

        def _sinr_db(rd_map: np.ndarray) -> float:
            pow_m = np.abs(rd_map[:, :n_valid]) ** 2
            bg = max(float(np.median(pow_m)) / math.log(2.0), 1e-15)
            pk = float(np.max(pow_m[max(0, kd_t - 2) : kd_t + 3, max(0, kr_t - 2) : kr_t + 3]))
            return 10.0 * math.log10(pk / bg)

        sinr_gain_db = _sinr_db(rd_stap) - _sinr_db(rd_conv)

        pow_stap = np.abs(rd_stap) ** 2
        bg_stap = max(float(np.median(pow_stap[:, :n_valid])) / math.log(2.0), 1e-15)
        cfar, _ = ca_cfar_2d(pow_stap, pfa=1e-6, guard=(2, 2), train=(4, 6))
        local_max = pow_stap == maximum_filter(pow_stap, size=(5, 5))
        snr_ok = (pow_stap / bg_stap) >= 10.0 ** (12.0 / 10.0)
        peaks = np.argwhere(cfar & local_max & snr_ok & (np.arange(wf.n_fast)[None, :] < n_valid))

        self.assertGreaterEqual(len(peaks), 1)
        kd_p, kr_p = int(peaks[0, 0]), int(peaks[0, 1])
        r_err = abs(float(r_ax[kr_p]) - tgt.range_m)
        v_err = abs(float(v_ax[kd_p]) - tgt.vr_mps)
        return sinr_gain_db, float(tel["clutter_suppression_db"]), len(peaks), r_err, v_err

    def test_jdl_stap_extracts_slow_target_from_clutter_and_jammer(self) -> None:
        sinr_gain_db, sup_db, n_peaks, r_err, v_err = self._run_slow_target_stap_check(0.0, seed=601)
        self.assertGreater(sinr_gain_db, 14.0)
        self.assertGreater(sup_db, 30.0)
        self.assertEqual(n_peaks, 1)
        self.assertLess(r_err, 10.0)
        self.assertLess(v_err, 3.0)

    def test_jdl_stap_handles_icm_broadened_clutter(self) -> None:
        sinr_gain_db, sup_db, n_peaks, r_err, v_err = self._run_slow_target_stap_check(0.5, seed=602)
        self.assertGreater(sinr_gain_db, 12.0)
        self.assertGreater(sup_db, 30.0)
        self.assertEqual(n_peaks, 1)
        self.assertLess(r_err, 10.0)
        self.assertLess(v_err, 3.0)


if __name__ == "__main__":
    unittest.main()
