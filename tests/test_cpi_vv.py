"""Baseband I/Q CPI processing, SNR budget, CFAR, and monopulse V&V tests."""

from __future__ import annotations

import math
import unittest

import numpy as np

from aesa_ep.array import (
    build_subarray_matrix,
    calibrate_monopulse_slope,
    monopulse_weights,
)
from aesa_ep.channel import synthesize_cpi
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.constants import C_LIGHT
from aesa_ep.geometry import azel_to_uv, uv_to_azel
from aesa_ep.processing import (
    ca_cfar_2d,
    doppler_axis_hz,
    estimate_target_uv,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from aesa_ep.waveform import generate_pulse, pulse_compress


class TestCPIVV(unittest.TestCase):
    def test_pulse_compression_processing_gain(self) -> None:
        for fs_hz, expected_db in ((10.0e6, 20.0), (20.0e6, 23.0103)):
            wf = WaveformConfig(bandwidth_hz=10.0e6, pulse_width_s=10.0e-6, fs_hz=fs_hz)
            pulse = generate_pulse(wf)
            n_fast = wf.n_fast
            rx = np.zeros(n_fast, dtype=np.complex128)
            delay_bin = 200
            rx[delay_bin : delay_bin + len(pulse)] = pulse

            pc = pulse_compress(rx, pulse)
            peak_idx = int(np.argmax(np.abs(pc)))
            self.assertEqual(peak_idx, delay_bin)

            peak_pow = float(np.abs(pc[peak_idx]) ** 2)
            in_sample_pow = float(np.mean(np.abs(pulse) ** 2))
            gain_db = 10.0 * math.log10(peak_pow / in_sample_pow)
            self.assertAlmostEqual(gain_db, expected_db, delta=0.05)

    def test_fractional_delay_parabolic_range_recovery(self) -> None:
        arr = ArrayConfig(phase_bits=None)
        wf = WaveformConfig(bandwidth_hz=10.0e6, pulse_width_s=10.0e-6, fs_hz=20.0e6, n_pulses=16)
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)

        r_true = 6512.3
        tgt = TargetState(range_m=r_true, vr_mps=0.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=0.0)
        cpi = synthesize_cpi(radar, [tgt], T, pulse, include_noise=False)
        sum_cube, _, _ = form_monopulse_cubes(cpi, w_sum, w_sum, w_sum)
        pc = np.abs(pulse_compress(sum_cube[0], pulse))

        k = int(np.argmax(pc))
        y_m1, y_0, y_p1 = pc[k - 1], pc[k], pc[k + 1]
        delta_k = 0.5 * (y_m1 - y_p1) / (y_m1 - 2.0 * y_0 + y_p1)
        dr = C_LIGHT / (2.0 * wf.fs_hz)
        r_est = (k + delta_k) * dr
        self.assertLess(abs(r_est - r_true), 0.5)

    def test_doppler_sign_and_velocity_recovery(self) -> None:
        arr = ArrayConfig(phase_bits=None)
        wf = WaveformConfig()
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)

        f_axis = doppler_axis_hz(wf)
        v_axis = velocity_axis_mps(wf, arr.wavelength_m)
        df = wf.prf_hz / wf.n_pulses

        for vr in (55.0, -42.0):
            tgt = TargetState(range_m=7500.0, vr_mps=vr, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=0.0)
            cpi = synthesize_cpi(radar, [tgt], T, pulse, include_noise=False)
            sum_cube, _, _ = form_monopulse_cubes(cpi, w_sum, w_sum, w_sum)
            rd = range_doppler_map(sum_cube, pulse, doppler_window="hann")
            idx_d, _ = np.unravel_index(int(np.argmax(np.abs(rd))), rd.shape)

            expected_fd = 2.0 * vr / arr.wavelength_m
            self.assertLess(abs(f_axis[idx_d] - expected_fd), 0.6 * df)
            self.assertGreater(v_axis[idx_d] * vr, 0.0)

    def test_coherent_snr_budget_exactness(self) -> None:
        arr = ArrayConfig(phase_bits=None, taper="uniform")
        wf = WaveformConfig(bandwidth_hz=10.0e6, pulse_width_s=10.0e-6, fs_hz=20.0e6, n_pulses=64)
        radar = RadarConfig(array=arr, waveform=wf, rx_noise_power_w=1.5)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)

        # Choose exact integer range bin and integer Doppler bin to isolate processing gains
        dr = C_LIGHT / (2.0 * wf.fs_hz)
        r_bin = 800
        r0 = r_bin * dr
        fd_bin = 12.0 * wf.prf_hz / wf.n_pulses
        vr = 0.5 * fd_bin * arr.wavelength_m

        snr_in_db = -15.0
        tgt = TargetState(range_m=r0, vr_mps=vr, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=snr_in_db)

        cpi_sig = synthesize_cpi(radar, [tgt], T, pulse, include_noise=False)
        sum_sig, _, _ = form_monopulse_cubes(cpi_sig, w_sum, w_sum, w_sum)
        rd_sig = range_doppler_map(sum_sig, pulse, doppler_window=None, range_window=None)
        peak_sig_pow = float(np.max(np.abs(rd_sig) ** 2))

        rng = np.random.default_rng(123)
        cpi_noise = synthesize_cpi(radar, [], T, pulse, rng=rng, include_noise=True)
        sum_noise, _, _ = form_monopulse_cubes(cpi_noise, w_sum, w_sum, w_sum)
        rd_noise = range_doppler_map(sum_noise, pulse, doppler_window=None, range_window=None)
        n_valid_range = wf.n_fast - wf.n_pulse_samples + 1
        emp_noise_pow = float(np.mean(np.abs(rd_noise[:, :n_valid_range]) ** 2))

        measured_snr_db = 10.0 * math.log10(peak_sig_pow / emp_noise_pow)
        theory_snr_db = (
            snr_in_db
            + 10.0 * math.log10(wf.n_pulse_samples)
            + 10.0 * math.log10(wf.n_pulses)
            + 10.0 * math.log10(arr.n_elem)
        )
        self.assertAlmostEqual(measured_snr_db, theory_snr_db, delta=0.2)

    def test_ca_cfar_pfa_calibration_on_noise(self) -> None:
        arr = ArrayConfig(phase_bits=None)
        wf = WaveformConfig(n_pulses=32, pri_s=50.0e-6, fs_hz=20.0e6)
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)

        rng = np.random.default_rng(99)
        pfa_target = 1.0e-3
        total_cells = 0
        total_fa = 0
        for _ in range(12):
            cpi_n = synthesize_cpi(radar, [], T, pulse, rng=rng, include_noise=True)
            sum_n, _, _ = form_monopulse_cubes(cpi_n, w_sum, w_sum, w_sum)
            rd_n = range_doppler_map(sum_n, pulse, doppler_window=None)
            det, _ = ca_cfar_2d(np.abs(rd_n) ** 2, pfa=pfa_target, guard=(2, 2), train=(4, 6))
            total_cells += det.size
            total_fa += int(np.sum(det))

        empirical_pfa = total_fa / total_cells
        self.assertGreater(empirical_pfa, 0.6e-3)
        self.assertLess(empirical_pfa, 1.4e-3)

    def test_end_to_end_noisy_cpi_monopulse_localization(self) -> None:
        arr = ArrayConfig(phase_bits=6, taper="uniform")
        wf = WaveformConfig()
        steer_az = math.radians(10.0)
        steer_el = math.radians(-3.0)
        radar = RadarConfig(array=arr, waveform=wf, steer_az_rad=steer_az, steer_el_rad=steer_el)

        u0, v0 = azel_to_uv(steer_az, steer_el)
        T = build_subarray_matrix(arr, float(u0), float(v0))
        w_sum, w_daz, w_del = monopulse_weights(arr)
        k_u, k_v = calibrate_monopulse_slope(arr, T, w_sum, w_daz, w_del, float(u0), float(v0))
        pulse = generate_pulse(wf)

        tgt_az = steer_az + math.radians(1.2)
        tgt_el = steer_el - math.radians(0.8)
        tgt = TargetState(
            range_m=9450.0,
            vr_mps=65.0,
            az_rad=tgt_az,
            el_rad=tgt_el,
            snr_elem_sample_db=-18.0,
        )

        rng = np.random.default_rng(42)
        cpi = synthesize_cpi(radar, [tgt], T, pulse, rng=rng, include_noise=True)
        sum_c, daz_c, del_c = form_monopulse_cubes(cpi, w_sum, w_daz, w_del)

        rd_sum = range_doppler_map(sum_c, pulse, doppler_window="hann")
        rd_daz = range_doppler_map(daz_c, pulse, doppler_window="hann")
        rd_del = range_doppler_map(del_c, pulse, doppler_window="hann")

        det, _ = ca_cfar_2d(np.abs(rd_sum) ** 2, pfa=1e-5, guard=(2, 2), train=(4, 6))
        self.assertTrue(np.any(det))

        # Peak among detected cells
        pow_masked = np.where(det, np.abs(rd_sum) ** 2, -1.0)
        kd, kr = np.unravel_index(int(np.argmax(pow_masked)), rd_sum.shape)

        r_est = range_axis_m(wf)[kr]
        v_est = velocity_axis_mps(wf, arr.wavelength_m)[kd]
        u_est, v_est_cos, im_az, im_el = estimate_target_uv(
            rd_daz[kd, kr],
            rd_del[kd, kr],
            rd_sum[kd, kr],
            float(u0),
            float(v0),
            k_u,
            k_v,
        )
        az_est, el_est = uv_to_azel(u_est, v_est_cos)

        self.assertLess(abs(r_est - tgt.range_m), 10.0)
        self.assertLess(abs(v_est - tgt.vr_mps), 3.0)
        self.assertLess(math.degrees(abs(float(az_est) - tgt_az)), 0.15)
        self.assertLess(math.degrees(abs(float(el_est) - tgt_el)), 0.15)
        self.assertLess(abs(im_az), 0.05)
        self.assertLess(abs(im_el), 0.05)


if __name__ == "__main__":
    unittest.main()
