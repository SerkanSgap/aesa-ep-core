"""Analytical verification & validation tests for Phase 2 Electronic Attack models."""

from __future__ import annotations

import math
import unittest

import numpy as np

from aesa_ep.array import (
    build_subarray_matrix,
    calibrate_monopulse_slope,
    monopulse_weights,
    subarray_steering_vector,
)
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.ea import (
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    RVGPOConfig,
    SidelobeJammerConfig,
    crosseye_theoretical_gain,
    generate_isrj_waveform,
    rvgpo_kinematics,
    synthesize_crosseye,
    synthesize_ea_cpi,
)
from aesa_ep.geometry import azel_to_uv, uv_to_azel
from aesa_ep.processing import (
    ca_cfar_2d,
    complex_monopulse_ratio,
    estimate_target_uv,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from aesa_ep.waveform import generate_pulse, pulse_compress


class TestEAVV(unittest.TestCase):
    def test_sidelobe_jammer_noise_floor_and_rank1_covariance(self) -> None:
        arr = ArrayConfig(phase_bits=6, taper="uniform")
        wf = WaveformConfig()
        radar = RadarConfig(array=arr, waveform=wf, rx_noise_power_w=1.0)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)

        # Place jammer on 2nd uniform sidelobe (u ~ 2.5/8 = 0.3125 -> ~18.2 deg)
        sl_cfg = SidelobeJammerConfig(
            az_rad=math.radians(18.2),
            el_rad=math.radians(-4.0),
            jnr_elem_db=15.0,
        )
        scenario = JammerScenario(sidelobe=(sl_cfg,))
        rng = np.random.default_rng(7)
        cpi = synthesize_ea_cpi(radar, [], T, pulse, scenario=scenario, rng=rng, include_noise=True)

        sum_c, _, _ = form_monopulse_cubes(cpi, w_sum, w_sum, w_sum)
        rd = range_doppler_map(sum_c, pulse, doppler_window=None)
        n_valid = wf.n_fast - wf.n_pulse_samples + 1
        emp_floor_db = 10.0 * math.log10(float(np.mean(np.abs(rd[:, :n_valid]) ** 2)))

        u_j, v_j = azel_to_uv(sl_cfg.az_rad, sl_cfg.el_rad)
        a_j = subarray_steering_vector(arr, T, float(u_j), float(v_j))
        p_j = radar.rx_noise_power_w * (10.0 ** (sl_cfg.jnr_elem_db / 10.0))
        diag_tt = np.real(np.sum(T.conj() * T, axis=0))
        sum_noise_var = radar.rx_noise_power_w * float(np.sum((np.abs(w_sum) ** 2) * diag_tt))
        jam_sum_pow = p_j * (abs(w_sum.conj() @ a_j) ** 2)
        theo_floor_db = 10.0 * math.log10(sum_noise_var + jam_sum_pow)

        self.assertAlmostEqual(emp_floor_db, theo_floor_db, delta=0.35)

        # Rank-1 spatial covariance check in subarray space
        x_flat = cpi.reshape(arr.n_sub, -1)
        cov = (x_flat @ x_flat.conj().T) / x_flat.shape[1]
        eigvals = np.linalg.eigvalsh(cov)[::-1]
        ratio_db = 10.0 * math.log10(float(eigvals[0] / eigvals[1]))
        self.assertGreater(ratio_db, 20.0)

    def test_isrj_comb_spacing_amplitude_ratio_and_listen_slots(self) -> None:
        wf = WaveformConfig(bandwidth_hz=10.0e6, pulse_width_s=10.0e-6, fs_hz=20.0e6)
        pulse = generate_pulse(wf)
        isrj_cfg = ISRJConfig(slice_width_s=1.0e-6, n_repeats=1, jsr_db=15.0)
        j_wave, listen_mask = generate_isrj_waveform(pulse, wf, isrj_cfg)

        # Zero leakage during receive/listen intervals
        self.assertEqual(float(np.max(np.abs(j_wave[: len(pulse)][listen_mask]))), 0.0)

        # Analytical comb positions for T_slice=1us (20 samp), duty=0.5, f_J=500kHz, mu=1e12 Hz/s:
        # delta_k = 0.5 * n * 1e-6 * 20e6 = 10 * n samples around n=0 peak at +20 samples.
        delay_bin = 400
        rx = np.zeros(wf.n_fast, dtype=np.complex128)
        rx[delay_bin : delay_bin + len(j_wave)] = j_wave
        pc = np.abs(pulse_compress(rx, pulse))

        idx_n0 = delay_bin + 20
        idx_nm1 = delay_bin + 10
        idx_np1 = delay_bin + 30
        idx_nm3 = delay_bin - 10  # precedes true target bin 400

        for idx in (idx_n0, idx_nm1, idx_np1, idx_nm3):
            local_peak = idx - 2 + int(np.argmax(pc[idx - 2 : idx + 3]))
            self.assertLessEqual(abs(local_peak - idx), 1)

        ratio_db = 20.0 * math.log10(float(pc[idx_nm1] / pc[idx_n0]))
        theo_ratio_db = 20.0 * math.log10(2.0 / math.pi)  # sinc(0.5) = -3.922 dB
        self.assertAlmostEqual(ratio_db, theo_ratio_db, delta=0.8)

        # Verify multiple false CA-CFAR detections in full noisy CPI
        arr = ArrayConfig(phase_bits=6)
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)
        tgt = TargetState(
            range_m=7500.0, vr_mps=50.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0
        )
        cpi = synthesize_ea_cpi(
            radar,
            [tgt],
            T,
            pulse,
            scenario=JammerScenario(isrj=(isrj_cfg,)),
            rng=np.random.default_rng(11),
            include_noise=True,
        )
        sum_c, _, _ = form_monopulse_cubes(cpi, w_sum, w_sum, w_sum)
        rd = range_doppler_map(sum_c, pulse, doppler_window="hann")
        det, _ = ca_cfar_2d(np.abs(rd) ** 2, pfa=1e-5, guard=(2, 2), train=(4, 6))
        kd = int(np.argmax(np.max(np.abs(rd), axis=1)))
        # Count distinct detected range peaks near target Doppler bin
        det_line = np.any(det[max(0, kd - 1) : min(wf.n_pulses, kd + 2), :], axis=0)
        n_peaks = int(np.sum(det_line & ~np.r_[False, det_line[:-1]]))
        self.assertGreaterEqual(n_peaks, 3)

    def test_crosseye_du_plessis_gain_and_quadrature(self) -> None:
        arr = ArrayConfig(phase_bits=None, taper="uniform")
        wf = WaveformConfig(n_pulses=16)
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, w_daz, w_del = monopulse_weights(arr)
        k_u, _ = calibrate_monopulse_slope(arr, T, w_sum, w_daz, w_del, 0.0, 0.0)
        pulse = generate_pulse(wf)

        host = TargetState(
            range_m=5000.0, vr_mps=40.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-15.0
        )
        for phi_deg in (178.0, 180.0):
            ce_cfg = CrossEyeConfig(
                baseline_m=14.0,
                amp_ratio=0.92,
                phase_rad=math.radians(phi_deg),
                jsr_db=30.0,
            )
            theta_e = 0.5 * ce_cfg.baseline_m / host.range_m
            g_re_th, g_im_th = crosseye_theoretical_gain(ce_cfg.amp_ratio, ce_cfg.phase_rad)

            cpi_ce = synthesize_crosseye(radar, host, ce_cfg, T, pulse)
            sc, dac, _ = form_monopulse_cubes(cpi_ce, w_sum, w_daz, w_del)
            rds = range_doppler_map(sc, pulse, doppler_window=None)
            rdda = range_doppler_map(dac, pulse, doppler_window=None)
            kd, kr = np.unravel_index(int(np.argmax(np.abs(rds))), rds.shape)
            m_ce = complex_monopulse_ratio(rdda[kd, kr], rds[kd, kr])

            g_re_meas = float(np.real(m_ce)) / (k_u * theta_e)
            g_im_meas = float(np.imag(m_ce)) / (k_u * theta_e)

            self.assertLess(abs(g_re_meas - g_re_th) / abs(g_re_th), 0.03)
            if abs(g_im_th) > 1e-6:
                self.assertLess(abs(g_im_meas - g_im_th) / abs(g_im_th), 0.03)
            else:
                self.assertLess(abs(float(np.imag(m_ce))), 1e-10)

        # Noisy 6-bit CPI with host skin + Cross-Eye breaks monopulse lock
        arr_q = ArrayConfig(phase_bits=6, taper="uniform")
        radar_q = RadarConfig(array=arr_q, waveform=wf)
        T_q = build_subarray_matrix(arr_q, 0.0, 0.0)
        k_uq, k_vq = calibrate_monopulse_slope(arr_q, T_q, w_sum, w_daz, w_del, 0.0, 0.0)
        ce_attack = CrossEyeConfig(
            baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=32.0
        )
        host_q = TargetState(
            range_m=5000.0, vr_mps=40.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0
        )
        cpi = synthesize_ea_cpi(
            radar_q,
            [host_q],
            T_q,
            pulse,
            scenario=JammerScenario(crosseye=(ce_attack,)),
            rng=np.random.default_rng(19),
            include_noise=True,
        )
        sc, dac, dec = form_monopulse_cubes(cpi, w_sum, w_daz, w_del)
        rds = range_doppler_map(sc, pulse, doppler_window="hann")
        rdda = range_doppler_map(dac, pulse, doppler_window="hann")
        rdde = range_doppler_map(dec, pulse, doppler_window="hann")
        kd, kr = np.unravel_index(int(np.argmax(np.abs(rds))), rds.shape)
        u_est, v_est, im_az, _ = estimate_target_uv(
            rdda[kd, kr], rdde[kd, kr], rds[kd, kr], 0.0, 0.0, k_uq, k_vq
        )
        az_est, _ = uv_to_azel(u_est, v_est)
        self.assertGreater(math.degrees(abs(float(az_est))), 0.8)
        self.assertGreater(abs(im_az), 0.07)

    def test_rvgpo_synchronized_pulloff_and_drop(self) -> None:
        arr = ArrayConfig(phase_bits=6)
        wf = WaveformConfig()
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)

        host = TargetState(
            range_m=8000.0, vr_mps=50.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-15.0
        )
        rvgpo_sync = RVGPOConfig(
            jsr_db=14.0,
            dwell_s=0.2,
            pulloff_s=0.6,
            range_pull_rate_mps=40.0,
            range_pull_accel_mps2=20.0,
            synchronized=True,
        )
        r_ax = range_axis_m(wf)
        v_ax = velocity_axis_mps(wf, arr.wavelength_m)
        rng = np.random.default_rng(31)

        def peak_rv(cfg_r: RVGPOConfig, t_s: float) -> tuple[float, float]:
            cpi = synthesize_ea_cpi(
                radar,
                [host],
                T,
                pulse,
                scenario=JammerScenario(rvgpo=(cfg_r,)),
                t_cpi_start_s=t_s,
                rng=rng,
                include_noise=True,
            )
            sc, _, _ = form_monopulse_cubes(cpi, w_sum, w_sum, w_sum)
            rd = range_doppler_map(sc, pulse, doppler_window="hann")
            kd, kr = np.unravel_index(int(np.argmax(np.abs(rd))), rd.shape)
            return float(r_ax[kr]), float(v_ax[kd])

        # 1. Dwell phase (t=0.05 s): peak at true target
        r_dw, v_dw = peak_rv(rvgpo_sync, 0.05)
        self.assertLess(abs(r_dw - host.range_m), 10.0)
        self.assertLess(abs(v_dw - host.vr_mps), 3.0)

        # 2. Pull-off phase (t=0.50 s, dt=0.30 s -> +12.9 m, -46.0 m/s)
        _, dr_th, dvr_th = rvgpo_kinematics(rvgpo_sync, 0.50)
        self.assertAlmostEqual(dr_th, 12.9, delta=1e-9)
        self.assertAlmostEqual(dvr_th, -46.0, delta=1e-9)
        r_po, v_po = peak_rv(rvgpo_sync, 0.50)
        self.assertLess(abs(r_po - (host.range_m + dr_th)), 10.0)
        self.assertLess(abs(v_po - (host.vr_mps + dvr_th)), 3.0)

        # 3. Post-drop (t=0.90 s): jammer off, returns to true target
        r_drop, v_drop = peak_rv(rvgpo_sync, 0.90)
        self.assertLess(abs(r_drop - host.range_m), 10.0)
        self.assertLess(abs(v_drop - host.vr_mps), 3.0)

        # 4. Unsynchronized RGPO: range pulled by +12.9 m while Doppler stays at +50 m/s
        rgpo_unsync = RVGPOConfig(
            jsr_db=14.0,
            dwell_s=0.2,
            pulloff_s=0.6,
            range_pull_rate_mps=40.0,
            range_pull_accel_mps2=20.0,
            synchronized=False,
            unsync_doppler_offset_hz=0.0,
        )
        r_un, v_un = peak_rv(rgpo_unsync, 0.50)
        self.assertLess(abs(r_un - (host.range_m + dr_th)), 10.0)
        self.assertLess(abs(v_un - host.vr_mps), 3.0)

    def test_combined_ea_breaks_unadapted_radar(self) -> None:
        arr = ArrayConfig(phase_bits=6)
        wf = WaveformConfig()
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, w_daz, w_del = monopulse_weights(arr)
        k_u, k_v = calibrate_monopulse_slope(arr, T, w_sum, w_daz, w_del, 0.0, 0.0)
        pulse = generate_pulse(wf)

        host = TargetState(
            range_m=7500.0, vr_mps=60.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0
        )
        scenario = JammerScenario(
            sidelobe=(SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=0.0, jnr_elem_db=16.0),),
            isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),),
            crosseye=(CrossEyeConfig(baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=32.0),),
        )
        cpi = synthesize_ea_cpi(
            radar, [host], T, pulse, scenario=scenario, rng=np.random.default_rng(5), include_noise=True
        )
        sc, dac, dec = form_monopulse_cubes(cpi, w_sum, w_daz, w_del)
        rds = range_doppler_map(sc, pulse, doppler_window="hann")
        rdda = range_doppler_map(dac, pulse, doppler_window="hann")
        rdde = range_doppler_map(dec, pulse, doppler_window="hann")

        n_valid = wf.n_fast - wf.n_pulse_samples + 1
        noise_med = float(np.median(np.abs(rds[:, :n_valid]) ** 2))
        self.assertGreater(10.0 * math.log10(noise_med), 15.0)

        kd, kr = np.unravel_index(int(np.argmax(np.abs(rds))), rds.shape)
        u_est, v_est, im_az, _ = estimate_target_uv(
            rdda[kd, kr], rdde[kd, kr], rds[kd, kr], 0.0, 0.0, k_u, k_v
        )
        az_est, _ = uv_to_azel(u_est, v_est)
        self.assertTrue(math.degrees(abs(float(az_est))) > 0.5 or abs(im_az) > 0.15)


if __name__ == "__main__":
    unittest.main()
