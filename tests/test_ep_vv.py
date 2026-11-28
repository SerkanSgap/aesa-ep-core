"""End-to-end verification & validation tests for Phase 3 EP and closed-loop tracker."""

from __future__ import annotations

import math
import unittest

import numpy as np

from aesa_ep.array import (
    array_pattern_uv,
    build_subarray_matrix,
    monopulse_weights,
)
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.ea import (
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    RVGPOConfig,
    SidelobeJammerConfig,
    synthesize_ea_cpi,
)
from aesa_ep.ep import EPConfig, design_mismatched_filter
from aesa_ep.geometry import azel_to_uv, uv_to_azel
from aesa_ep.tracker import KinematicEPTracker, extract_detections
from aesa_ep.waveform import generate_pulse, pulse_compress


class TestEPVV(unittest.TestCase):
    def test_lcmv_nulls_sidelobe_jammer_and_preserves_monopulse(self) -> None:
        arr = ArrayConfig(phase_bits=6, taper="uniform")
        wf = WaveformConfig()
        radar = RadarConfig(array=arr, waveform=wf, rx_noise_power_w=1.0)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum_nom, _, _ = monopulse_weights(arr)
        pulse = generate_pulse(wf)

        tgt_az = math.radians(1.0)
        tgt_el = math.radians(-0.6)
        tgt = TargetState(
            range_m=7500.0, vr_mps=55.0, az_rad=tgt_az, el_rad=tgt_el, snr_elem_sample_db=-18.0
        )
        sl_cfg = SidelobeJammerConfig(
            az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0
        )
        cpi = synthesize_ea_cpi(
            radar,
            [tgt],
            T,
            pulse,
            scenario=JammerScenario(sidelobe=(sl_cfg,)),
            rng=np.random.default_rng(101),
            include_noise=True,
        )

        det_off, tel_off = extract_detections(radar, T, cpi, pulse, enable_ep=False)
        det_on, tel_on = extract_detections(radar, T, cpi, pulse, enable_ep=True)

        self.assertGreater(tel_off["noise_floor_db"], 18.0)
        self.assertLess(tel_on["noise_floor_db"], 1.5)
        self.assertTrue(tel_on["spatial_ep"].jammer_present)
        self.assertEqual(len(det_on), 1)

        u_j, v_j = azel_to_uv(sl_cfg.az_rad, sl_cfg.el_rad)
        g_nom = abs(
            array_pattern_uv(arr, T, w_sum_nom, np.array([float(u_j)]), np.array([float(v_j)]))[0]
        )
        g_ad = abs(
            array_pattern_uv(
                arr,
                T,
                tel_on["spatial_ep"].w_sum,
                np.array([float(u_j)]),
                np.array([float(v_j)]),
            )[0]
        )
        null_depth_db = 20.0 * math.log10(max(g_nom, 1e-12) / max(g_ad, 1e-12))
        self.assertGreater(null_depth_db, 25.0)

        az_est, el_est = uv_to_azel(det_on[0].u, det_on[0].v)
        self.assertLess(math.degrees(abs(float(az_est) - tgt_az)), 0.15)
        self.assertLess(math.degrees(abs(float(el_est) - tgt_el)), 0.15)
        self.assertFalse(det_on[0].crosseye_flag)

    def test_blind_isrj_ep_eliminates_false_comb_and_keeps_clean_targets(self) -> None:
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

        # Clean target must not falsely trigger ISRJ mitigation
        cpi_clean = synthesize_ea_cpi(
            radar, [tgt], T, pulse, scenario=None, rng=np.random.default_rng(202)
        )
        det_clean, tel_clean = extract_detections(radar, T, cpi_clean, pulse, enable_ep=True)
        self.assertFalse(tel_clean["isrj_detected"])
        self.assertEqual(len(det_clean), 1)
        self.assertLess(abs(det_clean[0].range_m - tgt.range_m), 5.0)

        # Attack with n_repeats=1 and n_repeats=2
        for n_rep, slice_us, jsr_db in ((1, 1.0, 15.0), (2, 0.8, 18.0)):
            isrj_cfg = ISRJConfig(slice_width_s=slice_us * 1e-6, n_repeats=n_rep, jsr_db=jsr_db)
            cpi_atk = synthesize_ea_cpi(
                radar,
                [tgt],
                T,
                pulse,
                scenario=JammerScenario(isrj=(isrj_cfg,)),
                rng=np.random.default_rng(203 + n_rep),
            )
            det_off, _ = extract_detections(radar, T, cpi_atk, pulse, enable_ep=False)
            det_on, tel_on = extract_detections(radar, T, cpi_atk, pulse, enable_ep=True)

            self.assertGreaterEqual(len(det_off), 3)
            self.assertTrue(tel_on["isrj_detected"])
            self.assertEqual(len(det_on), 1)
            self.assertLess(abs(det_on[0].range_m - tgt.range_m), 6.0)
            self.assertLess(abs(det_on[0].vr_mps - tgt.vr_mps), 2.5)
            az_est, el_est = uv_to_azel(det_on[0].u, det_on[0].v)
            self.assertLess(math.degrees(abs(float(az_est) - tgt.az_rad)), 0.15)
            self.assertLess(math.degrees(abs(float(el_est) - tgt.el_rad)), 0.15)

    def test_subpulse_phase_code_suppresses_isrj_coherently(self) -> None:
        ep_cfg = EPConfig()
        wf_lfm = WaveformConfig(code_type="lfm")
        wf_coded = WaveformConfig(
            code_type="subpulse_phase", subpulse_phases_rad=ep_cfg.subpulse_phases_rad
        )
        p_lfm = generate_pulse(wf_lfm)
        p_coded = generate_pulse(wf_coded)

        # Stale/predicting DRFM replays previous-CPI LFM waveform against hopped subpulse code
        rx_stale = np.zeros(wf_coded.n_fast, dtype=np.complex128)
        rx_stale[400 : 400 + len(p_lfm)] = p_lfm
        pc_matched = float(np.max(np.abs(pulse_compress(rx_stale, p_lfm))))
        pc_mismatched = float(np.max(np.abs(pulse_compress(rx_stale, p_coded))))
        suppression_db = 20.0 * math.log10(pc_matched / max(pc_mismatched, 1e-12))
        self.assertGreater(suppression_db, 10.0)

    def test_crosseye_ep_catches_178_and_exact_180_deg_and_freq_hop_defeats_it(self) -> None:
        wf = WaveformConfig()
        pulse = generate_pulse(wf)
        ep_cfg = EPConfig(freq_hop_hz=250.0e6)

        # 178 deg: caught by quadrature Im(M) even at 5 km;
        # 180 deg (Im(M)==0): caught by wavefront curvature residual at 2 km / 16 m baseline.
        cases = (
            (178.0, 5000.0, 14.0),
            (180.0, 2000.0, 16.0),
        )
        for phi_deg, r_m, b_m in cases:
            arr_cpi1 = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
            radar1 = RadarConfig(array=arr_cpi1, waveform=wf)
            T1 = build_subarray_matrix(arr_cpi1, 0.0, 0.0)
            host = TargetState(
                range_m=r_m, vr_mps=45.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0
            )
            ce_cfg = CrossEyeConfig(
                baseline_m=b_m,
                amp_ratio=0.92,
                phase_rad=math.radians(phi_deg),
                jsr_db=32.0,
                f_cal_hz=10.0e9,
                path_delay_mismatch_s=2.0e-9,
            )
            cpi1 = synthesize_ea_cpi(
                radar1,
                [host],
                T1,
                pulse,
                scenario=JammerScenario(crosseye=(ce_cfg,)),
                rng=np.random.default_rng(301),
            )
            det1, tel1 = extract_detections(radar1, T1, cpi1, pulse, ep_cfg=ep_cfg, enable_ep=True)
            self.assertTrue(tel1["crosseye_detected"])
            self.assertTrue(det1[0].crosseye_flag)

            tracker = KinematicEPTracker(
                init_range_m=r_m + 5.0,
                init_vr_mps=45.0,
                init_u=0.0,
                init_v=0.0,
                nominal_f0_hz=10.0e9,
            )
            st1 = tracker.step(det1, dt_s=0.1, ep_cfg=ep_cfg)
            self.assertTrue(st1.crosseye_flagged)
            self.assertAlmostEqual(st1.next_f0_hz, 10.25e9, delta=1.0)
            az_coast, _ = uv_to_azel(st1.x[2], st1.x[3])
            self.assertLess(math.degrees(abs(float(az_coast))), 0.05)

            # CPI 2: hop to 10.25 GHz -> 2*pi * 250 MHz * 2 ns = pi shift destroys cancellation
            arr_cpi2 = ArrayConfig(f0_hz=st1.next_f0_hz, phase_bits=6)
            radar2 = RadarConfig(array=arr_cpi2, waveform=wf)
            T2 = build_subarray_matrix(arr_cpi2, 0.0, 0.0)
            host2 = TargetState(
                range_m=r_m - 45.0 * 0.1,
                vr_mps=45.0,
                az_rad=0.0,
                el_rad=0.0,
                snr_elem_sample_db=-18.0,
            )
            cpi2 = synthesize_ea_cpi(
                radar2,
                [host2],
                T2,
                pulse,
                scenario=JammerScenario(crosseye=(ce_cfg,)),
                rng=np.random.default_rng(302),
            )
            det2, tel2 = extract_detections(radar2, T2, cpi2, pulse, ep_cfg=ep_cfg, enable_ep=True)
            self.assertFalse(tel2["crosseye_detected"])
            st2 = tracker.step(det2, dt_s=0.1, ep_cfg=ep_cfg)
            az_rec, _ = uv_to_azel(st2.x[2], st2.x[3])
            self.assertLess(math.degrees(abs(float(az_rec))), 0.15)

    def test_tracker_defeats_synchronized_rvgpo_across_engagement(self) -> None:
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
        rv_cfg = RVGPOConfig(
            jsr_db=14.0,
            dwell_s=0.2,
            pulloff_s=0.6,
            range_pull_rate_mps=50.0,
            range_pull_accel_mps2=40.0,
            synchronized=True,
        )

        tracker = KinematicEPTracker(
            init_range_m=r0,
            init_vr_mps=vr0,
            init_u=float(u0),
            init_v=float(v0),
            nominal_f0_hz=arr.f0_hz,
        )
        rng = np.random.default_rng(404)
        dt = 0.1
        max_ep_r_err = 0.0
        max_ep_v_err = 0.0
        max_unguarded_r_err = 0.0
        saw_rvgpo_flag = False

        for k in range(11):
            t_k = k * dt
            r_true = r0 - vr0 * t_k
            host_k = TargetState(
                range_m=r_true, vr_mps=vr0, az_rad=az0, el_rad=el0, snr_elem_sample_db=-15.0
            )
            cpi = synthesize_ea_cpi(
                radar,
                [host_k],
                T,
                pulse,
                scenario=JammerScenario(rvgpo=(rv_cfg,)),
                t_cpi_start_s=t_k,
                rng=rng,
            )
            dets, _ = extract_detections(radar, T, cpi, pulse, enable_ep=True)
            self.assertGreaterEqual(len(dets), 1)
            max_unguarded_r_err = max(max_unguarded_r_err, abs(dets[0].range_m - r_true))

            st = tracker.step(dets, dt_s=dt)
            max_ep_r_err = max(max_ep_r_err, abs(float(st.x[0]) - r_true))
            max_ep_v_err = max(max_ep_v_err, abs(float(st.x[1]) - vr0))
            if st.rvgpo_flagged:
                saw_rvgpo_flag = True

        self.assertGreater(max_unguarded_r_err, 15.0)
        self.assertLess(max_ep_r_err, 8.0)
        self.assertLess(max_ep_v_err, 3.0)
        self.assertTrue(saw_rvgpo_flag)

    def test_full_combined_ea_vs_ep_closed_loop(self) -> None:
        ep_cfg = EPConfig(freq_hop_hz=250.0e6)
        wf_lfm = WaveformConfig()
        pulse_lfm = generate_pulse(wf_lfm)

        tgt_az = math.radians(0.8)
        tgt_el = math.radians(-0.5)
        u_t, v_t = azel_to_uv(tgt_az, tgt_el)
        host1 = TargetState(
            range_m=5000.0, vr_mps=60.0, az_rad=tgt_az, el_rad=tgt_el, snr_elem_sample_db=-18.0
        )
        scenario = JammerScenario(
            sidelobe=(SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=0.0, jnr_elem_db=16.0),),
            isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),),
            crosseye=(
                CrossEyeConfig(
                    baseline_m=14.0,
                    amp_ratio=0.92,
                    phase_rad=math.radians(178.0),
                    jsr_db=32.0,
                    f_cal_hz=10.0e9,
                    path_delay_mismatch_s=2.0e-9,
                ),
            ),
        )

        # CPI 1 at 10.0 GHz
        arr1 = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
        radar1 = RadarConfig(array=arr1, waveform=wf_lfm)
        T1 = build_subarray_matrix(arr1, 0.0, 0.0)
        cpi1 = synthesize_ea_cpi(
            radar1, [host1], T1, pulse_lfm, scenario=scenario, rng=np.random.default_rng(501)
        )

        det_off, tel_off = extract_detections(radar1, T1, cpi1, pulse_lfm, enable_ep=False)
        self.assertGreater(tel_off["noise_floor_db"], 15.0)
        if det_off:
            az_off, _ = uv_to_azel(det_off[0].u, det_off[0].v)
            self.assertGreater(math.degrees(abs(float(az_off) - tgt_az)), 0.7)

        det1, tel1 = extract_detections(radar1, T1, cpi1, pulse_lfm, ep_cfg=ep_cfg, enable_ep=True)
        self.assertLess(tel1["noise_floor_db"], 1.5)
        self.assertTrue(tel1["isrj_detected"])
        self.assertTrue(tel1["crosseye_detected"])
        self.assertEqual(len(det1), 1)
        self.assertLess(abs(det1[0].range_m - host1.range_m), 6.0)

        tracker = KinematicEPTracker(
            init_range_m=5002.0,
            init_vr_mps=60.0,
            init_u=float(u_t),
            init_v=float(v_t),
            nominal_f0_hz=10.0e9,
        )
        st1 = tracker.step(det1, dt_s=0.1, ep_cfg=ep_cfg)
        self.assertTrue(st1.use_subpulse_code)
        self.assertTrue(st1.crosseye_flagged)
        self.assertAlmostEqual(st1.next_f0_hz, 10.25e9, delta=1.0)

        # CPI 2: closed-loop hop to 10.25 GHz + subpulse phase coding
        arr2 = ArrayConfig(f0_hz=st1.next_f0_hz, phase_bits=6)
        wf2 = WaveformConfig(
            code_type="subpulse_phase" if st1.use_subpulse_code else "lfm",
            subpulse_phases_rad=ep_cfg.subpulse_phases_rad,
        )
        radar2 = RadarConfig(array=arr2, waveform=wf2)
        T2 = build_subarray_matrix(arr2, 0.0, 0.0)
        pulse2 = generate_pulse(wf2)
        host2 = TargetState(
            range_m=5000.0 - 60.0 * 0.1,
            vr_mps=60.0,
            az_rad=tgt_az,
            el_rad=tgt_el,
            snr_elem_sample_db=-18.0,
        )
        cpi2 = synthesize_ea_cpi(
            radar2, [host2], T2, pulse2, scenario=scenario, rng=np.random.default_rng(502)
        )
        det2, tel2 = extract_detections(radar2, T2, cpi2, pulse2, ep_cfg=ep_cfg, enable_ep=True)
        self.assertFalse(tel2["crosseye_detected"])
        st2 = tracker.step(det2, dt_s=0.1, ep_cfg=ep_cfg)

        az_rec, el_rec = uv_to_azel(st2.x[2], st2.x[3])
        self.assertLess(abs(float(st2.x[0]) - host2.range_m), 8.0)
        self.assertLess(abs(float(st2.x[1]) - host2.vr_mps), 3.0)
        self.assertLess(math.degrees(abs(float(az_rec) - tgt_az)), 0.2)
        self.assertLess(math.degrees(abs(float(el_rec) - tgt_el)), 0.2)

    def test_isrj_ep_handles_25db_and_short_0p5us_3x_slices(self) -> None:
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

        modes = (
            (1.0, 1, 25.0),
            (0.8, 2, 25.0),
            (0.5, 3, 15.0),
            (0.5, 3, 25.0),
        )
        for idx, (slice_us, n_rep, jsr_db) in enumerate(modes):
            isrj_cfg = ISRJConfig(slice_width_s=slice_us * 1e-6, n_repeats=n_rep, jsr_db=jsr_db)
            cpi = synthesize_ea_cpi(
                radar,
                [tgt],
                T,
                pulse,
                scenario=JammerScenario(isrj=(isrj_cfg,)),
                rng=np.random.default_rng(700 + idx),
            )
            det_on, tel_on = extract_detections(radar, T, cpi, pulse, enable_ep=True)
            self.assertTrue(tel_on["isrj_detected"], msg=f"Failed mode {modes[idx]}")
            self.assertEqual(len(det_on), 1, msg=f"Extra detections in mode {modes[idx]}: {det_on}")
            self.assertLess(abs(det_on[0].range_m - tgt.range_m), 6.0)

    def test_crosseye_20db_detection_with_zero_clean_false_alarms(self) -> None:
        arr = ArrayConfig(phase_bits=6)
        wf = WaveformConfig()
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        pulse = generate_pulse(wf)
        ep_cfg = EPConfig()
        rng = np.random.default_rng(808)

        for k in range(12):
            az = math.radians(-1.5 + 3.0 * (k / 11.0))
            el = math.radians(1.0 - 2.0 * (k / 11.0))
            tgt_clean = TargetState(
                range_m=5000.0, vr_mps=45.0, az_rad=az, el_rad=el, snr_elem_sample_db=-18.0
            )
            cpi_clean = synthesize_ea_cpi(radar, [tgt_clean], T, pulse, rng=rng)
            _, tel_clean = extract_detections(radar, T, cpi_clean, pulse, ep_cfg=ep_cfg, enable_ep=True)
            self.assertFalse(tel_clean["crosseye_detected"])

        ce20 = CrossEyeConfig(baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=20.0)
        host = TargetState(range_m=5000.0, vr_mps=45.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0)
        hits = 0
        for _ in range(10):
            cpi_ce = synthesize_ea_cpi(
                radar, [host], T, pulse, scenario=JammerScenario(crosseye=(ce20,)), rng=rng
            )
            _, tel_ce = extract_detections(radar, T, cpi_ce, pulse, ep_cfg=ep_cfg, enable_ep=True)
            if tel_ce["crosseye_detected"]:
                hits += 1
        self.assertGreaterEqual(hits, 9)

    def test_mismatched_filter_reduces_masked_pulse_isl(self) -> None:
        wf = WaveformConfig()
        pulse = generate_pulse(wf)
        n_pulse = len(pulse)
        mask = np.zeros(n_pulse, dtype=bool)
        for start in range(0, n_pulse, 40):
            mask[start : min(start + 20, n_pulse)] = True

        g_mf = (pulse * mask) / np.linalg.norm(pulse * mask)
        w_mmf = design_mismatched_filter(pulse, mask, reg=1e-2)

        rx = np.zeros(wf.n_fast, dtype=np.complex128)
        d0 = 400
        rx[d0 : d0 + n_pulse] = pulse * mask
        pc_mf = np.abs(pulse_compress(rx, g_mf)) ** 2
        pc_mmf = np.abs(pulse_compress(rx, w_mmf)) ** 2

        isl_mask = np.ones(wf.n_fast, dtype=bool)
        isl_mask[d0 - 1 : d0 + 2] = False
        isl_mf_db = 10.0 * math.log10(float(np.sum(pc_mf[isl_mask]) / pc_mf[d0]))
        isl_mmf_db = 10.0 * math.log10(float(np.sum(pc_mmf[isl_mask]) / pc_mmf[d0]))
        self.assertGreater(isl_mf_db - isl_mmf_db, 3.0)


if __name__ == "__main__":
    unittest.main()
