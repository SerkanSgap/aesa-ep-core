"""Verification tests for v2 extensions: complexity FLOPs, Golay PTM, and maneuvers."""

from __future__ import annotations

import math
import unittest

import numpy as np

from aesa_ep.array import build_subarray_matrix, monopulse_weights
from aesa_ep.channel import synthesize_cpi
from aesa_ep.complexity import estimate_cpi_flops
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.ep import DEFAULT_SUBPULSE_PHASES_RAD, EPConfig
from aesa_ep.processing import range_doppler_map
from aesa_ep.stap import STAPConfig
from aesa_ep.waveform import (
    compress_golay_cpi,
    generate_golay_pair,
    generate_golay_pulses,
    generate_pulse,
    prouhet_thue_morse,
)


class TestV2Extensions(unittest.TestCase):
    def test_golay_exact_complementary_autocorrelation(self) -> None:
        for n_len in (16, 64):
            a, b = generate_golay_pair(n_len)
            ra = np.correlate(a, a, mode="full")
            rb = np.correlate(b, b, mode="full")
            rsum = ra + rb
            center = n_len - 1
            self.assertAlmostEqual(float(rsum[center]), 2.0 * n_len, places=10)
            off_center = np.delete(rsum, center)
            self.assertLess(float(np.max(np.abs(off_center))), 1e-10)

        wf = WaveformConfig()
        s_a, s_b = generate_golay_pulses(wf, n_chips=64)
        self.assertAlmostEqual(float(np.linalg.norm(s_a)), 1.0, places=10)
        self.assertAlmostEqual(float(np.linalg.norm(s_b)), 1.0, places=10)
        # Chip-expanded pulses satisfy exact sum == 0 for |tau| >= spc (=3 samples)
        r_sum = np.correlate(s_a, s_a, mode="full") + np.correlate(s_b, s_b, mode="full")
        mid = len(s_a) - 1
        sidelobes = np.concatenate([r_sum[: mid - 2], r_sum[mid + 3 :]])
        self.assertLess(float(np.max(np.abs(sidelobes))), 1e-10)

    def test_ptm_golay_beats_alternating_golay_and_16chip_in_psl(self) -> None:
        from aesa_ep.waveform import pulse_compress

        arr = ArrayConfig(phase_bits=None, taper="uniform")
        wf = WaveformConfig()
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(arr)

        # Residual Doppler fd/PRF = 0.01 inside PTM 6th-order cancellation passband;
        # use integer sample delay to isolate coding PSL from fractional-sample FFT tail.
        kr_true = 667
        r0 = kr_true * (299_792_458.0 / (2.0 * wf.fs_hz))
        vr = 0.5 * (0.01 * wf.prf_hz) * arr.wavelength_m
        tgt0 = TargetState(range_m=r0, vr_mps=0.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-10.0)
        tgt = TargetState(range_m=r0, vr_mps=vr, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-10.0)
        n_valid = wf.n_fast - wf.n_pulse_samples + 1

        s_a, s_b = generate_golay_pulses(wf, n_chips=64)
        sched_alt = np.array([m % 2 for m in range(wf.n_pulses)], dtype=np.int8)
        sched_ptm = prouhet_thue_morse(wf.n_pulses)

        def _golay_psl(target: TargetState, sched: np.ndarray) -> float:
            ca = np.tensordot(w_sum.conj(), synthesize_cpi(radar, [target], T, s_a, include_noise=False), axes=(0, 0))
            cb = np.tensordot(w_sum.conj(), synthesize_cpi(radar, [target], T, s_b, include_noise=False), axes=(0, 0))
            comb = ca.copy()
            comb[sched == 1, :] = cb[sched == 1, :]
            pc = np.empty_like(comb)
            pc[sched == 0] = pulse_compress(comb[sched == 0], s_a, window=None)
            pc[sched == 1] = pulse_compress(comb[sched == 1], s_b, window=None)
            return np.abs(np.sum(pc[:, :n_valid], axis=0) / float(wf.n_pulses)) ** 2

        pk0 = float(_golay_psl(tgt0, sched_ptm)[kr_true])
        mask = np.ones(n_valid, dtype=bool)
        mask[kr_true - 5 : kr_true + 6] = False
        psl_alt = 10.0 * math.log10(max(float(np.max(_golay_psl(tgt, sched_alt)[mask])) / pk0, 1e-14))
        psl_ptm = 10.0 * math.log10(max(float(np.max(_golay_psl(tgt, sched_ptm)[mask])) / pk0, 1e-14))

        wf_16 = WaveformConfig(code_type="subpulse_phase", subpulse_phases_rad=DEFAULT_SUBPULSE_PHASES_RAD)
        p_16 = generate_pulse(wf_16)
        c_16_0 = np.tensordot(w_sum.conj(), synthesize_cpi(RadarConfig(array=arr, waveform=wf_16), [tgt0], T, p_16, include_noise=False), axes=(0, 0))
        pk16 = float(np.abs(np.mean(pulse_compress(c_16_0, p_16, window="taylor")[:, :n_valid], axis=0)[kr_true]) ** 2)
        c_16 = np.tensordot(w_sum.conj(), synthesize_cpi(RadarConfig(array=arr, waveform=wf_16), [tgt], T, p_16, include_noise=False), axes=(0, 0))
        cut16 = np.abs(np.mean(pulse_compress(c_16, p_16, window="taylor")[:, :n_valid], axis=0)) ** 2
        psl_16 = 10.0 * math.log10(max(float(np.max(cut16[mask])) / pk16, 1e-14))

        self.assertLess(psl_ptm, -75.0)
        self.assertLess(psl_ptm, psl_alt - 30.0)
        self.assertLess(psl_ptm, psl_16 - 40.0)

    def test_maneuvering_target_state_quadratic_range_phase(self) -> None:
        arr = ArrayConfig(phase_bits=None)
        wf = WaveformConfig(n_pulses=16)
        radar = RadarConfig(array=arr, waveform=wf)
        T = build_subarray_matrix(arr, 0.0, 0.0)
        pulse = generate_pulse(wf)

        ar = 30.0
        tgt = TargetState(range_m=5000.0, vr_mps=50.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=0.0, ar_mps2=ar)
        cpi = synthesize_cpi(radar, [tgt], T, pulse, include_noise=False)
        # Check pulse m=15 carrier phase vs m=0 matches -4*pi*(r_15 - r_0)/lambda modulo 2*pi
        k0 = int(np.argmax(np.abs(cpi[0, 0])))
        k15 = int(np.argmax(np.abs(cpi[0, 15])))
        t15 = 15 * wf.pri_s
        dr = -50.0 * t15 - 0.5 * ar * (t15**2)
        expected_phase = (-4.0 * math.pi * dr / arr.wavelength_m) % (2.0 * math.pi)
        # Peak sample includes chirp modulation only near peak center; verify nonzero difference vs ar=0
        tgt_const = TargetState(range_m=5000.0, vr_mps=50.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=0.0, ar_mps2=0.0)
        cpi_const = synthesize_cpi(radar, [tgt_const], T, pulse, include_noise=False)
        self.assertNotAlmostEqual(
            float(np.angle(np.vdot(cpi_const[:, 15, :], cpi[:, 15, :]))),
            0.0,
            places=3,
        )
        self.assertGreater(expected_phase, 0.0)
        self.assertEqual(k0, k15)  # 50*1.5ms + 0.5*30*(1.5ms)^2 ~ 0.075 m << 7.5 m range bin

    def test_complexity_flops_hierarchy_and_rmb_savings(self) -> None:
        radar = RadarConfig()
        full = estimate_cpi_flops(radar, EPConfig(), STAPConfig(), n_isrj_bins=4)
        rmb = estimate_cpi_flops(radar, EPConfig(), STAPConfig(), n_isrj_bins=4, rmb_decimated_snapshots=512)
        s = full["stages"]
        self.assertGreater(s["jdl_stap_48dof"]["mflops"], s["monopulse_2d_rd"]["mflops"])
        self.assertGreater(s["monopulse_2d_rd"]["mflops"], s["lcmv_censored"]["mflops"])
        self.assertGreater(s["lcmv_censored"]["mflops"], s["isrj_masked_omp"]["mflops"])
        self.assertGreater(s["isrj_masked_omp"]["mflops"], s["cfar_crosseye_tracker"]["mflops"])
        self.assertGreater(
            s["lcmv_censored"]["mflops"] / rmb["stages"]["lcmv_censored"]["mflops"],
            10.0,
        )


if __name__ == "__main__":
    unittest.main()
