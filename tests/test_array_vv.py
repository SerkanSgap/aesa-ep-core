"""Analytical verification & validation tests for subarrayed AESA array and monopulse."""

from __future__ import annotations

import math
import unittest

import numpy as np

from aesa_ep.array import (
    array_pattern_uv,
    build_subarray_matrix,
    calibrate_monopulse_slope,
    element_steering_vector,
    monopulse_weights,
    quantize_phase,
    subarray_steering_vector,
)
from aesa_ep.config import ArrayConfig
from aesa_ep.geometry import azel_to_uv, element_positions
from aesa_ep.processing import complex_monopulse_ratio, estimate_target_uv


class TestArrayVV(unittest.TestCase):
    def test_uniform_3db_beamwidth_matches_theory(self) -> None:
        cfg = ArrayConfig(phase_bits=None, taper="uniform")
        T = build_subarray_matrix(cfg, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(cfg)

        u = np.linspace(-0.5, 0.5, 20001)
        v = np.zeros_like(u)
        pat = np.abs(array_pattern_uv(cfg, T, w_sum, u, v))
        pat_norm = pat / np.max(pat)

        above = np.where(pat_norm >= 1.0 / math.sqrt(2.0))[0]
        bw_rad = 2.0 * math.asin(float(u[above[-1]]))
        bw_deg = math.degrees(bw_rad)

        # Standard uniform linear aperture 3-dB beamwidth: 0.886 * lambda / (N * d)
        theory_deg = math.degrees(0.886 / (cfg.nx * cfg.spacing_lambda))
        self.assertAlmostEqual(bw_deg, theory_deg, delta=0.15)

    def test_taylor_taper_sidelobe_level(self) -> None:
        cfg = ArrayConfig(phase_bits=None, taper="taylor", taylor_nbar=4, taylor_sll_db=30.0)
        T = build_subarray_matrix(cfg, 0.0, 0.0)
        w_sum, _, _ = monopulse_weights(cfg)

        u = np.linspace(-0.95, 0.95, 8001)
        v = np.zeros_like(u)
        pat_db = 20.0 * np.log10(np.abs(array_pattern_uv(cfg, T, w_sum, u, v)) + 1e-15)
        pat_db -= np.max(pat_db)

        # First null for 16-element Taylor(30 dB) is near |u| ~ 0.16; mask mainlobe |u| <= 0.18
        sll_db = float(np.max(pat_db[np.abs(u) > 0.18]))
        self.assertGreaterEqual(sll_db, -31.5)
        self.assertLessEqual(sll_db, -29.0)

    def test_subarray_pattern_matches_ideal_ura(self) -> None:
        cfg = ArrayConfig(phase_bits=None, taper="uniform")
        u0, v0 = azel_to_uv(math.radians(15.0), math.radians(-8.0))
        T = build_subarray_matrix(cfg, u0, v0)
        w_sum, _, _ = monopulse_weights(cfg)

        u = np.linspace(-0.8, 0.8, 401)
        v = np.full_like(u, v0)
        resp_sub = array_pattern_uv(cfg, T, w_sum, u, v)

        # Ideal 256-element URA steered to (u0, v0) with identical unit-norm weighting
        a0 = element_steering_vector(cfg, u0, v0) / math.sqrt(cfg.n_elem)
        x, y = element_positions(cfg)
        phase = cfg.k0 * (x[:, None] * u[None, :] + y[:, None] * v[None, :])
        resp_ideal = a0.conj() @ np.exp(1j * phase)

        max_err = float(np.max(np.abs(resp_sub - resp_ideal)))
        self.assertLess(max_err, 1e-12)

    def test_6bit_quantization_rms_phase_and_gain_loss(self) -> None:
        cfg_q = ArrayConfig(phase_bits=6, taper="uniform")
        cfg_id = ArrayConfig(phase_bits=None, taper="uniform")
        u0, v0 = azel_to_uv(math.radians(17.3), math.radians(-9.7))

        x, y = element_positions(cfg_q)
        ideal_phase = cfg_q.k0 * (x * u0 + y * v0)
        q_phase = quantize_phase(ideal_phase, cfg_q.phase_bits)
        phase_err = np.angle(np.exp(1j * (q_phase - ideal_phase)))
        rms_deg = math.degrees(float(np.sqrt(np.mean(phase_err**2))))

        theory_rms_deg = math.degrees((2.0 * math.pi / 64.0) / math.sqrt(12.0))
        self.assertAlmostEqual(rms_deg, theory_rms_deg, delta=0.2)

        T_q = build_subarray_matrix(cfg_q, u0, v0)
        T_id = build_subarray_matrix(cfg_id, u0, v0)
        w_sum, _, _ = monopulse_weights(cfg_q)
        g_q = abs(w_sum.conj() @ subarray_steering_vector(cfg_q, T_q, u0, v0)) ** 2
        g_id = abs(w_sum.conj() @ subarray_steering_vector(cfg_id, T_id, u0, v0)) ** 2
        loss_db = 10.0 * math.log10(g_id / g_q)
        self.assertLess(loss_db, 0.05)

    def test_tr_module_failure_gain_drop(self) -> None:
        cfg = ArrayConfig(phase_bits=None, taper="uniform")
        health = np.ones(cfg.n_elem, dtype=np.float64)
        rng = np.random.default_rng(7)
        failed_idx = rng.choice(cfg.n_elem, size=26, replace=False)
        health[failed_idx] = 0.0

        T_nom = build_subarray_matrix(cfg, 0.0, 0.0)
        T_deg = build_subarray_matrix(cfg, 0.0, 0.0, tr_health=health)
        w_sum, _, _ = monopulse_weights(cfg)

        g_nom = abs(w_sum.conj() @ subarray_steering_vector(cfg, T_nom, 0.0, 0.0)) ** 2
        g_deg = abs(w_sum.conj() @ subarray_steering_vector(cfg, T_deg, 0.0, 0.0)) ** 2
        drop_db = 10.0 * math.log10(g_deg / g_nom)
        expected_db = 20.0 * math.log10((cfg.n_elem - 26) / cfg.n_elem)
        self.assertAlmostEqual(drop_db, expected_db, delta=0.05)

    def test_monopulse_linearity_and_quadrature_purity(self) -> None:
        for bits in (None, 6):
            cfg = ArrayConfig(phase_bits=bits, taper="uniform")
            u0, v0 = azel_to_uv(math.radians(8.0), math.radians(-4.0))
            T = build_subarray_matrix(cfg, u0, v0)
            w_sum, w_daz, w_del = monopulse_weights(cfg)
            k_u, k_v = calibrate_monopulse_slope(cfg, T, w_sum, w_daz, w_del, u0, v0)

            self.assertGreater(k_u, 0.0)
            self.assertGreater(k_v, 0.0)

            # Test within +/-0.25 beamwidth (~1.5 deg) of steered axis
            du = math.radians(1.0)
            dv = math.radians(-0.75)
            a_t = subarray_steering_vector(cfg, T, u0 + du, v0 + dv)
            s_val = w_sum.conj() @ a_t
            daz_val = w_daz.conj() @ a_t
            del_val = w_del.conj() @ a_t

            u_est, v_est, im_az, im_el = estimate_target_uv(
                daz_val, del_val, s_val, u0, v0, k_u, k_v
            )
            err_u_deg = math.degrees(abs(u_est - (u0 + du)))
            err_v_deg = math.degrees(abs(v_est - (v0 + dv)))
            self.assertLess(err_u_deg, 0.03)
            self.assertLess(err_v_deg, 0.03)

            if bits is None:
                self.assertLess(abs(im_az), 1e-12)
                self.assertLess(abs(im_el), 1e-12)
            else:
                self.assertLess(abs(im_az), 1e-2)
                self.assertLess(abs(im_el), 1e-2)

            # Verify sign convention of complex_monopulse_ratio directly
            m_pos = complex_monopulse_ratio(
                w_daz.conj() @ subarray_steering_vector(cfg, T, u0 + 0.01, v0),
                w_sum.conj() @ subarray_steering_vector(cfg, T, u0 + 0.01, v0),
            )
            self.assertGreater(np.real(m_pos), 0.0)


if __name__ == "__main__":
    unittest.main()
