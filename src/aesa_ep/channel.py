"""Baseband propagation channel and subarrayed CPI signal synthesizer."""

from __future__ import annotations

import numpy as np
from scipy.fft import fft, fftfreq, ifft, next_fast_len

from .array import subarray_steering_vector
from .config import RadarConfig, TargetState
from .constants import C_LIGHT
from .geometry import azel_to_uv


def fractional_delay_signal(
    pulse: np.ndarray,
    delay_samples: float,
    n_fast: int,
) -> np.ndarray:
    """Apply an arbitrary fractional sample delay to pulse over a buffer of length n_fast.

    Zero-pads past n_fast + len(pulse) to prevent circular wrap-around.
    """
    p = np.asarray(pulse, dtype=np.complex128)
    n_fft = next_fast_len(n_fast + len(p) + 64)
    spec = fft(p, n=n_fft)
    freqs = fftfreq(n_fft)
    phase_ramp = np.exp(-1j * 2.0 * np.pi * freqs * delay_samples)
    delayed = ifft(spec * phase_ramp)
    return delayed[:n_fast]


def synthesize_cpi(
    radar: RadarConfig,
    targets: list[TargetState],
    T: np.ndarray,
    ref_pulse: np.ndarray,
    rng: np.random.Generator | None = None,
    include_noise: bool = True,
) -> np.ndarray:
    """Synthesize complex subarray CPI data cube of shape (N_sub, N_pulses, N_fast).

    Uses stop-and-hop slow-time range kinematics:
        R_m = range_m - vr_mps * m * PRI
        tau_m = 2 * R_m / c
        phi_m = -4 * pi * R_m / lambda
    So vr_mps > 0 (closing) produces positive Doppler frequency +2 * vr / lambda.
    Subarray receiver noise follows covariance sigma_n^2 * diag(T^H T), preserving
    exact element-to-subarray noise scaling under tapers and T/R module faults.
    """
    if rng is None:
        rng = np.random.default_rng()

    arr = radar.array
    wf = radar.waveform
    n_sub = arr.n_sub
    n_pulses = wf.n_pulses
    n_fast = wf.n_fast
    n_pulse_samples = len(ref_pulse)
    sigma_n2 = radar.rx_noise_power_w
    wavelength = arr.wavelength_m

    cube = np.zeros((n_sub, n_pulses, n_fast), dtype=np.complex128)

    for tgt in targets:
        u_t, v_t = azel_to_uv(tgt.az_rad, tgt.el_rad)
        static_ang = tgt.az_rate_radps == 0.0 and tgt.el_rate_radps == 0.0
        a_sub = subarray_steering_vector(arr, T, float(u_t), float(v_t)) if static_ang else None

        snr_lin = 10.0 ** (tgt.snr_elem_sample_db / 10.0)
        amp_elem = np.sqrt(snr_lin * sigma_n2 * float(n_pulse_samples))

        if tgt.swerling_model == 0:
            rcs_draws = np.ones(n_pulses, dtype=np.complex128)
        elif tgt.swerling_model == 1:
            z = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2.0)
            rcs_draws = np.full(n_pulses, z, dtype=np.complex128)
        else:  # Swerling II
            rcs_draws = (
                rng.standard_normal(n_pulses) + 1j * rng.standard_normal(n_pulses)
            ) / np.sqrt(2.0)

        for m in range(n_pulses):
            t_m = m * wf.pri_s
            r_m = tgt.range_m - tgt.vr_mps * t_m - 0.5 * tgt.ar_mps2 * (t_m * t_m)
            if r_m <= 0.0:
                raise ValueError(f"Target range became non-positive at pulse {m}: {r_m}")
            delay_samp = (2.0 * r_m / C_LIGHT) * wf.fs_hz
            if delay_samp >= n_fast:
                continue

            if a_sub is None:
                u_m, v_m = azel_to_uv(
                    tgt.az_rad + tgt.az_rate_radps * t_m,
                    tgt.el_rad + tgt.el_rate_radps * t_m,
                )
                a_m = subarray_steering_vector(arr, T, float(u_m), float(v_m))
            else:
                a_m = a_sub

            carrier_phase = np.exp(-1j * 4.0 * np.pi * r_m / wavelength)
            rx_env = fractional_delay_signal(ref_pulse, delay_samp, n_fast)
            pulse_vec = amp_elem * rcs_draws[m] * carrier_phase * rx_env
            cube[:, m, :] += a_m[:, None] * pulse_vec[None, :]

    if include_noise:
        # Subarrays are disjoint, so T^H T is diagonal with entries ||T[:, s]||_2^2.
        col_std = np.sqrt(sigma_n2 * np.real(np.sum(T.conj() * T, axis=0)))
        noise = (
            rng.standard_normal((n_sub, n_pulses, n_fast))
            + 1j * rng.standard_normal((n_sub, n_pulses, n_fast))
        ) / np.sqrt(2.0)
        cube += col_std[:, None, None] * noise

    return cube
