"""Airborne look-down angle-Doppler ground clutter model (Ward / Brennan physics)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import fft, ifft, next_fast_len

from .array import subarray_steering_vector
from .config import ArrayConfig, RadarConfig
from .ea import SidelobeJammerConfig
from .geometry import azel_to_uv


@dataclass(frozen=True)
class ClutterConfig:
    """Look-down airborne radar clutter geometry and spectral spread parameters."""

    platform_speed_mps: float = 150.0
    platform_alt_m: float = 3000.0
    cnr_elem_db: float = 25.0
    n_patches: int = 181
    crab_angle_rad: float = 0.0
    icm_vel_std_mps: float = 0.0
    ref_range_m: float = 7500.0

    def __post_init__(self) -> None:
        if self.platform_speed_mps < 0.0:
            raise ValueError("platform_speed_mps must be non-negative.")
        if self.platform_alt_m < 0.0:
            raise ValueError("platform_alt_m must be non-negative.")
        if self.n_patches < 16:
            raise ValueError("n_patches must be >= 16.")
        if self.icm_vel_std_mps < 0.0:
            raise ValueError("icm_vel_std_mps must be non-negative.")
        if self.ref_range_m <= 0.0:
            raise ValueError("ref_range_m must be positive.")


def clutter_depression_sin_cos(cfg: ClutterConfig) -> tuple[float, float]:
    """Return (sin(el), cos(el)) depression cosines at ref_range_m."""
    sin_el = -min(0.95, cfg.platform_alt_m / cfg.ref_range_m)
    cos_el = math.sqrt(max(1.0 - sin_el * sin_el, 1e-12))
    return sin_el, cos_el


def clutter_patch_doppler_hz(
    cfg: ClutterConfig,
    arr: ArrayConfig,
    u_patches: np.ndarray,
) -> np.ndarray:
    """Compute ground clutter patch Doppler frequencies in Hz along azimuth cosine u."""
    _, cos_el = clutter_depression_sin_cos(cfg)
    u_clip = np.clip(np.asarray(u_patches, dtype=np.float64), -1.0, 1.0)
    w_az = np.sqrt(np.maximum(1.0 - u_clip * u_clip, 0.0))
    v_proj = cfg.platform_speed_mps * cos_el * (
        u_clip * math.cos(cfg.crab_angle_rad) + w_az * math.sin(cfg.crab_angle_rad)
    )
    return 2.0 * v_proj / arr.wavelength_m


def icm_temporal_covariance(
    n_pulses: int,
    pri_s: float,
    wavelength_m: float,
    icm_vel_std_mps: float,
) -> np.ndarray:
    """Return (n_pulses, n_pulses) Gaussian Internal Clutter Motion (ICM) correlation matrix."""
    if icm_vel_std_mps <= 0.0:
        return np.ones((n_pulses, n_pulses), dtype=np.float64)
    idx = np.arange(n_pulses, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * pri_s
    sigma_fd = 2.0 * icm_vel_std_mps / wavelength_m
    return np.exp(-2.0 * (np.pi * sigma_fd * dt) ** 2)


def analytical_clutter_covariance(
    radar: RadarConfig,
    clutter: ClutterConfig,
    T: np.ndarray,
    n_pulses_st: int | None = None,
    sidelobe_jammers: tuple[SidelobeJammerConfig, ...] = (),
    include_noise: bool = True,
) -> np.ndarray:
    """Build exact (M*N_sub, M*N_sub) space-time covariance (temporal x spatial).

    Uses Kronecker ordering temporal (M) x spatial (N_sub).
    """
    arr = radar.array
    wf = radar.waveform
    m_st = wf.n_pulses if n_pulses_st is None else n_pulses_st
    n_sub = arr.n_sub
    dim = m_st * n_sub

    sin_el, _ = clutter_depression_sin_cos(clutter)
    u_q = np.linspace(-1.0, 1.0, clutter.n_patches, dtype=np.float64)
    fd_q = clutter_patch_doppler_hz(clutter, arr, u_q)
    t_icm = icm_temporal_covariance(
        m_st, wf.pri_s, arr.wavelength_m, clutter.icm_vel_std_mps
    )

    p_c = radar.rx_noise_power_w * (10.0 ** (clutter.cnr_elem_db / 10.0))
    p_patch = p_c / float(clutter.n_patches)
    pulses = np.arange(m_st, dtype=np.float64)

    r_total = np.zeros((dim, dim), dtype=np.complex128)
    for q in range(clutter.n_patches):
        a_q = subarray_steering_vector(arr, T, float(u_q[q]), sin_el)
        b_q = np.exp(1j * 2.0 * np.pi * fd_q[q] * pulses * wf.pri_s)
        r_t = t_icm * np.outer(b_q, b_q.conj())
        r_s = np.outer(a_q, a_q.conj())
        r_total += p_patch * np.kron(r_t, r_s)

    if sidelobe_jammers:
        eye_m = np.eye(m_st, dtype=np.complex128)
        for sl in sidelobe_jammers:
            u_j, v_j = azel_to_uv(sl.az_rad, sl.el_rad)
            a_j = subarray_steering_vector(arr, T, float(u_j), float(v_j))
            p_j = radar.rx_noise_power_w * (10.0 ** (sl.jnr_elem_db / 10.0))
            r_total += p_j * np.kron(eye_m, np.outer(a_j, a_j.conj()))

    if include_noise:
        diag_tt = np.diag(np.real(np.sum(T.conj() * T, axis=0))).astype(np.complex128)
        r_total += radar.rx_noise_power_w * np.kron(np.eye(m_st, dtype=np.complex128), diag_tt)

    return 0.5 * (r_total + r_total.conj().T)


def synthesize_clutter_cpi(
    radar: RadarConfig,
    clutter: ClutterConfig,
    T: np.ndarray,
    ref_pulse: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize stationary look-down clutter CPI cube of shape (N_sub, N_pulses, N_fast).

    Calibrated so post-pulse-compression clutter-to-noise power per element matches
    clutter.cnr_elem_db across all fast-time range bins.
    """
    if rng is None:
        rng = np.random.default_rng()

    arr = radar.array
    wf = radar.waveform
    n_sub = arr.n_sub
    n_pulses = wf.n_pulses
    n_fast = wf.n_fast
    h = np.asarray(ref_pulse, dtype=np.complex128)
    n_pulse = len(h)

    r_ss = np.correlate(h, h, mode="full")
    r_ss_energy = max(float(np.sum(np.abs(r_ss) ** 2)), 1e-12)

    p_c = radar.rx_noise_power_w * (10.0 ** (clutter.cnr_elem_db / 10.0))
    p_patch_raw = p_c / (float(clutter.n_patches) * r_ss_energy)

    sin_el, _ = clutter_depression_sin_cos(clutter)
    u_q = np.linspace(-1.0, 1.0, clutter.n_patches, dtype=np.float64)
    fd_q = clutter_patch_doppler_hz(clutter, arr, u_q)

    a_sub_mat = np.column_stack(
        [subarray_steering_vector(arr, T, float(u_val), sin_el) for u_val in u_q]
    )  # (N_sub, N_patches)

    t_icm = icm_temporal_covariance(
        n_pulses, wf.pri_s, arr.wavelength_m, clutter.icm_vel_std_mps
    )
    if clutter.icm_vel_std_mps <= 0.0:
        icm_modes = np.ones((n_pulses, 1), dtype=np.float64)
    else:
        eigvals, eigvecs = np.linalg.eigh(t_icm)
        keep = eigvals > 1e-6 * float(np.max(eigvals))
        icm_modes = eigvecs[:, keep] * np.sqrt(np.maximum(eigvals[keep], 0.0))[None, :]

    n_src = n_fast + n_pulse - 1
    n_fft = next_fast_len(n_src + n_pulse - 1)
    h_spec = fft(h, n=n_fft)

    k_icm = icm_modes.shape[1]
    conv_modes = np.zeros((k_icm, clutter.n_patches, n_fast), dtype=np.complex128)
    scale = math.sqrt(p_patch_raw / 2.0)
    for k in range(k_icm):
        z_k = scale * (
            rng.standard_normal((clutter.n_patches, n_src))
            + 1j * rng.standard_normal((clutter.n_patches, n_src))
        )
        c_k = ifft(fft(z_k, n=n_fft, axis=-1) * h_spec[None, :], axis=-1)
        conv_modes[k] = c_k[:, n_pulse - 1 : n_pulse - 1 + n_fast]

    pulses = np.arange(n_pulses, dtype=np.float64)
    doppler_mat = np.exp(
        1j * 2.0 * np.pi * pulses[:, None] * wf.pri_s * fd_q[None, :]
    )  # (N_pulses, N_patches)

    cube = np.zeros((n_sub, n_pulses, n_fast), dtype=np.complex128)
    for m in range(n_pulses):
        patch_fast = np.zeros((clutter.n_patches, n_fast), dtype=np.complex128)
        for k in range(k_icm):
            patch_fast += icm_modes[m, k] * conv_modes[k]
        patch_fast *= doppler_mat[m, :, None]
        cube[:, m, :] = a_sub_mat @ patch_fast

    return cube
