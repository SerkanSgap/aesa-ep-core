"""Sub-arrayed AESA steering, phase quantization, tapering, and monopulse weights."""

from __future__ import annotations

import numpy as np
from scipy.signal import windows

from .config import ArrayConfig
from .geometry import element_positions, subarray_centers, subarray_indices


def quantize_phase(phase_rad: np.ndarray, bits: int | None) -> np.ndarray:
    """Quantize phase angles in radians to an N-bit uniform phase shifter grid."""
    if bits is None:
        return np.asarray(phase_rad, dtype=np.float64)
    step = 2.0 * np.pi / float(1 << bits)
    return step * np.round(phase_rad / step)


def element_steering_vector(
    cfg: ArrayConfig,
    u: float,
    v: float,
) -> np.ndarray:
    """Return ideal element-level spatial steering vector a(u, v), shape (N_elem,)."""
    x, y = element_positions(cfg)
    return np.exp(1j * cfg.k0 * (x * u + y * v))


def element_taper_weights(cfg: ArrayConfig) -> np.ndarray:
    """Return separable real element amplitude taper, shape (N_elem,).

    Normalized so sum(w^2) == N_sub. Under a uniform taper with healthy elements,
    each subarray column has unit L2 norm (T^H @ T == I). Under a Taylor taper,
    average subarray column power remains 1.0 while preserving inter-subarray
    amplitude weighting for sidelobe control.
    """
    if cfg.taper == "uniform":
        w = np.ones(cfg.n_elem, dtype=np.float64)
    else:
        wx = windows.taylor(
            cfg.nx, nbar=cfg.taylor_nbar, sll=cfg.taylor_sll_db, norm=False
        )
        wy = windows.taylor(
            cfg.ny, nbar=cfg.taylor_nbar, sll=cfg.taylor_sll_db, norm=False
        )
        w = np.outer(wx, wy).reshape(-1).astype(np.float64)
    w *= np.sqrt(float(cfg.n_sub) / np.sum(w * w))
    return w


def build_subarray_matrix(
    cfg: ArrayConfig,
    u0: float,
    v0: float,
    tr_health: np.ndarray | None = None,
) -> np.ndarray:
    """Build analog subarray combining matrix T of shape (N_elem, N_sub).

    Column s maps subarray s elements to digital channel s using quantized
    analog phase shifters steered to (u0, v0), element taper, and T/R health
    mask (1.0 nominal, 0.0 failed). Nominal column normalization is fixed by
    element_taper_weights so failed T/R modules reduce gain and perturb sidelobes.
    """
    x, y = element_positions(cfg)
    taper = element_taper_weights(cfg)
    if tr_health is None:
        health = np.ones(cfg.n_elem, dtype=np.float64)
    else:
        health = np.asarray(tr_health, dtype=np.float64)
        if health.shape != (cfg.n_elem,):
            raise ValueError(f"tr_health must have shape ({cfg.n_elem},).")

    steer_phase = cfg.k0 * (x * u0 + y * v0)
    q_phase = quantize_phase(steer_phase, cfg.phase_bits)
    elem_weights = health * taper * np.exp(1j * q_phase)

    T = np.zeros((cfg.n_elem, cfg.n_sub), dtype=np.complex128)
    for s, idx in enumerate(subarray_indices(cfg)):
        T[idx, s] = elem_weights[idx]
    return T


def subarray_steering_vector(
    cfg: ArrayConfig,
    T: np.ndarray,
    u: float,
    v: float,
) -> np.ndarray:
    """Return post-analog-combining subarray steering vector T^H a(u, v), shape (N_sub,)."""
    a_elem = element_steering_vector(cfg, u, v)
    return T.conj().T @ a_elem


def monopulse_weights(
    cfg: ArrayConfig,
    taper: str = "uniform",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit-norm digital monopulse weights (w_sum, w_daz, w_del), shape (N_sub,)."""
    if taper == "uniform":
        w_sum = np.ones(cfg.n_sub, dtype=np.float64)
    elif taper == "taylor":
        wx = windows.taylor(cfg.sub_nx, nbar=2, sll=25.0, norm=False)
        wy = windows.taylor(cfg.sub_ny, nbar=2, sll=25.0, norm=False)
        w_sum = np.outer(wx, wy).reshape(-1).astype(np.float64)
    else:
        raise ValueError(f"Unsupported monopulse taper: {taper}")

    w_sum = w_sum / np.linalg.norm(w_sum)

    cx, cy = subarray_centers(cfg)
    w_daz = np.sign(cx) * w_sum
    w_del = np.sign(cy) * w_sum
    w_daz = w_daz / np.linalg.norm(w_daz)
    w_del = w_del / np.linalg.norm(w_del)
    return w_sum.astype(np.complex128), w_daz.astype(np.complex128), w_del.astype(np.complex128)


def array_pattern_uv(
    cfg: ArrayConfig,
    T: np.ndarray,
    w_dig: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate complex array response w_dig^H @ T^H @ a(u, v) over u/v arrays."""
    u_arr = np.asarray(u_grid, dtype=np.float64)
    v_arr = np.asarray(v_grid, dtype=np.float64)
    if u_arr.shape != v_arr.shape:
        raise ValueError("u_grid and v_grid must have identical shapes.")

    x, y = element_positions(cfg)
    w_eff = T @ np.asarray(w_dig, dtype=np.complex128)  # (N_elem,)

    u_flat = u_arr.reshape(-1)
    v_flat = v_arr.reshape(-1)
    phase = cfg.k0 * (x[:, None] * u_flat[None, :] + y[:, None] * v_flat[None, :])
    resp = w_eff.conj() @ np.exp(1j * phase)
    return resp.reshape(u_arr.shape)


def calibrate_monopulse_slope(
    cfg: ArrayConfig,
    T: np.ndarray,
    w_sum: np.ndarray,
    w_daz: np.ndarray,
    w_del: np.ndarray,
    u0: float,
    v0: float,
    du: float = 1e-4,
) -> tuple[float, float]:
    """Numerically calibrate monopulse error slopes (k_u, k_v) in 1/sine-space-unit.

    Uses M = (-1j * Delta) / Sigma so Re(M) > 0 for positive target offset
    relative to the steered direction (u0, v0).
    """
    a_up = subarray_steering_vector(cfg, T, u0 + du, v0)
    a_um = subarray_steering_vector(cfg, T, u0 - du, v0)
    m_up = (-1j * (w_daz.conj() @ a_up)) / (w_sum.conj() @ a_up)
    m_um = (-1j * (w_daz.conj() @ a_um)) / (w_sum.conj() @ a_um)
    k_u = float(np.real(m_up - m_um) / (2.0 * du))

    a_vp = subarray_steering_vector(cfg, T, u0, v0 + du)
    a_vm = subarray_steering_vector(cfg, T, u0, v0 - du)
    m_vp = (-1j * (w_del.conj() @ a_vp)) / (w_sum.conj() @ a_vp)
    m_vm = (-1j * (w_del.conj() @ a_vm)) / (w_sum.conj() @ a_vm)
    k_v = float(np.real(m_vp - m_vm) / (2.0 * du))
    return k_u, k_v
