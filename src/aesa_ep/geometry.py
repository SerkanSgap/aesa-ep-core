"""Aperture coordinate transforms and URA/subarray element indexing."""

from __future__ import annotations

import numpy as np

from .config import ArrayConfig


def azel_to_uv(
    az_rad: float | np.ndarray,
    el_rad: float | np.ndarray,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Convert (azimuth, elevation) in radians to direction cosines (u, v).

    Aperture lies in x-y plane with boresight along +z:
        u = sin(az) * cos(el)
        v = sin(el)
    """
    u = np.sin(az_rad) * np.cos(el_rad)
    v = np.sin(el_rad)
    if np.ndim(u) == 0 and np.ndim(v) == 0:
        return float(u), float(v)
    return u, v


def uv_to_azel(
    u: float | np.ndarray,
    v: float | np.ndarray,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Convert direction cosines (u, v) to (azimuth, elevation) in radians."""
    v_clipped = np.clip(v, -1.0, 1.0)
    el = np.arcsin(v_clipped)
    cos_el = np.maximum(np.cos(el), 1e-12)
    az = np.arcsin(np.clip(u / cos_el, -1.0, 1.0))
    if np.ndim(az) == 0 and np.ndim(el) == 0:
        return float(az), float(el)
    return az, el


def element_positions(cfg: ArrayConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return element (x, y) coordinates in meters, shape (N_elem,).

    Canonical ordering is row-major over (ix, iy) where ix in [0, nx), iy in [0, ny).
    """
    x_1d = (np.arange(cfg.nx, dtype=np.float64) - 0.5 * (cfg.nx - 1)) * cfg.dx_m
    y_1d = (np.arange(cfg.ny, dtype=np.float64) - 0.5 * (cfg.ny - 1)) * cfg.dy_m
    xx, yy = np.meshgrid(x_1d, y_1d, indexing="ij")
    return xx.reshape(-1), yy.reshape(-1)


def subarray_indices(cfg: ArrayConfig) -> list[np.ndarray]:
    """Return list of length N_sub containing canonical element indices per subarray."""
    ex = cfg.sub_elem_nx
    ey = cfg.sub_elem_ny
    groups: list[np.ndarray] = []
    for sx in range(cfg.sub_nx):
        for sy in range(cfg.sub_ny):
            ix = np.arange(sx * ex, (sx + 1) * ex)
            iy = np.arange(sy * ey, (sy + 1) * ey)
            gx, gy = np.meshgrid(ix, iy, indexing="ij")
            flat_idx = (gx * cfg.ny + gy).reshape(-1)
            groups.append(flat_idx)
    return groups


def subarray_centers(cfg: ArrayConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return subarray phase-center (cx, cy) coordinates in meters, shape (N_sub,)."""
    x, y = element_positions(cfg)
    groups = subarray_indices(cfg)
    cx = np.array([np.mean(x[idx]) for idx in groups], dtype=np.float64)
    cy = np.array([np.mean(y[idx]) for idx in groups], dtype=np.float64)
    return cx, cy
