"""Digital beamforming, Range-Doppler processing, 2D CA-CFAR, and monopulse."""

from __future__ import annotations

import numpy as np
from scipy.fft import fft, fftfreq, fftshift
from scipy.signal import windows

from .config import WaveformConfig
from .constants import C_LIGHT
from .waveform import pulse_compress


def form_monopulse_cubes(
    cpi_sub: np.ndarray,
    w_sum: np.ndarray,
    w_daz: np.ndarray,
    w_del: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply digital subarray weights to (N_sub, N_pulses, N_fast) CPI cube.

    Returns (sum_cube, daz_cube, del_cube), each of shape (N_pulses, N_fast).
    """
    sum_cube = np.tensordot(w_sum.conj(), cpi_sub, axes=(0, 0))
    daz_cube = np.tensordot(w_daz.conj(), cpi_sub, axes=(0, 0))
    del_cube = np.tensordot(w_del.conj(), cpi_sub, axes=(0, 0))
    return sum_cube, daz_cube, del_cube


def _doppler_window(name: str | None, n_pulses: int) -> np.ndarray:
    if name is None:
        w = np.ones(n_pulses, dtype=np.float64)
    elif name == "hann":
        w = windows.hann(n_pulses, sym=False)
    elif name == "hamming":
        w = windows.hamming(n_pulses, sym=False)
    elif name == "blackman":
        w = windows.blackman(n_pulses, sym=False)
    else:
        raise ValueError(f"Unsupported Doppler window: {name}")
    return w / np.linalg.norm(w)


def range_doppler_map(
    cube: np.ndarray,
    ref_pulse: np.ndarray,
    doppler_window: str | None = "hann",
    range_window: str | None = None,
) -> np.ndarray:
    """Compute complex Range-Doppler map of shape (N_pulses, N_fast).

    Slow-time window is unit-L2 normalized so white noise power per bin
    remains unchanged across range compression and Doppler processing.
    """
    pc = pulse_compress(cube, ref_pulse, window=range_window)
    w_d = _doppler_window(doppler_window, pc.shape[0])
    rd = fftshift(fft(pc * w_d[:, None], axis=0), axes=0)
    return rd


def range_axis_m(wf: WaveformConfig) -> np.ndarray:
    """Return fast-time range bin centers in meters, shape (N_fast,)."""
    return np.arange(wf.n_fast, dtype=np.float64) * (C_LIGHT / (2.0 * wf.fs_hz))


def doppler_axis_hz(wf: WaveformConfig) -> np.ndarray:
    """Return fftshifted Doppler frequency axis in Hz, shape (N_pulses,)."""
    return fftshift(fftfreq(wf.n_pulses, d=wf.pri_s))


def velocity_axis_mps(wf: WaveformConfig, wavelength_m: float) -> np.ndarray:
    """Return fftshifted radial velocity axis in m/s (positive closing), shape (N_pulses,)."""
    return 0.5 * wavelength_m * doppler_axis_hz(wf)


def _box_sum_2d(arr: np.ndarray, hr: int, hc: int) -> np.ndarray:
    """Compute exact 2D sliding box sum over [i-hr:i+hr+1, j-hc:j+hc+1] in O(MN)."""
    rows, cols = arr.shape
    pad = np.pad(arr, ((hr + 1, hr), (hc + 1, hc)), mode="constant", constant_values=0.0)
    cs = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    r1 = 2 * hr + 1
    c1 = 2 * hc + 1
    return (
        cs[r1 : r1 + rows, c1 : c1 + cols]
        - cs[:rows, c1 : c1 + cols]
        - cs[r1 : r1 + rows, :cols]
        + cs[:rows, :cols]
    )


def ca_cfar_2d(
    power_map: np.ndarray,
    pfa: float = 1e-5,
    guard: tuple[int, int] = (2, 2),
    train: tuple[int, int] = (4, 6),
) -> tuple[np.ndarray, np.ndarray]:
    """2D Cell-Averaging CFAR detector on a Range-Doppler power map.

    Computes exact cell-level threshold factor alpha = N_eff * (pfa**(-1/N_eff) - 1)
    where N_eff is the number of valid training cells in bounds at each pixel,
    via an O(M * N_fast) summed-area table.
    Returns (detections_bool, threshold_map).
    """
    if not (0.0 < pfa < 1.0):
        raise ValueError("pfa must be in (0, 1).")
    gd, gr = guard
    td, tr = train
    hd = gd + td
    hr = gr + tr

    pm = np.asarray(power_map, dtype=np.float64)
    ones = np.ones_like(pm)
    train_sum = np.maximum(_box_sum_2d(pm, hd, hr) - _box_sum_2d(pm, gd, gr), 0.0)
    train_cnt = np.maximum(_box_sum_2d(ones, hd, hr) - _box_sum_2d(ones, gd, gr), 0.0)

    safe_cnt = np.maximum(train_cnt, 1.0)
    noise_est = train_sum / safe_cnt
    alpha = safe_cnt * (np.power(pfa, -1.0 / safe_cnt) - 1.0)
    threshold = alpha * noise_est
    detections = (train_cnt >= 1.0) & (pm > threshold)
    return detections, threshold


def complex_monopulse_ratio(
    d_val: complex | np.ndarray,
    s_val: complex | np.ndarray,
) -> complex | np.ndarray:
    """Return complex monopulse ratio M = (-1j * Delta) / Sigma.

    Re(M) tracks angular offset from boresight; Im(M) measures quadrature
    wavefront distortion (vanishes for an ideal far-field point target).
    """
    return (-1j * d_val) / s_val


def estimate_target_uv(
    daz_val: complex,
    del_val: complex,
    sum_val: complex,
    u0: float,
    v0: float,
    k_u: float,
    k_v: float,
) -> tuple[float, float, float, float]:
    """Estimate target (u, v) and return quadrature anomalies (im_az, im_el)."""
    m_az = complex_monopulse_ratio(daz_val, sum_val)
    m_el = complex_monopulse_ratio(del_val, sum_val)
    u_est = float(u0 + np.real(m_az) / k_u)
    v_est = float(v0 + np.real(m_el) / k_v)
    return u_est, v_est, float(np.imag(m_az)), float(np.imag(m_el))
