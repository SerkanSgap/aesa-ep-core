"""Space-Time Adaptive Processing (STAP) for sub-arrayed look-down AESA radar."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import fft, fftshift

from .array import subarray_steering_vector
from .config import ArrayConfig, RadarConfig, WaveformConfig
from .processing import _doppler_window
from .waveform import pulse_compress


@dataclass(frozen=True)
class STAPConfig:
    """Post-Doppler Joint-Domain Localized (JDL) STAP parameters."""

    jdl_doppler_bins: int = 3
    diag_load_db: float = 5.0
    censor_top_frac: float = 0.10

    def __post_init__(self) -> None:
        if self.jdl_doppler_bins <= 0 or self.jdl_doppler_bins % 2 == 0:
            raise ValueError("jdl_doppler_bins must be a positive odd integer.")
        if not (0.0 <= self.censor_top_frac < 0.8):
            raise ValueError("censor_top_frac must be in [0, 0.8).")


def brennan_clutter_rank(
    n_az_channels: int,
    n_pulses: int,
    beta: float,
) -> int:
    """Return theoretical Brennan's Rule clutter covariance rank N + beta*(M - 1)."""
    return int(round(n_az_channels + abs(beta) * max(0, n_pulses - 1)))


def space_time_steering_vector(
    cfg: ArrayConfig,
    wf: WaveformConfig,
    T: np.ndarray,
    u: float,
    v: float,
    fd_hz: float,
    n_pulses: int | None = None,
) -> np.ndarray:
    """Return (M*N_sub,) space-time steering vector temporal(M) x spatial(N_sub)."""
    m_st = wf.n_pulses if n_pulses is None else n_pulses
    pulses = np.arange(m_st, dtype=np.float64)
    b_t = np.exp(1j * 2.0 * np.pi * fd_hz * pulses * wf.pri_s)
    a_sub = subarray_steering_vector(cfg, T, u, v)
    return np.kron(b_t, a_sub).astype(np.complex128)


def optimal_stap_sinr_loss(
    radar: RadarConfig,
    T: np.ndarray,
    r_exact: np.ndarray,
    u0: float,
    v0: float,
    fd_grid_hz: np.ndarray,
    n_pulses_st: int,
) -> np.ndarray:
    """Compute theoretical optimal STAP SINR loss (dB) over fd_grid_hz."""
    arr = radar.array
    wf = radar.waveform
    diag_tt = np.diag(np.real(np.sum(T.conj() * T, axis=0))).astype(np.complex128)
    r_noise = radar.rx_noise_power_w * np.kron(np.eye(n_pulses_st, dtype=np.complex128), diag_tt)

    fd_arr = np.asarray(fd_grid_hz, dtype=np.float64)
    loss_db = np.zeros_like(fd_arr)
    for i, fd in enumerate(fd_arr):
        v_st = space_time_steering_vector(arr, wf, T, u0, v0, float(fd), n_pulses=n_pulses_st)
        sinr_opt = float(np.real(np.vdot(v_st, np.linalg.solve(r_exact, v_st))))
        sinr_ref = float(np.real(np.vdot(v_st, np.linalg.solve(r_noise, v_st))))
        loss_db[i] = 10.0 * math.log10(max(sinr_opt, 1e-15) / max(sinr_ref, 1e-15))
    return loss_db


def jdl_stap_rd_map(
    radar: RadarConfig,
    T: np.ndarray,
    cpi_sub: np.ndarray,
    ref_pulse: np.ndarray,
    u0: float,
    v0: float,
    stap_cfg: STAPConfig | None = None,
    doppler_window: str | None = "hann",
    range_window: str | None = "taylor",
) -> tuple[np.ndarray, dict]:
    """Apply Post-Doppler JDL-STAP to (N_sub, N_pulses, N_fast) CPI cube.

    Returns AMF-normalized Range-Doppler map of shape (N_pulses, N_fast) where
    background interference-plus-noise variance is normalized near 1.0 per bin.
    """
    if stap_cfg is None:
        stap_cfg = STAPConfig()

    arr = radar.array
    wf = radar.waveform
    n_sub, n_pulses, n_fast = cpi_sub.shape
    n_valid = max(1, n_fast - len(ref_pulse) + 1)

    pc_sub = pulse_compress(cpi_sub, ref_pulse, window=range_window)
    w_d = _doppler_window(doppler_window, n_pulses)
    rd_sub = fftshift(fft(pc_sub * w_d[None, :, None], axis=1), axes=1)

    a_sub = subarray_steering_vector(arr, T, u0, v0)
    k_d = min(stap_cfg.jdl_doppler_bins, n_pulses)
    if k_d % 2 == 0:
        k_d -= 1
    half = k_d // 2
    offsets = list(range(-half, half + 1))

    fft_w = fft(w_d)
    d_vec = np.array([fft_w[o % n_pulses] for o in offsets], dtype=np.complex128)
    v_jdl = np.kron(d_vec, a_sub).astype(np.complex128)
    jdl_dim = len(v_jdl)

    rd_stap = np.zeros((n_pulses, n_fast), dtype=np.complex128)
    eye_d = np.eye(jdl_dim, dtype=np.complex128)

    for kd in range(n_pulses):
        bins = [(kd + o) % n_pulses for o in offsets]
        y_kd = rd_sub[:, bins, :].transpose(1, 0, 2).reshape(jdl_dim, n_fast)

        y_valid = y_kd[:, :n_valid]
        cell_pow = np.sum(np.abs(y_valid) ** 2, axis=0)
        thresh = np.quantile(cell_pow, 1.0 - stap_cfg.censor_top_frac)
        keep = cell_pow <= thresh
        if int(np.sum(keep)) < max(8, jdl_dim):
            keep = np.ones(n_valid, dtype=bool)
        y_train = y_valid[:, keep]

        r_kd = (y_train @ y_train.conj().T) / float(y_train.shape[1])
        eigs = np.linalg.eigvalsh(r_kd)
        noise_est = max(float(np.median(np.real(eigs[: max(1, len(eigs) // 2)]))), 1e-15)
        trace_avg = float(np.real(np.trace(r_kd))) / float(jdl_dim)
        delta = max(noise_est * (10.0 ** (stap_cfg.diag_load_db / 10.0)), 1e-9 * trace_avg)
        r_dl = r_kd + delta * eye_d

        r_inv_v = np.linalg.solve(r_dl, v_jdl)
        norm_factor = math.sqrt(max(float(np.real(np.vdot(v_jdl, r_inv_v))), 1e-15))
        w_kd = r_inv_v / norm_factor
        rd_stap[kd, :] = w_kd.conj() @ y_kd

    # Input vs output interference floor telemetry
    w_sum_unif = np.ones(n_sub, dtype=np.complex128) / math.sqrt(float(n_sub))
    rd_conv = np.tensordot(w_sum_unif.conj(), rd_sub, axes=(0, 0))
    in_floor = max(float(np.median(np.abs(rd_conv[:, :n_valid]) ** 2)) / math.log(2.0), 1e-15)
    out_floor = max(float(np.median(np.abs(rd_stap[:, :n_valid]) ** 2)) / math.log(2.0), 1e-15)
    in_db = 10.0 * math.log10(in_floor)
    out_db = 10.0 * math.log10(out_floor)

    telemetry = {
        "jdl_dim": jdl_dim,
        "input_clutter_floor_db": in_db,
        "output_noise_floor_db": out_db,
        "clutter_suppression_db": in_db - out_db,
    }
    return rd_stap, telemetry
