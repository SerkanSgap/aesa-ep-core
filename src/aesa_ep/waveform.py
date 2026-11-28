"""Baseband transmit waveform synthesis and matched-filter pulse compression."""

from __future__ import annotations

import math

import numpy as np
from scipy.fft import fft, fftshift, ifft, next_fast_len
from scipy.signal import windows

from .config import WaveformConfig


def _get_window(name: str, length: int) -> np.ndarray:
    if name == "hann":
        return windows.hann(length, sym=False)
    if name == "hamming":
        return windows.hamming(length, sym=False)
    if name == "blackman":
        return windows.blackman(length, sym=False)
    if name == "taylor":
        return windows.taylor(length, nbar=6, sll=55.0, norm=False)
    raise ValueError(f"Unsupported window: {name}")


def generate_pulse(wf: WaveformConfig) -> np.ndarray:
    """Generate unit-energy (||s||_2 == 1.0) complex baseband pulse, shape (N_pulse,)."""
    n_samp = wf.n_pulse_samples
    t = (np.arange(n_samp, dtype=np.float64) - 0.5 * (n_samp - 1)) / wf.fs_hz
    chirp_rate = wf.bandwidth_hz / wf.pulse_width_s
    pulse = np.exp(1j * np.pi * chirp_rate * (t * t))

    if wf.code_type == "subpulse_phase":
        assert wf.subpulse_phases_rad is not None
        phases = np.asarray(wf.subpulse_phases_rad, dtype=np.float64)
        n_sub = len(phases)
        edges = np.linspace(0, n_samp, n_sub + 1, dtype=int)
        for k in range(n_sub):
            pulse[edges[k] : edges[k + 1]] *= np.exp(1j * phases[k])

    pulse /= np.linalg.norm(pulse)
    return pulse.astype(np.complex128)


def pulse_compress(
    rx: np.ndarray,
    ref_pulse: np.ndarray,
    window: str | None = None,
) -> np.ndarray:
    """Linear fast-time matched filter along the last axis of rx.

    Computes corr[..., k] = sum_{m=0}^{L-1} rx[..., k + m] * conj(h[m]),
    so a pulse arriving at sample offset d peaks at index k = d.
    Reference filter h is normalized to unit L2 norm to preserve white noise variance.
    """
    rx_arr = np.asarray(rx, dtype=np.complex128)
    h = np.asarray(ref_pulse, dtype=np.complex128).copy()
    if window is not None:
        h *= _get_window(window, len(h))
    h /= np.linalg.norm(h)

    n_fast = rx_arr.shape[-1]
    n_pulse = len(h)
    n_fft = next_fast_len(n_fast + n_pulse - 1)

    rx_spec = fft(rx_arr, n=n_fft, axis=-1)
    h_spec = fft(h, n=n_fft)
    corr = ifft(rx_spec * np.conj(h_spec), axis=-1)
    return corr[..., :n_fast]


def generate_golay_pair(length: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Construct recursive binary Golay complementary sequences (a, b) in {+1, -1}.

    Requires length = 2^k >= 2. Satisfies exact discrete complementarity:
    R_aa[tau] + R_bb[tau] == 2 * length * delta[tau].
    """
    if length < 2 or (length & (length - 1)) != 0:
        raise ValueError("Golay sequence length must be a power of 2 (>= 2).")
    a = np.array([1.0], dtype=np.float64)
    b = np.array([1.0], dtype=np.float64)
    while len(a) < length:
        a_next = np.concatenate([a, b])
        b_next = np.concatenate([a, -b])
        a, b = a_next, b_next
    return a, b


def prouhet_thue_morse(n_pulses: int) -> np.ndarray:
    """Return binary Prouhet-Thue-Morse pulse schedule of length n_pulses."""
    if n_pulses <= 0:
        raise ValueError("n_pulses must be positive.")
    return np.array([m.bit_count() & 1 for m in range(n_pulses)], dtype=np.int8)


def generate_golay_pulses(
    wf: WaveformConfig,
    n_chips: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Build unit-norm Golay complementary pulse pair (s_a, s_b) of length n_pulse_samples."""
    n_samp = wf.n_pulse_samples
    if n_chips > n_samp:
        raise ValueError("n_chips must not exceed waveform.n_pulse_samples.")
    a, b = generate_golay_pair(n_chips)
    spc = n_samp // n_chips
    s_a = np.zeros(n_samp, dtype=np.complex128)
    s_b = np.zeros(n_samp, dtype=np.complex128)
    for c in range(n_chips):
        s_a[c * spc : (c + 1) * spc] = a[c]
        s_b[c * spc : (c + 1) * spc] = b[c]
    scale = 1.0 / math.sqrt(float(n_chips * spc))
    return s_a * scale, s_b * scale


def compress_golay_cpi(
    cube: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    schedule: np.ndarray,
    doppler_window: str | None = "hann",
) -> np.ndarray:
    """Per-pulse matched filter alternating Golay pulses followed by slow-time FFT.

    cube has shape (..., N_pulses, N_fast).
    """
    arr = np.asarray(cube, dtype=np.complex128)
    n_pulses = arr.shape[-2]
    sched = np.asarray(schedule, dtype=np.int8)
    if len(sched) != n_pulses:
        raise ValueError("schedule length must match N_pulses.")
    pc = np.empty_like(arr)
    idx_a = np.where(sched == 0)[0]
    idx_b = np.where(sched == 1)[0]
    if len(idx_a) > 0:
        pc[..., idx_a, :] = pulse_compress(arr[..., idx_a, :], s_a, window=None)
    if len(idx_b) > 0:
        pc[..., idx_b, :] = pulse_compress(arr[..., idx_b, :], s_b, window=None)
    if doppler_window is not None:
        w_d = _get_window(doppler_window, n_pulses)
        w_d = w_d / np.linalg.norm(w_d)
        pc = pc * w_d[:, None]
    else:
        pc = pc / math.sqrt(float(n_pulses))
    return fftshift(fft(pc, axis=-2), axes=-2)
