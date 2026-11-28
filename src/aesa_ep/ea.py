"""Electronic Attack (EA) baseband I/Q synthesizers and analytical formulas.

Implements four physical threat models at the digital subarray CPI level
(N_sub, N_pulses, N_fast):
    1. Sidelobe barrage noise jammer (rank-1 spatial interference)
    2. Mainlobe Interrupted Sampling Repeater Jamming (ISRJ)
    3. Two-element retrodirective Cross-Eye jamming (Du Plessis wavefront model)
    4. Synchronized and unsynchronized Range-Velocity Gate Pull-Off (RVGPO)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .array import subarray_steering_vector
from .channel import fractional_delay_signal, synthesize_cpi
from .config import RadarConfig, TargetState, WaveformConfig
from .constants import C_LIGHT
from .geometry import azel_to_uv


@dataclass(frozen=True)
class SidelobeJammerConfig:
    """Broadband barrage noise jammer entering through antenna sidelobes."""

    az_rad: float
    el_rad: float
    jnr_elem_db: float


@dataclass(frozen=True)
class ISRJConfig:
    """Mainlobe Interrupted Sampling Repeater Jamming (ISRJ) parameters."""

    host_target_index: int = 0
    jsr_db: float = 15.0
    slice_width_s: float = 1.0e-6
    n_repeats: int = 1
    processing_delay_s: float = 0.0
    doppler_offset_hz: float = 0.0

    def __post_init__(self) -> None:
        if self.host_target_index < 0:
            raise ValueError("host_target_index must be non-negative.")
        if self.slice_width_s <= 0.0:
            raise ValueError("slice_width_s must be positive.")
        if self.n_repeats <= 0:
            raise ValueError("n_repeats must be positive.")
        if self.processing_delay_s < 0.0:
            raise ValueError("processing_delay_s must be non-negative.")


@dataclass(frozen=True)
class CrossEyeConfig:
    """Two-antenna retrodirective Cross-Eye angular deception parameters."""

    host_target_index: int = 0
    jsr_db: float = 30.0
    baseline_m: float = 14.0
    aspect_rad: float = 0.0
    tilt_rad: float = 0.0
    amp_ratio: float = 0.92
    phase_rad: float = math.radians(178.0)
    f_cal_hz: float = 10.0e9
    path_delay_mismatch_s: float = 0.0
    processing_delay_s: float = 0.0

    def __post_init__(self) -> None:
        if self.host_target_index < 0:
            raise ValueError("host_target_index must be non-negative.")
        if self.baseline_m <= 0.0:
            raise ValueError("baseline_m must be positive.")
        if self.amp_ratio < 0.0:
            raise ValueError("amp_ratio must be non-negative.")
        if self.f_cal_hz <= 0.0:
            raise ValueError("f_cal_hz must be positive.")
        if self.processing_delay_s < 0.0:
            raise ValueError("processing_delay_s must be non-negative.")


@dataclass(frozen=True)
class RVGPOConfig:
    """Range-Velocity Gate Pull-Off (RVGPO) deception parameters.

    Note: host.range_m specifies the target range at pulse m=0 of the CPI,
    while t_cpi_start_s indexes the RVGPO pull-off timeline.
    """

    host_target_index: int = 0
    jsr_db: float = 12.0
    dwell_s: float = 0.2
    pulloff_s: float = 0.6
    range_pull_rate_mps: float = 120.0
    range_pull_accel_mps2: float = 80.0
    synchronized: bool = True
    unsync_doppler_offset_hz: float = 0.0

    def __post_init__(self) -> None:
        if self.host_target_index < 0:
            raise ValueError("host_target_index must be non-negative.")
        if self.dwell_s < 0.0 or self.pulloff_s <= 0.0:
            raise ValueError("dwell_s must be >= 0 and pulloff_s > 0.")
        if self.range_pull_rate_mps < 0.0 or self.range_pull_accel_mps2 < 0.0:
            raise ValueError("Causal range pull rate and acceleration must be >= 0.")


@dataclass(frozen=True)
class JammerScenario:
    """Collection of active Electronic Attack emitters for a CPI."""

    sidelobe: tuple[SidelobeJammerConfig, ...] = ()
    isrj: tuple[ISRJConfig, ...] = ()
    crosseye: tuple[CrossEyeConfig, ...] = ()
    rvgpo: tuple[RVGPOConfig, ...] = ()


def crosseye_theoretical_gain(
    amp_ratio: float,
    phase_rad: float,
) -> tuple[float, float]:
    """Return Du Plessis complex Cross-Eye gain (G_real, G_imag).

    For two retrodirective antennas separated by angular half-spacing theta_e:
        G_c = (1 - a * exp(j * phi)) / (1 + a * exp(j * phi))
            = (1 - a^2 - j * 2 * a * sin(phi)) / (1 + a^2 + 2 * a * cos(phi))
    """
    denom = 1.0 + amp_ratio * amp_ratio + 2.0 * amp_ratio * math.cos(phase_rad)
    if abs(denom) < 1e-15:
        return math.inf, math.inf
    g_real = (1.0 - amp_ratio * amp_ratio) / denom
    g_imag = (-2.0 * amp_ratio * math.sin(phase_rad)) / denom
    return g_real, g_imag


def generate_isrj_waveform(
    ref_pulse: np.ndarray,
    wf: WaveformConfig,
    cfg: ISRJConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize interrupted-sampling repeater waveform and listen-slot mask.

    Returns:
        j_wave: complex128 array of shape (len(ref_pulse) + n_repeats*L_s + L_proc,)
        listen_mask: boolean array of shape (len(ref_pulse),) where True marks
            samples during which the jammer is receiving (not transmitting).
    """
    pulse = np.asarray(ref_pulse, dtype=np.complex128)
    n_pulse = len(pulse)
    l_s = max(1, int(round(cfg.slice_width_s * wf.fs_hz)))
    l_proc = int(round(cfg.processing_delay_s * wf.fs_hz))
    l_cycle = (1 + cfg.n_repeats) * l_s

    out_len = n_pulse + cfg.n_repeats * l_s + l_proc
    j_wave = np.zeros(out_len, dtype=np.complex128)
    listen_mask = np.zeros(n_pulse, dtype=bool)

    for start in range(0, n_pulse, l_cycle):
        end = min(start + l_s, n_pulse)
        captured = pulse[start:end]
        listen_mask[start:end] = True
        for r in range(1, cfg.n_repeats + 1):
            tx_start = start + r * l_s + l_proc
            tx_end = tx_start + len(captured)
            j_wave[tx_start:tx_end] += captured

    return j_wave, listen_mask


def _host_amplitude_scale(
    host: TargetState,
    jsr_db: float,
    sigma_n2: float,
    n_pulse_samples: int,
) -> float:
    total_snr_db = host.snr_elem_sample_db + jsr_db
    return math.sqrt((10.0 ** (total_snr_db / 10.0)) * sigma_n2 * float(n_pulse_samples))


def synthesize_sidelobe_jammer(
    radar: RadarConfig,
    cfg: SidelobeJammerConfig,
    T: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize broadband sidelobe noise jammer cube of shape (N_sub, N_pulses, N_fast)."""
    if rng is None:
        rng = np.random.default_rng()

    wf = radar.waveform
    u_j, v_j = azel_to_uv(cfg.az_rad, cfg.el_rad)
    a_sub = subarray_steering_vector(radar.array, T, float(u_j), float(v_j))

    p_j = radar.rx_noise_power_w * (10.0 ** (cfg.jnr_elem_db / 10.0))
    j_sig = math.sqrt(p_j / 2.0) * (
        rng.standard_normal((wf.n_pulses, wf.n_fast))
        + 1j * rng.standard_normal((wf.n_pulses, wf.n_fast))
    )
    return a_sub[:, None, None] * j_sig[None, :, :]


def synthesize_isrj(
    radar: RadarConfig,
    host: TargetState,
    cfg: ISRJConfig,
    T: np.ndarray,
    ref_pulse: np.ndarray,
) -> np.ndarray:
    """Synthesize mainlobe ISRJ jammer cube of shape (N_sub, N_pulses, N_fast)."""
    arr = radar.array
    wf = radar.waveform
    n_sub = arr.n_sub
    n_pulses = wf.n_pulses
    n_fast = wf.n_fast
    wavelength = arr.wavelength_m

    u_t, v_t = azel_to_uv(host.az_rad, host.el_rad)
    a_sub = subarray_steering_vector(arr, T, float(u_t), float(v_t))
    amp_j = _host_amplitude_scale(host, cfg.jsr_db, radar.rx_noise_power_w, len(ref_pulse))
    j_wave, _ = generate_isrj_waveform(ref_pulse, wf, cfg)

    cube = np.zeros((n_sub, n_pulses, n_fast), dtype=np.complex128)
    for m in range(n_pulses):
        t_m = m * wf.pri_s
        r_m = host.range_m - host.vr_mps * t_m - 0.5 * host.ar_mps2 * (t_m * t_m)
        if r_m <= 0.0:
            raise ValueError(f"Host range became non-positive at pulse {m}: {r_m}")
        delay_samp = (2.0 * r_m / C_LIGHT) * wf.fs_hz
        if delay_samp >= n_fast:
            continue
        carrier_phase = np.exp(
            -1j * 4.0 * np.pi * r_m / wavelength
            + 1j * 2.0 * np.pi * cfg.doppler_offset_hz * t_m
        )
        rx_env = fractional_delay_signal(j_wave, delay_samp, n_fast)
        cube[:, m, :] += a_sub[:, None] * (amp_j * carrier_phase * rx_env)[None, :]
    return cube


def synthesize_crosseye(
    radar: RadarConfig,
    host: TargetState,
    cfg: CrossEyeConfig,
    T: np.ndarray,
    ref_pulse: np.ndarray,
) -> np.ndarray:
    """Synthesize two-element retrodirective Cross-Eye cube of shape (N_sub, N_pulses, N_fast)."""
    arr = radar.array
    wf = radar.waveform
    n_sub = arr.n_sub
    n_pulses = wf.n_pulses
    n_fast = wf.n_fast
    wavelength = arr.wavelength_m

    u_t, v_t = azel_to_uv(host.az_rad, host.el_rad)
    d_perp = cfg.baseline_m * math.cos(cfg.aspect_rad)
    theta_e = 0.5 * d_perp / host.range_m
    du = theta_e * math.cos(cfg.tilt_rad)
    dv = theta_e * math.sin(cfg.tilt_rad)

    static_ang = host.az_rate_radps == 0.0 and host.el_rate_radps == 0.0
    a_1_static = subarray_steering_vector(arr, T, float(u_t) - du, float(v_t) - dv) if static_ang else None
    a_2_static = subarray_steering_vector(arr, T, float(u_t) + du, float(v_t) + dv) if static_ang else None

    phi_eff = cfg.phase_rad + 2.0 * np.pi * (arr.f0_hz - cfg.f_cal_hz) * cfg.path_delay_mismatch_s
    ce_gain = cfg.amp_ratio * np.exp(1j * phi_eff)

    amp_j = _host_amplitude_scale(host, cfg.jsr_db, radar.rx_noise_power_w, len(ref_pulse))
    proc_samp = cfg.processing_delay_s * wf.fs_hz

    cube = np.zeros((n_sub, n_pulses, n_fast), dtype=np.complex128)
    for m in range(n_pulses):
        t_m = m * wf.pri_s
        r_m = host.range_m - host.vr_mps * t_m - 0.5 * host.ar_mps2 * (t_m * t_m)
        if r_m <= 0.0:
            raise ValueError(f"Host range became non-positive at pulse {m}: {r_m}")
        delay_samp = (2.0 * r_m / C_LIGHT) * wf.fs_hz + proc_samp
        if delay_samp >= n_fast:
            continue
        if static_ang:
            a_ce = a_2_static + ce_gain * a_1_static
        else:
            u_m, v_m = azel_to_uv(host.az_rad + host.az_rate_radps * t_m, host.el_rad + host.el_rate_radps * t_m)
            a_1 = subarray_steering_vector(arr, T, float(u_m) - du, float(v_m) - dv)
            a_2 = subarray_steering_vector(arr, T, float(u_m) + du, float(v_m) + dv)
            a_ce = a_2 + ce_gain * a_1
        carrier_phase = np.exp(-1j * 4.0 * np.pi * r_m / wavelength)
        rx_env = fractional_delay_signal(ref_pulse, delay_samp, n_fast)
        cube[:, m, :] += a_ce[:, None] * (amp_j * carrier_phase * rx_env)[None, :]
    return cube


def rvgpo_kinematics(cfg: RVGPOConfig, t_s: float) -> tuple[bool, float, float]:
    """Evaluate RVGPO state (active, delta_r_m, delta_vr_mps) at elapsed time t_s."""
    if t_s < 0.0 or t_s >= cfg.dwell_s + cfg.pulloff_s:
        return False, 0.0, 0.0
    if t_s < cfg.dwell_s:
        return True, 0.0, 0.0
    dt = t_s - cfg.dwell_s
    delta_r = cfg.range_pull_rate_mps * dt + 0.5 * cfg.range_pull_accel_mps2 * (dt * dt)
    delta_vr = -(cfg.range_pull_rate_mps + cfg.range_pull_accel_mps2 * dt)
    return True, delta_r, delta_vr


def synthesize_rvgpo(
    radar: RadarConfig,
    host: TargetState,
    cfg: RVGPOConfig,
    T: np.ndarray,
    ref_pulse: np.ndarray,
    t_cpi_start_s: float = 0.0,
) -> np.ndarray:
    """Synthesize RVGPO false-target cube of shape (N_sub, N_pulses, N_fast)."""
    arr = radar.array
    wf = radar.waveform
    n_sub = arr.n_sub
    n_pulses = wf.n_pulses
    n_fast = wf.n_fast
    wavelength = arr.wavelength_m

    u_t, v_t = azel_to_uv(host.az_rad, host.el_rad)
    a_sub = subarray_steering_vector(arr, T, float(u_t), float(v_t))
    amp_j = _host_amplitude_scale(host, cfg.jsr_db, radar.rx_noise_power_w, len(ref_pulse))

    cube = np.zeros((n_sub, n_pulses, n_fast), dtype=np.complex128)
    for m in range(n_pulses):
        t_m_cpi = m * wf.pri_s
        t_m = t_cpi_start_s + t_m_cpi
        active, delta_r, _ = rvgpo_kinematics(cfg, t_m)
        if not active:
            continue

        r_true_m = host.range_m - host.vr_mps * t_m_cpi - 0.5 * host.ar_mps2 * (t_m_cpi * t_m_cpi)
        r_j_m = r_true_m + delta_r
        if r_j_m <= 0.0:
            raise ValueError(f"RVGPO range became non-positive at pulse {m}: {r_j_m}")
        delay_samp = (2.0 * r_j_m / C_LIGHT) * wf.fs_hz
        if delay_samp >= n_fast:
            continue

        if cfg.synchronized:
            carrier_phase = np.exp(-1j * 4.0 * np.pi * r_j_m / wavelength)
        else:
            carrier_phase = np.exp(
                -1j * 4.0 * np.pi * r_true_m / wavelength
                + 1j * 2.0 * np.pi * cfg.unsync_doppler_offset_hz * t_m_cpi
            )
        rx_env = fractional_delay_signal(ref_pulse, delay_samp, n_fast)
        cube[:, m, :] += a_sub[:, None] * (amp_j * carrier_phase * rx_env)[None, :]
    return cube


def _validate_host_index(index: int, n_targets: int, label: str) -> None:
    if index < 0 or index >= n_targets:
        raise IndexError(
            f"{label} host_target_index={index} out of range for {n_targets} targets."
        )


def synthesize_ea_cpi(
    radar: RadarConfig,
    targets: list[TargetState],
    T: np.ndarray,
    ref_pulse: np.ndarray,
    scenario: JammerScenario | None = None,
    t_cpi_start_s: float = 0.0,
    rng: np.random.Generator | None = None,
    include_noise: bool = True,
) -> np.ndarray:
    """Synthesize full subarray CPI cube combining targets, thermal noise, and EA emitters."""
    if rng is None:
        rng = np.random.default_rng()

    cube = synthesize_cpi(
        radar, targets, T, ref_pulse, rng=rng, include_noise=include_noise
    )
    if scenario is None:
        return cube

    n_targets = len(targets)
    for sl_cfg in scenario.sidelobe:
        cube += synthesize_sidelobe_jammer(radar, sl_cfg, T, rng=rng)
    for isrj_cfg in scenario.isrj:
        _validate_host_index(isrj_cfg.host_target_index, n_targets, "ISRJ")
        cube += synthesize_isrj(
            radar, targets[isrj_cfg.host_target_index], isrj_cfg, T, ref_pulse
        )
    for ce_cfg in scenario.crosseye:
        _validate_host_index(ce_cfg.host_target_index, n_targets, "CrossEye")
        cube += synthesize_crosseye(
            radar, targets[ce_cfg.host_target_index], ce_cfg, T, ref_pulse
        )
    for rvgpo_cfg in scenario.rvgpo:
        _validate_host_index(rvgpo_cfg.host_target_index, n_targets, "RVGPO")
        cube += synthesize_rvgpo(
            radar,
            targets[rvgpo_cfg.host_target_index],
            rvgpo_cfg,
            T,
            ref_pulse,
            t_cpi_start_s=t_cpi_start_s,
        )
    return cube
