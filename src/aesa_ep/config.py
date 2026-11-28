"""Configuration dataclasses for sub-arrayed X-band AESA radar simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .constants import C_LIGHT, K_BOLTZMANN, T0_REF


def thermal_noise_power_w(
    bandwidth_hz: float,
    noise_figure_db: float = 4.0,
    temp_k: float = T0_REF,
) -> float:
    """Compute receiver thermal noise power k * T * B * F in Watts."""
    nf_linear = 10.0 ** (noise_figure_db / 10.0)
    return K_BOLTZMANN * temp_k * bandwidth_hz * nf_linear


@dataclass(frozen=True)
class ArrayConfig:
    """Planar URA geometry partitioned into non-overlapping digital subarrays.

    Coordinates are in meters in the aperture x-y plane; boresight is +z.
    """

    nx: int = 16
    ny: int = 16
    sub_nx: int = 4
    sub_ny: int = 4
    f0_hz: float = 10.0e9
    spacing_lambda: float = 0.5
    phase_bits: int | None = 6
    taper: str = "uniform"
    taylor_nbar: int = 4
    taylor_sll_db: float = 30.0

    def __post_init__(self) -> None:
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("Element counts nx, ny must be positive.")
        if self.sub_nx <= 0 or self.sub_ny <= 0:
            raise ValueError("Subarray counts sub_nx, sub_ny must be positive.")
        if self.nx % self.sub_nx != 0 or self.ny % self.sub_ny != 0:
            raise ValueError("nx and ny must be divisible by sub_nx and sub_ny.")
        if self.f0_hz <= 0.0 or self.spacing_lambda <= 0.0:
            raise ValueError("f0_hz and spacing_lambda must be positive.")
        if self.phase_bits is not None and self.phase_bits <= 0:
            raise ValueError("phase_bits must be positive or None.")
        if self.taper not in ("uniform", "taylor"):
            raise ValueError(f"Unsupported taper: {self.taper}")

    @property
    def wavelength_m(self) -> float:
        return C_LIGHT / self.f0_hz

    @property
    def k0(self) -> float:
        return 2.0 * math.pi / self.wavelength_m

    @property
    def dx_m(self) -> float:
        return self.spacing_lambda * self.wavelength_m

    @property
    def dy_m(self) -> float:
        return self.spacing_lambda * self.wavelength_m

    @property
    def n_elem(self) -> int:
        return self.nx * self.ny

    @property
    def n_sub(self) -> int:
        return self.sub_nx * self.sub_ny

    @property
    def sub_elem_nx(self) -> int:
        return self.nx // self.sub_nx

    @property
    def sub_elem_ny(self) -> int:
        return self.ny // self.sub_ny


@dataclass(frozen=True)
class WaveformConfig:
    """Baseband pulse and Coherent Processing Interval (CPI) parameters."""

    bandwidth_hz: float = 10.0e6
    pulse_width_s: float = 10.0e-6
    fs_hz: float = 20.0e6
    pri_s: float = 100.0e-6
    n_pulses: int = 64
    code_type: str = "lfm"
    subpulse_phases_rad: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.bandwidth_hz <= 0.0 or self.pulse_width_s <= 0.0:
            raise ValueError("bandwidth_hz and pulse_width_s must be positive.")
        if self.fs_hz < self.bandwidth_hz:
            raise ValueError("fs_hz must be >= bandwidth_hz to avoid aliasing.")
        if self.pri_s <= self.pulse_width_s:
            raise ValueError("pri_s must exceed pulse_width_s.")
        if self.n_pulses <= 0:
            raise ValueError("n_pulses must be positive.")
        if self.code_type not in ("lfm", "subpulse_phase"):
            raise ValueError(f"Unsupported code_type: {self.code_type}")
        if self.code_type == "subpulse_phase" and not self.subpulse_phases_rad:
            raise ValueError("subpulse_phases_rad must be provided for subpulse_phase code.")

    @property
    def prf_hz(self) -> float:
        return 1.0 / self.pri_s

    @property
    def bt_product(self) -> float:
        return self.bandwidth_hz * self.pulse_width_s

    @property
    def n_pulse_samples(self) -> int:
        return int(round(self.pulse_width_s * self.fs_hz))

    @property
    def n_fast(self) -> int:
        return int(round(self.pri_s * self.fs_hz))

    @property
    def range_res_m(self) -> float:
        return C_LIGHT / (2.0 * self.bandwidth_hz)

    @property
    def unambiguous_range_m(self) -> float:
        return C_LIGHT * self.pri_s / 2.0

    @property
    def cpi_duration_s(self) -> float:
        return self.n_pulses * self.pri_s


@dataclass(frozen=True)
class RadarConfig:
    """Combined radar system, steering, and receiver noise configuration."""

    array: ArrayConfig = field(default_factory=ArrayConfig)
    waveform: WaveformConfig = field(default_factory=WaveformConfig)
    steer_az_rad: float = 0.0
    steer_el_rad: float = 0.0
    noise_figure_db: float = 4.0
    system_loss_db: float = 3.0
    rx_noise_power_w: float = 1.0

    def __post_init__(self) -> None:
        if self.rx_noise_power_w <= 0.0:
            raise ValueError("rx_noise_power_w must be positive.")


@dataclass(frozen=True)
class TargetState:
    """Point target kinematic state and calibrated input SNR.

    Sign convention:
        vr_mps > 0 denotes closing/approaching target (positive Doppler shift).
        snr_elem_sample_db is the per-element, per-fast-time-sample SNR inside the
        transmitted pulse duration prior to pulse compression, Doppler integration,
        and array beamforming gain.
    """

    range_m: float
    vr_mps: float
    az_rad: float
    el_rad: float
    snr_elem_sample_db: float
    swerling_model: int = 0
    ar_mps2: float = 0.0
    az_rate_radps: float = 0.0
    el_rate_radps: float = 0.0

    def __post_init__(self) -> None:
        if self.range_m <= 0.0:
            raise ValueError("range_m must be positive.")
        if self.swerling_model not in (0, 1, 2):
            raise ValueError("swerling_model must be 0 (constant), 1 (Swerling I), or 2 (Swerling II).")
