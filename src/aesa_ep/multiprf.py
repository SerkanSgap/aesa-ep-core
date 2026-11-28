"""Staggered multi-PRF Doppler velocity unfolding (Robust CRT lattice search).

Extends the single-PRF unambiguous velocity horizon (+/-0.5 * lambda * f_PRF)
across coprime integer-sample PRI bursts under coupled sidelobe and ISRJ EA.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np

from .config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from .ea import JammerScenario, synthesize_ea_cpi
from .ep import EPConfig
from .tracker import Detection, extract_detections
from .waveform import generate_pulse


@dataclass(frozen=True)
class StaggeredPRFConfig:
    """Coprime integer-sample PRI schedule for medium-PRF velocity unfolding.

    Default PRIs (100, 90, 80 us at 20 MHz sampling) yield PRFs of
    (10.0, 11.111, 12.5) kHz and exact unambiguous velocity spans of
    (149.90, 166.55, 187.37) m/s at 10.0 GHz, expanding unambiguous velocity
    coverage beyond +/-600 m/s.
    """

    pri_samples: tuple[int, ...] = (2000, 1800, 1600)
    v_max_mps: float = 600.0
    consistency_thresh_mps: float = 6.0
    range_assoc_tol_m: float = 15.0


@dataclass(frozen=True)
class UnfoldedVelocityResult:
    """Result of weighted minimum-variance multi-PRF Doppler unfolding."""

    vr_unfolded_mps: float
    residual_rms_mps: float
    fold_indices: tuple[int, ...]
    consistent: bool
    v_unamb_single_mps: float
    v_unamb_combined_mps: float


def unfold_velocity_multiprf(
    v_meas_mps: Sequence[float],
    prfs_hz: Sequence[float],
    wavelength_m: float,
    v_max_mps: float = 600.0,
    sigma_v_mps: Sequence[float] | None = None,
    consistency_thresh_mps: float = 6.0,
) -> UnfoldedVelocityResult:
    """Resolve wrapped radial velocity measurements across staggered PRFs.

    Solves the wrapped congruence lattice v_meas[i] = v_r - k_i * V_i via an
    exact hypothesis search over anchor PRF fold integers, refining with
    inverse-variance weighting across bursts (Wang & Xia, IEEE TSP 2010).
    """
    n_prf = len(v_meas_mps)
    if n_prf < 2 or len(prfs_hz) != n_prf:
        raise ValueError("Provide at least two matching velocity/PRF pairs.")

    periods = [0.5 * wavelength_m * float(f) for f in prfs_hz]
    sigmas = (
        [max(float(s), 1e-3) for s in sigma_v_mps]
        if sigma_v_mps is not None
        else [1.0] * n_prf
    )
    weights = [1.0 / (s * s) for s in sigmas]
    w_sum = sum(weights)

    v0_meas = float(v_meas_mps[0])
    v0_period = periods[0]
    k0_min = int(math.floor((-abs(v_max_mps) - v0_meas) / v0_period)) - 1
    k0_max = int(math.ceil((abs(v_max_mps) - v0_meas) / v0_period)) + 1

    best_cost = math.inf
    best_vr = v0_meas
    best_rms = math.inf
    best_folds = (0,) * n_prf

    for k0 in range(k0_min, k0_max + 1):
        v_cand = v0_meas + k0 * v0_period
        if abs(v_cand) > abs(v_max_mps) + 0.5 * v0_period:
            continue

        folds: list[int] = [k0]
        unwrapped_vals: list[float] = [v_cand]
        for i in range(1, n_prf):
            vi_period = periods[i]
            vi_meas = float(v_meas_mps[i])
            ki = int(round((v_cand - vi_meas) / vi_period))
            folds.append(ki)
            unwrapped_vals.append(vi_meas + ki * vi_period)

        vr_weighted = sum(w * u for w, u in zip(weights, unwrapped_vals)) / w_sum
        if abs(vr_weighted) > abs(v_max_mps) + 1e-6:
            continue

        diffs = [vr_weighted - u for u in unwrapped_vals]
        cost = sum((d / s) ** 2 for d, s in zip(diffs, sigmas))
        if cost < best_cost:
            best_cost = cost
            best_vr = vr_weighted
            best_rms = math.sqrt(sum(d * d for d in diffs) / float(n_prf))
            best_folds = tuple(folds)

    if math.isinf(best_cost):
        # Fallback if no candidate fell strictly within v_max_mps
        best_vr = v0_meas
        best_rms = 0.0
        best_folds = (0,) * n_prf

    # Approximate combined unambiguous ceiling from coprime ratio of base PRFs
    int_ratio = int(round(max(prfs_hz) / abs(prfs_hz[1] - prfs_hz[0]))) if abs(prfs_hz[1] - prfs_hz[0]) > 1e-3 else 1
    combined_half = 0.5 * periods[0] * max(1, int_ratio)

    return UnfoldedVelocityResult(
        vr_unfolded_mps=float(best_vr),
        residual_rms_mps=float(best_rms),
        fold_indices=best_folds,
        consistent=bool(best_rms <= consistency_thresh_mps),
        v_unamb_single_mps=float(0.5 * periods[0]),
        v_unamb_combined_mps=float(combined_half),
    )


def _advance_targets(targets: Sequence[TargetState], dt_s: float) -> list[TargetState]:
    """Propagate target truth deterministically from t_0 to t_0 + dt_s."""
    return [
        replace(
            t,
            range_m=t.range_m - t.vr_mps * dt_s - 0.5 * t.ar_mps2 * (dt_s * dt_s),
            vr_mps=t.vr_mps + t.ar_mps2 * dt_s,
            az_rad=t.az_rad + t.az_rate_radps * dt_s,
            el_rad=t.el_rad + t.el_rate_radps * dt_s,
        )
        for t in targets
    ]


def _select_range_detection(
    dets: list[Detection],
    anchor_range_m: float,
    tol_m: float,
) -> Detection | None:
    cands = [d for d in dets if abs(d.range_m - anchor_range_m) <= tol_m]
    if not cands:
        return None
    # Prefer detections within 6 m of anchor; break ties by leading edge (shorter range) against RVGPO.
    cands.sort(key=lambda d: (abs(d.range_m - anchor_range_m) > 6.0, d.range_m, -d.snr_db))
    return cands[0]


def run_staggered_prf_dwell(
    arr: ArrayConfig,
    base_wf: WaveformConfig,
    targets: Sequence[TargetState],
    T: np.ndarray,
    prf_cfg: StaggeredPRFConfig | None = None,
    scenario: JammerScenario | None = None,
    ep_cfg: EPConfig | None = None,
    enable_ep: bool = True,
    t_start_s: float = 0.0,
    expected_range_m: float | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Execute sequential staggered-PRF CPIs, run EP per burst, and unfold v_r."""
    if prf_cfg is None:
        prf_cfg = StaggeredPRFConfig()
    if ep_cfg is None:
        ep_cfg = EPConfig()
    if rng is None:
        rng = np.random.default_rng(0)

    prfs_hz: list[float] = []
    burst_dets: list[list[Detection]] = []
    dt_elapsed = 0.0
    burst_mid_times: list[float] = []

    for n_samp_pri in prf_cfg.pri_samples:
        pri_s = float(n_samp_pri) / base_wf.fs_hz
        wf_b = WaveformConfig(
            bandwidth_hz=base_wf.bandwidth_hz,
            pulse_width_s=base_wf.pulse_width_s,
            fs_hz=base_wf.fs_hz,
            pri_s=pri_s,
            n_pulses=base_wf.n_pulses,
            code_type=base_wf.code_type,
            subpulse_phases_rad=base_wf.subpulse_phases_rad,
        )
        pulse_b = generate_pulse(wf_b)
        radar_b = RadarConfig(array=arr, waveform=wf_b)
        tgts_b = _advance_targets(targets, dt_elapsed)
        if scenario is not None:
            cpi_b = synthesize_ea_cpi(
                radar_b,
                tgts_b,
                T,
                pulse_b,
                scenario=scenario,
                t_cpi_start_s=t_start_s + dt_elapsed,
                rng=rng,
            )
        else:
            from .channel import synthesize_cpi

            cpi_b = synthesize_cpi(radar_b, tgts_b, T, pulse_b, rng=rng)

        dets_b, _ = extract_detections(
            radar_b, T, cpi_b, pulse_b, ep_cfg=ep_cfg, enable_ep=enable_ep
        )
        burst_dets.append(dets_b)
        prfs_hz.append(wf_b.prf_hz)
        burst_mid_times.append(dt_elapsed + 0.5 * wf_b.cpi_duration_s)
        dt_elapsed += wf_b.cpi_duration_s

    if any(not d for d in burst_dets):
        return {
            "detected": False,
            "unfold": None,
            "burst_detections": burst_dets,
            "associated": [],
            "prfs_hz": prfs_hz,
        }

    anchor_ref = expected_range_m if expected_range_m is not None else targets[0].range_m
    assoc: list[Detection] = []
    for dets_b in burst_dets:
        pick = _select_range_detection(dets_b, anchor_ref, prf_cfg.range_assoc_tol_m)
        if pick is None:
            return {
                "detected": False,
                "unfold": None,
                "burst_detections": burst_dets,
                "associated": assoc,
                "prfs_hz": prfs_hz,
            }
        assoc.append(pick)
        anchor_ref = pick.range_m

    sigmas_v = [0.5 * arr.wavelength_m * f / float(base_wf.n_pulses) for f in prfs_hz]
    unfold = unfold_velocity_multiprf(
        [d.vr_mps for d in assoc],
        prfs_hz,
        arr.wavelength_m,
        v_max_mps=prf_cfg.v_max_mps,
        sigma_v_mps=sigmas_v,
        consistency_thresh_mps=prf_cfg.consistency_thresh_mps,
    )
    return {
        "detected": True,
        "unfold": unfold,
        "burst_detections": burst_dets,
        "associated": assoc,
        "prfs_hz": prfs_hz,
        "range_mean_m": float(np.mean([d.range_m for d in assoc])),
        "u_mean": float(np.mean([d.u for d in assoc])),
        "v_mean": float(np.mean([d.v for d in assoc])),
        "single_prf_vr_mps": float(assoc[0].vr_mps),
    }


def keystone_compensate(
    cube: np.ndarray,
    f0_hz: float,
    fs_hz: float,
    fold_k: int = 0,
) -> np.ndarray:
    """Apply exact Keystone slow-time rescaling to remove linear range cell migration.

    Implements Perry-DiPietro-Fante (IEEE TAES 1999) frequency-axis slow-time
    rescaling along axis -2 (M pulses) across fast-time axis -1 (N_fast bins).
    Optional fold_k pre-unwraps ambiguous carrier Doppler cycles before rescaling.
    """
    arr = np.asarray(cube, dtype=np.complex128)
    m_pulses = arr.shape[-2]
    n_fast = arr.shape[-1]

    s_f = np.fft.fft(arr, axis=-1)
    f_bb = np.fft.fftfreq(n_fast, d=1.0 / float(fs_hz))
    alpha = (float(f0_hz) + f_bb) / float(f0_hz)

    m_c = np.arange(m_pulses, dtype=np.float64) - 0.5 * (m_pulses - 1)
    if fold_k != 0:
        de_alias = np.exp(-1j * 2.0 * np.pi * float(fold_k) * m_c[:, None] * (f_bb[None, :] / float(f0_hz)))
        s_f = s_f * de_alias

    k_f = np.fft.fftfreq(m_pulses) * float(m_pulses)
    # Centered DFT along slow-time: F_k[..., k, q] = sum_m s_f[..., m, q] * exp(-j 2*pi * k_f[k] * m_c[m] / M)
    fwd = np.exp(-1j * 2.0 * np.pi * (k_f[:, None] * m_c[None, :]) / float(m_pulses))
    f_k = np.einsum("km,...mq->...kq", fwd, s_f)

    # Rescaled slow-time evaluation at tau_m(q) = m_c / alpha[q] (O(M * N_fast) memory per pulse)
    s_key = np.empty_like(f_k)
    base_scale = (2.0 * np.pi / float(m_pulses)) * (k_f[:, None] / alpha[None, :])
    for m_idx in range(m_pulses):
        inv_m = np.exp(1j * m_c[m_idx] * base_scale) / float(m_pulses)
        s_key[..., m_idx, :] = np.einsum("kq,...kq->...q", inv_m, f_k)
    return np.fft.ifft(s_key, axis=-1)
