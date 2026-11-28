"""Analytical real-FLOP complexity model for deterministic aesa-ep-core stages."""

from __future__ import annotations

import math
from typing import Any

from scipy.fft import next_fast_len

from .config import RadarConfig
from .ep import EPConfig
from .stap import STAPConfig


def _cfft_flops(n: int) -> float:
    return 5.0 * float(n) * math.log2(max(float(n), 2.0))


def estimate_cpi_flops(
    radar: RadarConfig,
    ep_cfg: EPConfig | None = None,
    stap_cfg: STAPConfig | None = None,
    n_isrj_bins: int = 2,
    n_detections: int = 2,
    rmb_decimated_snapshots: int | None = None,
    lazy_peak_monopulse: bool = False,
    integral_cfar: bool = False,
) -> dict[str, Any]:
    """Estimate real FLOPs, MFLOPs, and required GFLOP/s over one CPI.

    Counts standard complex arithmetic: 6 FLOPs per complex multiply, 2 FLOPs per
    complex add (8 FLOPs per complex MAC), and 5*N*log2(N) per length-N FFT.
    """
    if ep_cfg is None:
        ep_cfg = EPConfig()
    if stap_cfg is None:
        stap_cfg = STAPConfig()

    n_sub = radar.array.n_sub
    m_pulses = radar.waveform.n_pulses
    n_fast = radar.waveform.n_fast
    n_pulse = radar.waveform.n_pulse_samples
    n_valid = max(1, n_fast - n_pulse + 1)
    n_fft = next_fast_len(n_fast + n_pulse - 1)
    t_cpi = radar.waveform.cpi_duration_s

    # 1. Censored SCM + Eigen + Derivative-Constrained LCMV + P_perp
    k_keep = (
        rmb_decimated_snapshots
        if rmb_decimated_snapshots is not None
        else max(1, int(round((1.0 - ep_cfg.censor_top_frac) * m_pulses * n_fast)))
    )
    f_pow = 3.0 * n_sub * m_pulses * n_fast
    f_scm = 8.0 * (n_sub**2) * k_keep
    f_lcmv_mat = 24.0 * (n_sub**3) + 8.0 * 9.0 * n_sub
    flops_lcmv = f_pow + f_scm + f_lcmv_mat

    # 2. Monopulse Beamforming + 2D Doppler & Pulse Compression
    if lazy_peak_monopulse:
        f_beam = 8.0 * n_sub * m_pulses * n_fast
        f_dopp = n_fast * _cfft_flops(m_pulses)
        f_pc = m_pulses * (2.0 * _cfft_flops(n_fft) + 6.0 * n_fft)
        f_lazy = max(1, n_detections) * (
            8.0 * n_sub * m_pulses * n_pulse + 8.0 * n_sub * m_pulses + 3.0 * 8.0 * n_sub
        )
        flops_rd = f_beam + f_dopp + f_pc + f_lazy
    else:
        n_cubes = 3 + n_sub
        f_beam = 3.0 * 8.0 * n_sub * m_pulses * n_fast
        f_dopp = n_cubes * n_fast * _cfft_flops(m_pulses)
        f_pc = n_cubes * m_pulses * (2.0 * _cfft_flops(n_fft) + 6.0 * n_fft)
        flops_rd = f_beam + f_dopp + f_pc

    # 3. Blind Pulse-Support ISRJ + Fractional Masked OMP (n_isrj_bins active, 3 peaks, ~14 Brent evals)
    f_cand = 25.0 * m_pulses * n_fast
    f_omp_eval = 2.0 * _cfft_flops(n_fft) + 20.0 * n_fft
    f_bin = 15.0 * n_fast + ep_cfg.isrj_omp_max_peaks * (14.0 * f_omp_eval + _cfft_flops(n_fft))
    flops_isrj = f_cand + max(0, n_isrj_bins) * f_bin

    # 4. 2D CA-CFAR + Sub-bin Interpolation + P_perp Wavefront + 4-State Kalman Tracker
    f_cfar = (12.0 if integral_cfar else 42.0) * m_pulses * n_fast
    f_ce = max(1, n_detections) * (16.0 * (n_sub**2) + 12.0 * n_sub)
    f_trk = 2500.0
    flops_det_trk = f_cfar + f_ce + f_trk

    # 5. Post-Doppler 3x16 (48-DOF) AMF JDL-STAP over all M Doppler bins
    d_jdl = stap_cfg.jdl_doppler_bins * n_sub
    k_train_stap = max(8, int(round((1.0 - stap_cfg.censor_top_frac) * n_valid)))
    f_stap_bin = 8.0 * (d_jdl**2) * k_train_stap + 6.0 * (d_jdl**3) + 8.0 * d_jdl * n_fast
    flops_stap = m_pulses * f_stap_bin

    stages = {
        "lcmv_censored": flops_lcmv,
        "monopulse_2d_rd": flops_rd,
        "isrj_masked_omp": flops_isrj,
        "cfar_crosseye_tracker": flops_det_trk,
        "ep_total_no_stap": flops_lcmv + flops_rd + flops_isrj + flops_det_trk,
        "jdl_stap_48dof": flops_stap,
        "ep_plus_jdl_stap": flops_lcmv + flops_rd + flops_isrj + flops_det_trk + flops_stap,
    }
    return {
        "cpi_duration_ms": round(t_cpi * 1e3, 3),
        "n_sub": n_sub,
        "n_pulses": m_pulses,
        "n_fast": n_fast,
        "n_fft_pc": n_fft,
        "k_keep_scm": k_keep,
        "jdl_dof": d_jdl,
        "stages": {
            k: {
                "mflops": round(v / 1e6, 3),
                "gflops_per_s": round((v / t_cpi) / 1e9, 3),
            }
            for k, v in stages.items()
        },
    }
