"""Deterministic Electronic Protection (EP / ECCM) processing layers.

Layer 1: Spatial adaptive monopulse via censored-training LCMV beamforming.
Layer 2: Blind mainlobe ISRJ mitigation via listen-slot extraction and masked OMP.
Layer 3: Cross-Eye angular deception detection via quadrature monopulse and
         subarray plane-wavefront residual analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import fft, fftshift
from scipy.ndimage import binary_closing, binary_dilation, median_filter
from scipy.optimize import minimize_scalar

from .array import subarray_steering_vector
from .channel import fractional_delay_signal
from .config import ArrayConfig
from .processing import _doppler_window
from .waveform import pulse_compress


DEFAULT_SUBPULSE_PHASES_RAD: tuple[float, ...] = (
    4.4133,
    0.8140,
    5.1210,
    0.7388,
    3.2424,
    0.2213,
    3.4562,
    5.3195,
    0.5303,
    1.7232,
    4.8047,
    3.8208,
    1.9654,
    3.9515,
    2.8570,
    5.4183,
)


@dataclass(frozen=True)
class EPConfig:
    """Configuration thresholds and closed-loop agility parameters for EP."""

    diag_load_db: float = 5.0
    censor_top_frac: float = 0.15
    isrj_power_ratio_thresh: float = 3.5
    isrj_omp_max_peaks: int = 3
    isrj_omp_snr_thresh_db: float = 12.0
    crosseye_im_thresh: float = 0.025
    crosseye_wf_residual_thresh: float = 0.05
    freq_hop_hz: float = 250.0e6
    subpulse_phases_rad: tuple[float, ...] = DEFAULT_SUBPULSE_PHASES_RAD
    rmb_max_snapshots: int | None = None


@dataclass(frozen=True)
class SpatialEPResult:
    """Output of adaptive LCMV spatial monopulse weight synthesis."""

    w_sum: np.ndarray
    w_daz: np.ndarray
    w_del: np.ndarray
    cov: np.ndarray
    noise_floor_est: float
    jammer_present: bool
    max_eig_ratio_db: float


@dataclass(frozen=True)
class ISRJEPResult:
    """Output of single-Doppler-bin blind ISRJ detection and reconstruction."""

    rd_line_clean: np.ndarray
    clean_mask: np.ndarray
    isrj_detected: bool
    power_ratio: float
    extracted_bins: tuple[int, ...]


@dataclass(frozen=True)
class CrossEyeEPResult:
    """Output of quadrature monopulse and wavefront-curvature anomaly checks."""

    detected: bool
    im_metric: float
    wf_residual: float
    quadrature_flag: bool
    wavefront_flag: bool


def estimate_interference_covariance(
    cpi_sub: np.ndarray,
    censor_top_frac: float = 0.15,
    max_snapshots: int | None = None,
) -> np.ndarray:
    """Estimate subarray interference-plus-noise covariance excluding strong echoes.

    cpi_sub has shape (N_sub, N_pulses, N_fast). Fast-time cells in the top
    censor_top_frac by instantaneous power are excluded so mainlobe targets and
    DRFM pulse returns do not cause mainbeam self-nulling. Optional max_snapshots
    applies uniform stride RMB decimation over clean snapshots.
    """
    if not (0.0 <= censor_top_frac < 0.9):
        raise ValueError("censor_top_frac must be in [0, 0.9).")
    p_fast = np.mean(cpi_sub.real * cpi_sub.real + cpi_sub.imag * cpi_sub.imag, axis=(0, 1))
    thresh = np.quantile(p_fast, 1.0 - censor_top_frac)
    keep = p_fast <= thresh
    if not np.any(keep):
        keep = np.ones_like(p_fast, dtype=bool)
    x = cpi_sub[:, :, keep].reshape(cpi_sub.shape[0], -1)
    if max_snapshots is not None and x.shape[1] > max_snapshots:
        idx = np.linspace(0, x.shape[1] - 1, max_snapshots, dtype=int)
        x = x[:, idx]
    return (x @ x.conj().T) / float(x.shape[1])


def lcmv_monopulse_weights(
    cfg: ArrayConfig,
    T: np.ndarray,
    u0: float,
    v0: float,
    cov: np.ndarray,
    diag_load_db: float = 5.0,
    du: float = 1e-4,
) -> SpatialEPResult:
    """Synthesize unit-norm LCMV sum and difference weights at (u0, v0).

    Enforces three linear constraints: unity boresight gain at (u0, v0) and
    unit slope constraints along u and v derivatives so adaptive sidelobe
    nulling preserves monopulse linearity.
    """
    eigs = np.linalg.eigvalsh(cov)
    half = max(1, len(eigs) // 2)
    noise_est = max(float(np.median(np.real(eigs[:half]))), 1e-15)
    max_eig_ratio_db = 10.0 * math.log10(max(float(np.real(eigs[-1])), 1e-15) / noise_est)

    a0 = subarray_steering_vector(cfg, T, u0, v0)
    da_u = (
        subarray_steering_vector(cfg, T, u0 + du, v0)
        - subarray_steering_vector(cfg, T, u0 - du, v0)
    ) / (2.0 * du)
    da_v = (
        subarray_steering_vector(cfg, T, u0, v0 + du)
        - subarray_steering_vector(cfg, T, u0, v0 - du)
    ) / (2.0 * du)
    C = np.column_stack([a0, da_u, da_v])

    trace_avg = float(np.real(np.trace(cov))) / float(cfg.n_sub)
    delta = max(noise_est * (10.0 ** (diag_load_db / 10.0)), 1e-9 * trace_avg)
    R_dl = cov + delta * np.eye(cfg.n_sub, dtype=np.complex128)

    r_inv_c = np.linalg.solve(R_dl, C)
    W = r_inv_c @ np.linalg.inv(C.conj().T @ r_inv_c)

    w_sum = W[:, 0] / np.linalg.norm(W[:, 0])
    # Multiply derivative constraint weights by -1j to match M = (-1j * Delta) / Sigma.
    w_daz = (-1j * W[:, 1]) / np.linalg.norm(W[:, 1])
    w_del = (-1j * W[:, 2]) / np.linalg.norm(W[:, 2])

    return SpatialEPResult(
        w_sum=w_sum.astype(np.complex128),
        w_daz=w_daz.astype(np.complex128),
        w_del=w_del.astype(np.complex128),
        cov=cov,
        noise_floor_est=noise_est,
        jammer_present=(max_eig_ratio_db > 6.0),
        max_eig_ratio_db=max_eig_ratio_db,
    )


def design_mismatched_filter(
    ref_pulse: np.ndarray,
    clean_mask_pulse: np.ndarray,
    reg: float = 1e-3,
) -> np.ndarray:
    """Design unit-norm LS mismatched filter minimizing masked range ISL.

    Solves (A_side^T A_side^* + reg * I) w = alpha * g subject to w^H g = 1 where
    g = ref_pulse * clean_mask_pulse and A_side contains shifted rows of g for
    sidelobe lags |tau| >= 2. Returns w of shape (len(ref_pulse),).
    """
    h = np.asarray(ref_pulse, dtype=np.complex128)
    m = np.asarray(clean_mask_pulse, dtype=bool)
    if h.shape != m.shape:
        raise ValueError("ref_pulse and clean_mask_pulse must have identical shapes.")
    g = h * m
    n = len(g)
    g_norm2 = float(np.real(np.vdot(g, g)))
    if g_norm2 < 1e-15:
        raise ValueError("clean_mask_pulse zeros out the entire reference pulse.")

    rows: list[np.ndarray] = []
    for lag in range(-(n - 1), n):
        if abs(lag) <= 1:
            continue
        row = np.zeros(n, dtype=np.complex128)
        if lag < 0:
            row[-lag:] = g[: n + lag]
        else:
            row[: n - lag] = g[lag:]
        rows.append(row)
    A = np.vstack(rows)
    R = A.T @ A.conj() + (reg * g_norm2) * np.eye(n, dtype=np.complex128)
    w = np.linalg.solve(R, g)
    w /= np.linalg.norm(w)
    return w.astype(np.complex128)


def _median_clean_run_length(clean_win: np.ndarray, fallback: int) -> int:
    padded = np.concatenate(([False], clean_win, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]
    lengths = [int(e - s) for s, e in zip(starts, ends) if (e - s) >= 3]
    return int(np.median(lengths)) if lengths else fallback


def detect_and_mitigate_isrj_slice(
    y_fd: np.ndarray,
    ref_pulse: np.ndarray,
    power_ratio_thresh: float = 3.5,
    max_peaks: int = 3,
    snr_thresh_db: float = 12.0,
    fallback_range_window: str | None = "taylor",
) -> ISRJEPResult:
    """Detect and mitigate mainlobe ISRJ blindly on a single Doppler bin vector.

    Locates the maximum-energy pulse support window, checks intra-pulse
    listen/retransmit contrast, applies adaptive morphological blanking,
    and reconstructs true targets via masked fractional OMP.
    """
    y = np.asarray(y_fd, dtype=np.complex128)
    h = np.asarray(ref_pulse, dtype=np.complex128)
    n_fast = len(y)
    n_pulse = len(h)

    def _no_isrj(ratio: float = 1.0) -> ISRJEPResult:
        return ISRJEPResult(
            rd_line_clean=pulse_compress(y, h, window=fallback_range_window),
            clean_mask=np.ones(n_fast, dtype=bool),
            isrj_detected=False,
            power_ratio=ratio,
            extracted_bins=(),
        )

    if n_fast < n_pulse:
        return _no_isrj()

    p_raw = np.abs(y) ** 2
    noise_est = max(float(np.median(p_raw)) / math.log(2.0), 1e-15)
    p_smooth = median_filter(p_raw, size=3)

    win_e = np.convolve(p_smooth, np.ones(n_pulse, dtype=np.float64), mode="valid")
    k0 = int(np.argmax(win_e))
    p_win = p_smooth[k0 : k0 + n_pulse]
    if float(np.max(p_win)) < 15.0 * noise_est:
        return _no_isrj()

    p_clean_ref = float(np.quantile(p_win, 0.12))
    p_high = float(np.quantile(p_win, 0.85))
    power_ratio = p_high / max(p_clean_ref, 1e-15)
    if power_ratio < power_ratio_thresh:
        return _no_isrj(power_ratio)

    thresh = max(6.0 * noise_est, min(2.4 * p_clean_ref, 0.6 * math.sqrt(p_clean_ref * p_high)))
    jammer_mask = p_smooth > thresh
    if power_ratio < 10.0:
        # Close short RF-beating dips inside retransmit slices without bridging listen slots.
        jammer_mask = binary_closing(jammer_mask, structure=np.ones(7, dtype=bool))

    w_clean = _median_clean_run_length(~jammer_mask[k0 : k0 + n_pulse], fallback=max(3, n_pulse // 10))
    if power_ratio < 10.0:
        dilate_iters = min(4, max(2, w_clean // 5))
    else:
        dilate_iters = min(2, max(1, w_clean // 5))

    jammer_mask = binary_dilation(jammer_mask, iterations=dilate_iters)
    clean_mask = ~jammer_mask
    if float(np.mean(clean_mask)) < 0.05:
        return _no_isrj(power_ratio)

    h_pow = (np.abs(h) ** 2).astype(np.complex128)
    e_mask = np.real(pulse_compress(clean_mask.astype(np.complex128), h_pow))
    valid_bins = (e_mask > 0.08) & (np.arange(n_fast) <= n_fast - n_pulse)
    if not np.any(valid_bins):
        return _no_isrj()

    y_res = y * clean_mask
    extracted: list[tuple[int, complex]] = []
    primary_stat: float | None = None
    for _ in range(max_peaks):
        corr = pulse_compress(y_res, h)
        stat = np.where(valid_bins, (np.abs(corr) ** 2) / np.maximum(e_mask, 1e-12), 0.0)
        k_star = int(np.argmax(stat))
        if not valid_bins[k_star]:
            break
        peak_snr_db = 10.0 * math.log10(max(float(stat[k_star]), 1e-15) / noise_est)
        if peak_snr_db < snr_thresh_db:
            break
        # Reject masked-aperture grating lobes more than 20 dB below primary peak.
        if primary_stat is not None and stat[k_star] < 0.01 * primary_stat:
            break
        if primary_stat is None:
            primary_stat = float(stat[k_star])

        def _neg_masked_corr(delta: float, k0: int = k_star) -> float:
            h_s = fractional_delay_signal(h, float(k0) + delta, n_fast) * clean_mask
            denom = float(np.real(np.vdot(h_s, h_s)))
            if denom < 1e-12:
                return 0.0
            return -(abs(np.vdot(h_s, y_res)) ** 2) / denom

        opt = minimize_scalar(_neg_masked_corr, bounds=(-0.6, 0.6), method="bounded")
        delta_k = float(opt.x)

        h_shift = fractional_delay_signal(h, float(k_star) + delta_k, n_fast)
        h_masked = h_shift * clean_mask
        denom_e = max(float(np.real(np.vdot(h_masked, h_masked))), 1e-12)
        alpha_hat = complex(np.vdot(h_masked, y_res) / denom_e)
        extracted.append((k_star, alpha_hat))
        y_res -= alpha_hat * h_masked
        valid_bins[max(0, k_star - 2) : min(n_fast, k_star + 3)] = False

    if not extracted:
        return _no_isrj()

    # Keep residual noise floor while suppressing unextracted grating lobes below 20 dB of primary.
    rd_clean = pulse_compress(y_res, h, window=fallback_range_window)
    for k_star, alpha_hat in extracted:
        rd_clean[k_star] += alpha_hat

    return ISRJEPResult(
        rd_line_clean=rd_clean,
        clean_mask=clean_mask,
        isrj_detected=True,
        power_ratio=power_ratio,
        extracted_bins=tuple(k for k, _ in extracted),
    )


def apply_isrj_ep(
    sum_cube: np.ndarray,
    ref_pulse: np.ndarray,
    doppler_window: str | None = "hann",
    range_window: str | None = "taylor",
    cfg: EPConfig | None = None,
) -> tuple[np.ndarray, dict[int, ISRJEPResult]]:
    """Apply slow-time Doppler FFT then blind per-bin ISRJ mitigation.

    Returns (rd_sum_clean, reports_by_doppler_bin).
    """
    if cfg is None:
        cfg = EPConfig()
    w_d = _doppler_window(doppler_window, sum_cube.shape[0])
    doppler_fast = fftshift(fft(sum_cube * w_d[:, None], axis=0), axes=0)
    rd_clean = pulse_compress(doppler_fast, ref_pulse, window=range_window)

    row_max_pow = np.max(np.abs(rd_clean) ** 2, axis=1)
    med_pow = max(float(np.median(row_max_pow)), 1e-15)
    cand_bins = np.where(row_max_pow > 20.0 * med_pow)[0]

    reports: dict[int, ISRJEPResult] = {}
    for kd in cand_bins:
        res = detect_and_mitigate_isrj_slice(
            doppler_fast[kd],
            ref_pulse,
            power_ratio_thresh=cfg.isrj_power_ratio_thresh,
            max_peaks=cfg.isrj_omp_max_peaks,
            snr_thresh_db=cfg.isrj_omp_snr_thresh_db,
            fallback_range_window=range_window,
        )
        if res.isrj_detected:
            rd_clean[kd] = res.rd_line_clean
            reports[int(kd)] = res

    if reports:
        n_pulses = sum_cube.shape[0]
        sidelobe_masks: dict[int, np.ndarray] = {}
        for kd_src, res_src in reports.items():
            for kd_nb in range(max(0, kd_src - 5), min(n_pulses, kd_src + 6)):
                if kd_nb in reports or row_max_pow[kd_nb] >= 0.2 * row_max_pow[kd_src]:
                    continue
                if kd_nb not in sidelobe_masks:
                    sidelobe_masks[kd_nb] = res_src.clean_mask.copy()
                else:
                    sidelobe_masks[kd_nb] &= res_src.clean_mask
        for kd_nb, nb_mask in sidelobe_masks.items():
            rd_clean[kd_nb] = pulse_compress(
                doppler_fast[kd_nb] * nb_mask, ref_pulse, window=range_window
            )

    return rd_clean, reports


def analyze_crosseye_wavefront(
    cfg: ArrayConfig,
    T: np.ndarray,
    z_sub: np.ndarray,
    u_est: float,
    v_est: float,
    im_az: float,
    im_el: float,
    snr_rd_lin: float,
    ep_cfg: EPConfig | None = None,
    proj_perp: np.ndarray | None = None,
) -> CrossEyeEPResult:
    """Check monopulse quadrature anomaly and subarray plane-wavefront residual.

    When proj_perp is provided (orthogonal complement of sidelobe jammer subspace),
    both z_sub and steering model a_hat are projected onto proj_perp so sidelobe
    interference does not inflate the mainlobe wavefront residual.
    """
    if ep_cfg is None:
        ep_cfg = EPConfig()

    im_metric = max(abs(im_az), abs(im_el))
    sigma_m = 1.0 / math.sqrt(max(2.0 * snr_rd_lin, 1.0))
    quad_flag = im_metric > max(ep_cfg.crosseye_im_thresh, 5.0 * sigma_m)

    a_hat = subarray_steering_vector(cfg, T, u_est, v_est)
    z_eval = proj_perp @ z_sub if proj_perp is not None else z_sub
    a_eval = proj_perp @ a_hat if proj_perp is not None else a_hat

    denom_a = max(float(np.real(np.vdot(a_eval, a_eval))), 1e-15)
    proj = (np.vdot(a_eval, z_eval) / denom_a) * a_eval
    denom_z = max(float(np.real(np.vdot(z_eval, z_eval))), 1e-15)
    wf_residual = float(np.real(np.vdot(z_eval - proj, z_eval - proj)) / denom_z)
    wf_flag = wf_residual > max(ep_cfg.crosseye_wf_residual_thresh, 10.0 / max(snr_rd_lin, 1.0))

    return CrossEyeEPResult(
        detected=(quad_flag or wf_flag),
        im_metric=im_metric,
        wf_residual=wf_residual,
        quadrature_flag=quad_flag,
        wavefront_flag=wf_flag,
    )
