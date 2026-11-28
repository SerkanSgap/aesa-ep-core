"""End-to-end detection extraction and closed-loop kinematic EP tracker."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import fft, fftshift
from scipy.ndimage import maximum_filter

from .array import calibrate_monopulse_slope, monopulse_weights
from .config import RadarConfig
from .constants import C_LIGHT
from .ep import (
    EPConfig,
    SpatialEPResult,
    analyze_crosseye_wavefront,
    apply_isrj_ep,
    estimate_interference_covariance,
    lcmv_monopulse_weights,
)
from .geometry import azel_to_uv
from .processing import (
    _doppler_window,
    ca_cfar_2d,
    doppler_axis_hz,
    estimate_target_uv,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from .waveform import _get_window, pulse_compress


@dataclass(frozen=True)
class Detection:
    """Single CFAR detection with monopulse angle and EP diagnostic flags."""

    range_m: float
    vr_mps: float
    u: float
    v: float
    snr_db: float
    im_az: float
    im_el: float
    wf_residual: float
    crosseye_flag: bool
    isrj_flag: bool
    kd: int
    kr: int


@dataclass
class TrackState:
    """Closed-loop tracker state and next-CPI waveform/frequency commands."""

    x: np.ndarray
    P: np.ndarray
    t_s: float
    next_f0_hz: float
    use_subpulse_code: bool = False
    rvgpo_flagged: bool = False
    crosseye_flagged: bool = False
    isrj_flagged: bool = False


def _masked_bin_corr(
    fast_line: np.ndarray,
    ref_pulse: np.ndarray,
    clean_mask: np.ndarray,
    kr: int,
) -> complex:
    n_pulse = len(ref_pulse)
    seg = fast_line[..., kr : kr + n_pulse]
    m_seg = clean_mask[kr : kr + n_pulse]
    e_mask = max(float(np.sum(m_seg * (np.abs(ref_pulse) ** 2))), 1e-12)
    val = np.sum(seg * m_seg * np.conj(ref_pulse), axis=-1) / e_mask
    if np.ndim(val) == 0:
        return complex(val)
    return val


def extract_detections(
    radar: RadarConfig,
    T: np.ndarray,
    cpi_sub: np.ndarray,
    ref_pulse: np.ndarray,
    ep_cfg: EPConfig | None = None,
    enable_ep: bool = True,
    pfa: float = 1e-6,
    doppler_window: str | None = "hann",
) -> tuple[list[Detection], dict]:
    """Run full CPI signal processing with optional 3-layer EP and return detections."""
    if ep_cfg is None:
        ep_cfg = EPConfig()

    arr = radar.array
    wf = radar.waveform
    u0, v0 = azel_to_uv(radar.steer_az_rad, radar.steer_el_rad)
    u0_f, v0_f = float(u0), float(v0)

    spatial_res: SpatialEPResult | None = None
    proj_perp: np.ndarray | None = None
    if enable_ep:
        cov = estimate_interference_covariance(
            cpi_sub,
            censor_top_frac=ep_cfg.censor_top_frac,
            max_snapshots=ep_cfg.rmb_max_snapshots,
        )
        spatial_res = lcmv_monopulse_weights(
            arr, T, u0_f, v0_f, cov, diag_load_db=ep_cfg.diag_load_db
        )
        w_sum, w_daz, w_del = spatial_res.w_sum, spatial_res.w_daz, spatial_res.w_del
        if spatial_res.jammer_present:
            eigvals, eigvecs = np.linalg.eigh(cov)
            u_jam = eigvecs[:, eigvals > 4.0 * spatial_res.noise_floor_est]
            if 0 < u_jam.shape[1] < arr.n_sub - 2:
                proj_perp = np.eye(arr.n_sub, dtype=np.complex128) - u_jam @ u_jam.conj().T
    else:
        w_sum, w_daz, w_del = monopulse_weights(arr)

    k_u, k_v = calibrate_monopulse_slope(arr, T, w_sum, w_daz, w_del, u0_f, v0_f)
    sum_cube = np.tensordot(w_sum.conj(), cpi_sub, axes=(0, 0))

    w_d = _doppler_window(doppler_window, wf.n_pulses)
    if enable_ep:
        rd_sum, isrj_reports = apply_isrj_ep(
            sum_cube,
            ref_pulse,
            doppler_window=doppler_window,
            range_window="taylor",
            cfg=ep_cfg,
        )
    else:
        rd_sum = range_doppler_map(
            sum_cube, ref_pulse, doppler_window=doppler_window, range_window="taylor"
        )
        isrj_reports = {}

    power_map = rd_sum.real * rd_sum.real + rd_sum.imag * rd_sum.imag
    n_valid = wf.n_fast - wf.n_pulse_samples + 1
    cfar_det, _ = ca_cfar_2d(power_map, pfa=pfa, guard=(2, 2), train=(4, 6))
    local_max = power_map == maximum_filter(power_map, size=(5, 5))
    peaks = np.argwhere(cfar_det & local_max & (np.arange(wf.n_fast)[None, :] < n_valid))

    noise_floor = max(float(np.median(power_map[:, :n_valid])) / math.log(2.0), 1e-15)
    noise_floor_db = 10.0 * math.log10(noise_floor)

    r_ax = range_axis_m(wf)
    v_ax = velocity_axis_mps(wf, arr.wavelength_m)
    dr = C_LIGHT / (2.0 * wf.fs_hz)
    amp_map = np.abs(rd_sum)

    n_pulse = len(ref_pulse)
    h_taylor = np.asarray(ref_pulse, dtype=np.complex128).copy() * _get_window("taylor", n_pulse)
    h_taylor /= np.linalg.norm(h_taylor)
    h_taylor_conj = np.conj(h_taylor)
    raw_k_bins = np.fft.ifftshift(np.arange(wf.n_pulses))
    pulse_idx = np.arange(wf.n_pulses, dtype=np.float64)

    detections: list[Detection] = []
    for kd_i, kr_i in peaks:
        kd = int(kd_i)
        kr = int(kr_i)
        isrj_hit = kd in isrj_reports

        # Lazy exact O(N_sub * M * L) peak extraction avoids 18 full 2D RD transforms.
        k_raw = int(raw_k_bins[kd])
        dft_w = w_d * np.exp(-1j * 2.0 * np.pi * k_raw * pulse_idx / float(wf.n_pulses))
        seg_sub = cpi_sub[:, :, kr : kr + n_pulse]
        if isrj_hit and kr <= wf.n_fast - wf.n_pulse_samples:
            mask = isrj_reports[kd].clean_mask[kr : kr + n_pulse]
            e_mask = max(float(np.sum(mask * (np.abs(ref_pulse) ** 2))), 1e-12)
            h_eff_conj = np.conj((mask * ref_pulse) / e_mask)
            z_sub = np.tensordot(seg_sub, h_eff_conj, axes=([2], [0])) @ dft_w
            s_val = complex(np.vdot(w_sum, z_sub))
        else:
            z_sub = np.tensordot(seg_sub, h_taylor_conj, axes=([2], [0])) @ dft_w
            s_val = complex(rd_sum[kd, kr])
        daz_val = complex(np.vdot(w_daz, z_sub))
        del_val = complex(np.vdot(w_del, z_sub))

        if abs(s_val) < 1e-15:
            continue

        # Parabolic sub-bin range and Doppler refinement when mainlobe neighbors exist
        r_est = float(r_ax[kr])
        if not isrj_hit and 0 < kr < n_valid - 1:
            ym, y0, yp = amp_map[kd, kr - 1], amp_map[kd, kr], amp_map[kd, kr + 1]
            denom = ym - 2.0 * y0 + yp
            if denom < -1e-12 and min(ym, yp) > 0.25 * y0:
                delta_k = max(-0.5, min(0.5, 0.5 * (ym - yp) / denom))
                r_est = (kr + delta_k) * dr

        v_est = float(v_ax[kd])
        v_unamb = 0.5 * arr.wavelength_m * wf.prf_hz
        dv = float(v_ax[1] - v_ax[0])
        km = (kd - 1) % wf.n_pulses
        kp = (kd + 1) % wf.n_pulses
        vm, v0_a, vp = float(amp_map[km, kr]), float(amp_map[kd, kr]), float(amp_map[kp, kr])
        if v0_a > 1e-15 and max(vm, vp) > 0.15 * v0_a and min(vm, vp) > 1e-6 * v0_a:
            lm, l0, lp = math.log(vm), math.log(v0_a), math.log(vp)
            denom_v = lm - 2.0 * l0 + lp
            if denom_v < -1e-12:
                delta_kd = max(-0.5, min(0.5, 0.5 * (lm - lp) / denom_v))
                v_raw = float(v_ax[kd] + delta_kd * dv)
                v_est = ((v_raw + 0.5 * v_unamb) % v_unamb) - 0.5 * v_unamb

        u_est, v_est_cos, im_az, im_el = estimate_target_uv(
            daz_val, del_val, s_val, u0_f, v0_f, k_u, k_v
        )
        snr_lin = max(float(power_map[kd, kr]) / noise_floor, 1.0)
        snr_db = 10.0 * math.log10(snr_lin)
        if enable_ep and snr_db < 12.0:
            continue

        ce_res = analyze_crosseye_wavefront(
            arr,
            T,
            z_sub,
            u_est,
            v_est_cos,
            im_az,
            im_el,
            snr_lin,
            ep_cfg=ep_cfg,
            proj_perp=proj_perp,
        )
        detections.append(
            Detection(
                range_m=r_est,
                vr_mps=v_est,
                u=u_est,
                v=v_est_cos,
                snr_db=snr_db,
                im_az=im_az,
                im_el=im_el,
                wf_residual=ce_res.wf_residual,
                crosseye_flag=ce_res.detected,
                isrj_flag=isrj_hit,
                kd=kd,
                kr=kr,
            )
        )

    detections.sort(key=lambda d: d.snr_db, reverse=True)
    if enable_ep and len(detections) > 1:
        # Suppress pulse-compression range sidelobes and masked-aperture grating lobes
        # sitting below strong primary detections in the same Doppler neighborhood.
        kept: list[Detection] = []
        for det in detections:
            is_sidelobe = any(
                (
                    abs(det.kd - p.kd) <= 2
                    and abs(det.kr - p.kr) <= wf.n_pulse_samples
                    and det.snr_db < p.snr_db - (22.0 if p.isrj_flag else 32.0)
                )
                or (
                    abs(det.kr - p.kr) <= 2
                    and det.snr_db < p.snr_db - 32.0
                )
                for p in kept
            )
            if not is_sidelobe:
                kept.append(det)
        detections = kept
    telemetry = {
        "noise_floor_db": noise_floor_db,
        "spatial_ep": spatial_res,
        "isrj_detected": len(isrj_reports) > 0,
        "crosseye_detected": any(d.crosseye_flag for d in detections),
        "n_detections": len(detections),
        "doppler_axis_hz": doppler_axis_hz(wf),
    }
    return detections, telemetry


class KinematicEPTracker:
    """Closed-loop 4-state or 6-state Kalman tracker with RVGPO, Cross-Eye, and ISRJ ECCM."""

    def __init__(
        self,
        init_range_m: float,
        init_vr_mps: float,
        init_u: float,
        init_v: float,
        nominal_f0_hz: float,
        sigma_a_mps2: float = 30.0,
        sigma_ang_rate: float = 0.04,
        track_ang_rate: bool = False,
        init_u_dot: float = 0.0,
        init_v_dot: float = 0.0,
        sigma_ang_accel: float = 0.05,
    ) -> None:
        self.nominal_f0_hz = nominal_f0_hz
        self.sigma_a_mps2 = sigma_a_mps2
        self.sigma_ang_rate = sigma_ang_rate
        self.track_ang_rate = track_ang_rate
        self.sigma_ang_accel = sigma_ang_accel
        if track_ang_rate:
            x0 = np.array(
                [init_range_m, init_vr_mps, init_u, init_v, init_u_dot, init_v_dot],
                dtype=np.float64,
            )
            p0 = np.diag([25.0**2, 5.0**2, 0.01**2, 0.01**2, 0.05**2, 0.05**2])
        else:
            x0 = np.array([init_range_m, init_vr_mps, init_u, init_v], dtype=np.float64)
            p0 = np.diag([25.0**2, 5.0**2, 0.01**2, 0.01**2])
        self.state = TrackState(
            x=x0,
            P=p0,
            t_s=0.0,
            next_f0_hz=nominal_f0_hz,
        )

    def step(
        self,
        detections: list[Detection],
        dt_s: float,
        ep_cfg: EPConfig | None = None,
    ) -> TrackState:
        """Predict, associate against kinematic gate (rejecting RVGPO), and update."""
        if ep_cfg is None:
            ep_cfg = EPConfig()
        if dt_s <= 0.0:
            raise ValueError("dt_s must be positive.")

        sa2 = self.sigma_a_mps2**2
        if self.track_ang_rate:
            F = np.array(
                [
                    [1.0, -dt_s, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0, dt_s, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 0.0, dt_s],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            saa2 = self.sigma_ang_accel**2
            q_r00, q_r01, q_r11 = 0.25 * sa2 * dt_s**4, -0.5 * sa2 * dt_s**3, sa2 * dt_s**2
            q_a00, q_a01, q_a11 = 0.25 * saa2 * dt_s**4, 0.5 * saa2 * dt_s**3, saa2 * dt_s**2
            Q = np.array(
                [
                    [q_r00, q_r01, 0.0, 0.0, 0.0, 0.0],
                    [q_r01, q_r11, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, q_a00, 0.0, q_a01, 0.0],
                    [0.0, 0.0, 0.0, q_a00, 0.0, q_a01],
                    [0.0, 0.0, q_a01, 0.0, q_a11, 0.0],
                    [0.0, 0.0, 0.0, q_a01, 0.0, q_a11],
                ],
                dtype=np.float64,
            )
        else:
            F = np.array(
                [
                    [1.0, -dt_s, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            su2 = (self.sigma_ang_rate * dt_s) ** 2
            Q = np.array(
                [
                    [0.25 * sa2 * dt_s**4, -0.5 * sa2 * dt_s**3, 0.0, 0.0],
                    [-0.5 * sa2 * dt_s**3, sa2 * dt_s**2, 0.0, 0.0],
                    [0.0, 0.0, su2, 0.0],
                    [0.0, 0.0, 0.0, su2],
                ],
                dtype=np.float64,
            )

        x_pred = F @ self.state.x
        P_pred = F @ self.state.P @ F.T + Q
        t_new = self.state.t_s + dt_s

        if not detections:
            self.state = TrackState(
                x=x_pred,
                P=P_pred,
                t_s=t_new,
                next_f0_hz=self.state.next_f0_hz,
                use_subpulse_code=self.state.use_subpulse_code,
            )
            return self.state

        r_var = 6.0**2
        v_var = 1.5**2
        S_rv = P_pred[:2, :2] + np.diag([r_var, v_var])
        S_rv_inv = np.linalg.inv(S_rv)

        scored: list[tuple[float, Detection]] = []
        for det in detections:
            innov_rv = np.array([det.range_m - x_pred[0], det.vr_mps - x_pred[1]])
            d2 = float(innov_rv.T @ S_rv_inv @ innov_rv)
            scored.append((d2, det))

        # Gate candidates kinematically; fall back to closest kinematic match if needed.
        in_gate = [(d2, d) for d2, d in scored if d2 <= 25.0]
        pool = in_gate if in_gate else [min(scored, key=lambda item: item[0])]
        # Prefer tightest kinematic match (tie-breaking toward leading-edge shorter range).
        _, chosen = min(pool, key=lambda item: (round(item[0], 3), item[1].range_m))

        rvgpo_flagged = any(
            (d.snr_db > chosen.snr_db + 2.0 and d.range_m > chosen.range_m + 8.0)
            or (
                abs((d.range_m - self.state.x[0]) + 0.5 * (d.vr_mps + self.state.x[1]) * dt_s)
                > max(20.0, 3.0 * self.sigma_a_mps2 * dt_s * dt_s)
                and d.snr_db >= chosen.snr_db - 2.0
            )
            for _, d in scored
            if d is not chosen
        )

        if chosen.crosseye_flag:
            ang_var = 1.0e6
            if abs(self.state.next_f0_hz - self.nominal_f0_hz) < 1.0:
                next_f0 = self.nominal_f0_hz + ep_cfg.freq_hop_hz
            else:
                next_f0 = self.nominal_f0_hz
        else:
            ang_var = 0.002**2
            next_f0 = self.state.next_f0_hz

        R_meas = np.diag([r_var, v_var, ang_var, ang_var])
        z = np.array([chosen.range_m, chosen.vr_mps, chosen.u, chosen.v], dtype=np.float64)
        n_state = x_pred.shape[0]
        H = np.eye(4, n_state, dtype=np.float64)
        S = P_pred[:4, :4] + R_meas
        P_ht = P_pred @ H.T
        K = np.linalg.solve(S.T, P_ht.T).T
        x_upd = x_pred + K @ (z - x_pred[:4])
        I_n = np.eye(n_state, dtype=np.float64)
        P_upd = (I_n - K @ H) @ P_pred

        self.state = TrackState(
            x=x_upd,
            P=P_upd,
            t_s=t_new,
            next_f0_hz=next_f0,
            use_subpulse_code=(self.state.use_subpulse_code or chosen.isrj_flag),
            rvgpo_flagged=rvgpo_flagged,
            crosseye_flagged=chosen.crosseye_flag,
            isrj_flagged=chosen.isrj_flag,
        )
        return self.state
