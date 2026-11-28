"""Phase 2 analytical verification benchmark runner for Electronic Attack models."""

from __future__ import annotations

import math
import sys

import numpy as np

from aesa_ep.array import (
    build_subarray_matrix,
    calibrate_monopulse_slope,
    monopulse_weights,
    subarray_steering_vector,
)
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.ea import (
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    RVGPOConfig,
    SidelobeJammerConfig,
    crosseye_theoretical_gain,
    generate_isrj_waveform,
    rvgpo_kinematics,
    synthesize_crosseye,
    synthesize_ea_cpi,
)
from aesa_ep.geometry import azel_to_uv, uv_to_azel
from aesa_ep.processing import (
    complex_monopulse_ratio,
    estimate_target_uv,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from aesa_ep.waveform import generate_pulse, pulse_compress


def main() -> int:
    rows: list[tuple[str, str, str, str, bool]] = []

    arr_id = ArrayConfig(phase_bits=None, taper="uniform")
    arr_q = ArrayConfig(phase_bits=6, taper="uniform")
    wf = WaveformConfig()
    pulse = generate_pulse(wf)

    # 1. Sidelobe jammer noise floor rise
    radar_q = RadarConfig(array=arr_q, waveform=wf, rx_noise_power_w=1.0)
    T_q = build_subarray_matrix(arr_q, 0.0, 0.0)
    w_sum, w_daz, w_del = monopulse_weights(arr_q)
    sl_cfg = SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=15.0)
    cpi_sl = synthesize_ea_cpi(
        radar_q, [], T_q, pulse, scenario=JammerScenario(sidelobe=(sl_cfg,)), rng=np.random.default_rng(7)
    )
    sc_sl, _, _ = form_monopulse_cubes(cpi_sl, w_sum, w_daz, w_del)
    rd_sl = range_doppler_map(sc_sl, pulse, doppler_window=None)
    n_valid = wf.n_fast - wf.n_pulse_samples + 1
    sl_floor_meas = 10.0 * math.log10(float(np.mean(np.abs(rd_sl[:, :n_valid]) ** 2)))
    u_j, v_j = azel_to_uv(sl_cfg.az_rad, sl_cfg.el_rad)
    a_j = subarray_steering_vector(arr_q, T_q, float(u_j), float(v_j))
    p_j = 10.0 ** (sl_cfg.jnr_elem_db / 10.0)
    sl_floor_theo = 10.0 * math.log10(1.0 + p_j * (abs(w_sum.conj() @ a_j) ** 2))
    rows.append(
        ("Sidelobe noise floor rise", f"{sl_floor_meas:.2f} dB", f"{sl_floor_theo:.2f} dB", "err <= 0.35 dB", abs(sl_floor_meas - sl_floor_theo) <= 0.35)
    )

    # 2. ISRJ comb spacing & n=+-1 / n=0 ratio
    isrj_cfg = ISRJConfig(slice_width_s=1.0e-6, n_repeats=1, jsr_db=15.0)
    j_wave, listen_mask = generate_isrj_waveform(pulse, wf, isrj_cfg)
    rx_isrj = np.zeros(wf.n_fast, dtype=np.complex128)
    rx_isrj[400 : 400 + len(j_wave)] = j_wave
    pc_isrj = np.abs(pulse_compress(rx_isrj, pulse))
    isrj_ratio_meas = 20.0 * math.log10(float(pc_isrj[410] / pc_isrj[420]))
    isrj_ratio_theo = 20.0 * math.log10(2.0 / math.pi)
    listen_zero = float(np.max(np.abs(j_wave[: len(pulse)][listen_mask]))) == 0.0
    rows.append(
        ("ISRJ n=-1/n=0 lobe ratio", f"{isrj_ratio_meas:.2f} dB", f"{isrj_ratio_theo:.2f} dB", "err <= 0.80 dB", listen_zero and abs(isrj_ratio_meas - isrj_ratio_theo) <= 0.80)
    )

    # 3. Du Plessis Cross-Eye gain (phi=178 deg)
    T_id = build_subarray_matrix(arr_id, 0.0, 0.0)
    k_u, _ = calibrate_monopulse_slope(arr_id, T_id, w_sum, w_daz, w_del, 0.0, 0.0)
    host = TargetState(range_m=5000.0, vr_mps=40.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-15.0)
    ce_cfg = CrossEyeConfig(baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=30.0)
    theta_e = 0.5 * ce_cfg.baseline_m / host.range_m
    g_re_th, g_im_th = crosseye_theoretical_gain(ce_cfg.amp_ratio, ce_cfg.phase_rad)
    cpi_ce = synthesize_crosseye(RadarConfig(array=arr_id, waveform=wf), host, ce_cfg, T_id, pulse)
    sc_ce, dac_ce, _ = form_monopulse_cubes(cpi_ce, w_sum, w_daz, w_del)
    rds_ce = range_doppler_map(sc_ce, pulse, doppler_window=None)
    rdda_ce = range_doppler_map(dac_ce, pulse, doppler_window=None)
    kd_c, kr_c = np.unravel_index(int(np.argmax(np.abs(rds_ce))), rds_ce.shape)
    m_ce = complex_monopulse_ratio(rdda_ce[kd_c, kr_c], rds_ce[kd_c, kr_c])
    g_re_meas = float(np.real(m_ce)) / (k_u * theta_e)
    g_im_meas = float(np.imag(m_ce)) / (k_u * theta_e)
    rows.append(
        ("Cross-Eye Re(Gc) gain", f"{g_re_meas:.2f}", f"{g_re_th:.2f}", "rel <= 3.0%", abs(g_re_meas - g_re_th) / abs(g_re_th) <= 0.03)
    )
    rows.append(
        ("Cross-Eye Im(Gc) quad", f"{g_im_meas:.2f}", f"{g_im_th:.2f}", "rel <= 3.0%", abs(g_im_meas - g_im_th) / abs(g_im_th) <= 0.03)
    )

    # 4. Synchronized RVGPO pull-off (t=0.50 s)
    rv_cfg = RVGPOConfig(
        jsr_db=14.0, dwell_s=0.2, pulloff_s=0.6, range_pull_rate_mps=40.0, range_pull_accel_mps2=20.0
    )
    host_rv = TargetState(range_m=8000.0, vr_mps=50.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-15.0)
    cpi_rv = synthesize_ea_cpi(
        radar_q, [host_rv], T_q, pulse, scenario=JammerScenario(rvgpo=(rv_cfg,)), t_cpi_start_s=0.50, rng=np.random.default_rng(31)
    )
    sc_rv, _, _ = form_monopulse_cubes(cpi_rv, w_sum, w_daz, w_del)
    rd_rv = range_doppler_map(sc_rv, pulse, doppler_window="hann")
    kd_r, kr_r = np.unravel_index(int(np.argmax(np.abs(rd_rv))), rd_rv.shape)
    _, dr_th, dvr_th = rvgpo_kinematics(rv_cfg, 0.50)
    r_meas = float(range_axis_m(wf)[kr_r])
    v_meas = float(velocity_axis_mps(wf, arr_q.wavelength_m)[kd_r])
    rows.append(
        ("RVGPO pulled range", f"{r_meas:.1f} m", f"{host_rv.range_m + dr_th:.1f} m", "err <= 10.0 m", abs(r_meas - (host_rv.range_m + dr_th)) <= 10.0)
    )
    rows.append(
        ("RVGPO pulled velocity", f"{v_meas:.1f} m/s", f"{host_rv.vr_mps + dvr_th:.1f} m/s", "err <= 3.0 m/s", abs(v_meas - (host_rv.vr_mps + dvr_th)) <= 3.0)
    )

    # 5. Unadapted radar (EP OFF) Cross-Eye lock break
    k_uq, k_vq = calibrate_monopulse_slope(arr_q, T_q, w_sum, w_daz, w_del, 0.0, 0.0)
    host_brk = TargetState(range_m=5000.0, vr_mps=40.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0)
    ce_brk = CrossEyeConfig(baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=32.0)
    cpi_brk = synthesize_ea_cpi(
        radar_q, [host_brk], T_q, pulse, scenario=JammerScenario(crosseye=(ce_brk,)), rng=np.random.default_rng(19)
    )
    sc_b, dac_b, dec_b = form_monopulse_cubes(cpi_brk, w_sum, w_daz, w_del)
    rds_b = range_doppler_map(sc_b, pulse, doppler_window="hann")
    rdda_b = range_doppler_map(dac_b, pulse, doppler_window="hann")
    rdde_b = range_doppler_map(dec_b, pulse, doppler_window="hann")
    kd_b, kr_b = np.unravel_index(int(np.argmax(np.abs(rds_b))), rds_b.shape)
    u_b, v_b, im_b, _ = estimate_target_uv(rdda_b[kd_b, kr_b], rdde_b[kd_b, kr_b], rds_b[kd_b, kr_b], 0.0, 0.0, k_uq, k_vq)
    az_b, _ = uv_to_azel(u_b, v_b)
    az_err_deg = math.degrees(abs(float(az_b)))
    rows.append(
        ("EP-OFF Cross-Eye ang err", f"{az_err_deg:.2f} deg", "> 0.80 deg", "lock broken", az_err_deg > 0.80 and abs(im_b) > 0.07)
    )

    print(f"{'Check':<30} | {'Measured':>12} | {'Theory':>12} | {'Criterion':>16} | {'Status'}")
    print("-" * 86)
    all_ok = True
    for name, meas, theo, crit, ok in rows:
        all_ok = all_ok and ok
        print(f"{name:<30} | {meas:>12} | {theo:>12} | {crit:>16} | {'PASS' if ok else 'FAIL'}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
