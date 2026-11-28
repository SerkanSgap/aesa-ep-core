"""Phase 1 analytical verification benchmark runner for aesa-ep-core."""

from __future__ import annotations

import math
import sys

import numpy as np

from aesa_ep.array import (
    array_pattern_uv,
    build_subarray_matrix,
    calibrate_monopulse_slope,
    monopulse_weights,
    quantize_phase,
    subarray_steering_vector,
)
from aesa_ep.channel import synthesize_cpi
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.constants import C_LIGHT
from aesa_ep.geometry import azel_to_uv, element_positions, uv_to_azel
from aesa_ep.processing import (
    ca_cfar_2d,
    estimate_target_uv,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from aesa_ep.waveform import generate_pulse, pulse_compress


def main() -> int:
    rows: list[tuple[str, str, str, str, bool]] = []

    # 1. Uniform 3-dB beamwidth
    cfg_u = ArrayConfig(phase_bits=None, taper="uniform")
    T_u = build_subarray_matrix(cfg_u, 0.0, 0.0)
    w_sum, _, _ = monopulse_weights(cfg_u)
    u_grid = np.linspace(-0.5, 0.5, 20001)
    pat = np.abs(array_pattern_uv(cfg_u, T_u, w_sum, u_grid, np.zeros_like(u_grid)))
    pat /= np.max(pat)
    idx_3db = np.where(pat >= 1.0 / math.sqrt(2.0))[0]
    bw_meas = math.degrees(2.0 * math.asin(float(u_grid[idx_3db[-1]])))
    bw_theo = math.degrees(0.886 / (cfg_u.nx * cfg_u.spacing_lambda))
    rows.append(
        ("3-dB beamwidth (uniform 16x16)", f"{bw_meas:.3f} deg", f"{bw_theo:.3f} deg", "err <= 0.15 deg", abs(bw_meas - bw_theo) <= 0.15)
    )

    # 2. Taylor SLL
    cfg_t = ArrayConfig(phase_bits=None, taper="taylor", taylor_nbar=4, taylor_sll_db=30.0)
    T_t = build_subarray_matrix(cfg_t, 0.0, 0.0)
    u_sll = np.linspace(-0.95, 0.95, 8001)
    pat_db = 20.0 * np.log10(np.abs(array_pattern_uv(cfg_t, T_t, w_sum, u_sll, np.zeros_like(u_sll))) + 1e-15)
    pat_db -= np.max(pat_db)
    sll_meas = float(np.max(pat_db[np.abs(u_sll) > 0.18]))
    rows.append(
        ("Taylor peak sidelobe level", f"{sll_meas:.2f} dB", "-30.00 dB", "[-31.5, -29.0] dB", -31.5 <= sll_meas <= -29.0)
    )

    # 3. 6-bit RMS quantization error
    cfg_q = ArrayConfig(phase_bits=6, taper="uniform")
    u0, v0 = azel_to_uv(math.radians(17.3), math.radians(-9.7))
    x, y = element_positions(cfg_q)
    ideal_ph = cfg_q.k0 * (x * float(u0) + y * float(v0))
    q_ph = quantize_phase(ideal_ph, 6)
    rms_deg = math.degrees(float(np.sqrt(np.mean(np.angle(np.exp(1j * (q_ph - ideal_ph))) ** 2))))
    rms_theo = math.degrees((2.0 * math.pi / 64.0) / math.sqrt(12.0))
    rows.append(
        ("6-bit RMS phase error", f"{rms_deg:.3f} deg", f"{rms_theo:.3f} deg", "err <= 0.20 deg", abs(rms_deg - rms_theo) <= 0.20)
    )

    # 4. Pulse compression processing gain (fs=20 MHz, B=10 MHz, Tp=10 us)
    wf = WaveformConfig()
    pulse = generate_pulse(wf)
    rx = np.zeros(wf.n_fast, dtype=np.complex128)
    rx[200 : 200 + len(pulse)] = pulse
    pc = pulse_compress(rx, pulse)
    pc_gain_db = 10.0 * math.log10(float(np.abs(pc[200]) ** 2) / float(np.mean(np.abs(pulse) ** 2)))
    pc_theo_db = 10.0 * math.log10(wf.n_pulse_samples)
    rows.append(
        ("Pulse compression gain", f"{pc_gain_db:.3f} dB", f"{pc_theo_db:.3f} dB", "err <= 0.05 dB", abs(pc_gain_db - pc_theo_db) <= 0.05)
    )

    # 5. Full coherent CPI SNR budget
    radar = RadarConfig(array=cfg_u, waveform=wf, rx_noise_power_w=1.0)
    dr = C_LIGHT / (2.0 * wf.fs_hz)
    r0 = 800 * dr
    vr = 0.5 * (12.0 * wf.prf_hz / wf.n_pulses) * cfg_u.wavelength_m
    snr_in_db = -15.0
    tgt_snr = TargetState(range_m=r0, vr_mps=vr, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=snr_in_db)
    cpi_s = synthesize_cpi(radar, [tgt_snr], T_u, pulse, include_noise=False)
    sum_s, _, _ = form_monopulse_cubes(cpi_s, w_sum, w_sum, w_sum)
    rd_s = range_doppler_map(sum_s, pulse, doppler_window=None)

    rng = np.random.default_rng(123)
    cpi_n = synthesize_cpi(radar, [], T_u, pulse, rng=rng, include_noise=True)
    sum_n, _, _ = form_monopulse_cubes(cpi_n, w_sum, w_sum, w_sum)
    rd_n = range_doppler_map(sum_n, pulse, doppler_window=None)
    n_valid_range = wf.n_fast - wf.n_pulse_samples + 1
    snr_meas_db = 10.0 * math.log10(
        float(np.max(np.abs(rd_s) ** 2)) / float(np.mean(np.abs(rd_n[:, :n_valid_range]) ** 2))
    )
    snr_theo_db = snr_in_db + 10.0 * math.log10(wf.n_pulse_samples * wf.n_pulses * cfg_u.n_elem)
    rows.append(
        ("Total coherent CPI SNR", f"{snr_meas_db:.2f} dB", f"{snr_theo_db:.2f} dB", "err <= 0.20 dB", abs(snr_meas_db - snr_theo_db) <= 0.20)
    )

    # 6. End-to-end 6-bit noisy monopulse localization
    steer_az, steer_el = math.radians(10.0), math.radians(-3.0)
    u_st, v_st = azel_to_uv(steer_az, steer_el)
    T_q = build_subarray_matrix(cfg_q, float(u_st), float(v_st))
    w_s, w_da, w_de = monopulse_weights(cfg_q)
    k_u, k_v = calibrate_monopulse_slope(cfg_q, T_q, w_s, w_da, w_de, float(u_st), float(v_st))
    tgt_az = steer_az + math.radians(1.2)
    tgt_el = steer_el - math.radians(0.8)
    tgt_loc = TargetState(range_m=9450.0, vr_mps=65.0, az_rad=tgt_az, el_rad=tgt_el, snr_elem_sample_db=-18.0)
    cpi_loc = synthesize_cpi(
        RadarConfig(array=cfg_q, waveform=wf, steer_az_rad=steer_az, steer_el_rad=steer_el),
        [tgt_loc],
        T_q,
        pulse,
        rng=np.random.default_rng(42),
        include_noise=True,
    )
    sc, dac, dec = form_monopulse_cubes(cpi_loc, w_s, w_da, w_de)
    rds = range_doppler_map(sc, pulse, doppler_window="hann")
    rdda = range_doppler_map(dac, pulse, doppler_window="hann")
    rdde = range_doppler_map(dec, pulse, doppler_window="hann")
    det, _ = ca_cfar_2d(np.abs(rds) ** 2, pfa=1e-5)
    kd, kr = np.unravel_index(int(np.argmax(np.where(det, np.abs(rds) ** 2, -1.0))), rds.shape)
    u_est, v_est, im_az, im_el = estimate_target_uv(
        rdda[kd, kr], rdde[kd, kr], rds[kd, kr], float(u_st), float(v_st), k_u, k_v
    )
    az_est, el_est = uv_to_azel(u_est, v_est)
    ang_err = max(math.degrees(abs(float(az_est) - tgt_az)), math.degrees(abs(float(el_est) - tgt_el)))
    im_max = max(abs(im_az), abs(im_el))
    rows.append(
        ("6-bit monopulse angle err", f"{ang_err:.4f} deg", "0.0000 deg", "<= 0.15 deg", bool(np.any(det)) and ang_err <= 0.15)
    )
    rows.append(
        ("Point-target |Im(M)|", f"{im_max:.4f}", "0.0000", "<= 0.05", im_max <= 0.05)
    )

    print(f"{'Check':<30} | {'Measured':>12} | {'Theory':>12} | {'Criterion':>18} | {'Status'}")
    print("-" * 88)
    all_ok = True
    for name, meas, theo, crit, ok in rows:
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        print(f"{name:<30} | {meas:>12} | {theo:>12} | {crit:>18} | {status}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
