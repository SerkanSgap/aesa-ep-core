"""Phase 6 analytical and end-to-end STAP verification benchmark runner."""

from __future__ import annotations

import math
import sys

import numpy as np
from scipy.ndimage import maximum_filter

from aesa_ep.array import build_subarray_matrix, monopulse_weights
from aesa_ep.clutter import (
    ClutterConfig,
    analytical_clutter_covariance,
    clutter_depression_sin_cos,
    synthesize_clutter_cpi,
)
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.ea import JammerScenario, SidelobeJammerConfig, synthesize_ea_cpi
from aesa_ep.processing import (
    ca_cfar_2d,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from aesa_ep.stap import (
    STAPConfig,
    brennan_clutter_rank,
    jdl_stap_rd_map,
    optimal_stap_sinr_loss,
)
from aesa_ep.waveform import generate_pulse


def main() -> int:
    rows: list[tuple[str, str, str, str, bool]] = []

    # 1. Brennan's Rule clutter rank (8-elem ULA, M=8, beta~1)
    arr1 = ArrayConfig(nx=8, ny=1, sub_nx=8, sub_ny=1, spacing_lambda=0.5, phase_bits=None)
    wf1 = WaveformConfig(n_pulses=8, pri_s=100.0e-6)
    r1 = RadarConfig(array=arr1, waveform=wf1)
    T1 = build_subarray_matrix(arr1, 0.0, 0.0)
    cl1 = ClutterConfig(platform_speed_mps=75.0, platform_alt_m=0.0, cnr_elem_db=25.0)
    r_cl = analytical_clutter_covariance(r1, cl1, T1, n_pulses_st=8, include_noise=False)
    eigs = np.linalg.eigvalsh(r_cl)
    rank_meas = int(np.sum(eigs > 1e-3 * float(np.max(eigs))))
    beta = 2.0 * cl1.platform_speed_mps * wf1.pri_s / arr1.dx_m
    rank_theo = brennan_clutter_rank(arr1.n_sub, wf1.n_pulses, beta)
    rows.append(
        ("Brennan clutter rank", f"{rank_meas}", f"{rank_theo}", "err <= 2", abs(rank_meas - rank_theo) <= 2)
    )

    # 2. Optimal STAP SINR loss (look-down beam steered to clutter depression)
    arr = ArrayConfig(phase_bits=6)
    wf8 = WaveformConfig(n_pulses=8)
    cl_air = ClutterConfig(platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=28.0, ref_range_m=7500.0)
    sin_el, _ = clutter_depression_sin_cos(cl_air)
    el0 = math.asin(sin_el)
    r8 = RadarConfig(array=arr, waveform=wf8, steer_el_rad=el0)
    T = build_subarray_matrix(arr, 0.0, sin_el)
    sl_cfg = (SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=el0, jnr_elem_db=18.0),)
    r_ex = analytical_clutter_covariance(r8, cl_air, T, n_pulses_st=8, sidelobe_jammers=sl_cfg)
    loss_db = optimal_stap_sinr_loss(r8, T, r_ex, 0.0, sin_el, np.array([0.0, 2500.0]), n_pulses_st=8)
    rows.append(
        ("Optimal STAP clutter notch", f"{loss_db[0]:.2f} dB", "< -25.0 dB", "notch < -25 dB", float(loss_db[0]) < -25.0)
    )
    rows.append(
        ("Optimal STAP clear Doppler", f"{loss_db[1]:.2f} dB", "> -3.5 dB", "loss > -3.5 dB", float(loss_db[1]) > -3.5)
    )

    # 3 & 4. JDL-STAP slow target (vr=+22 m/s) in CNR=30dB + SL jammer (rigid and ICM=0.5 m/s)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf, steer_el_rad=el0)
    w_sum, _, _ = monopulse_weights(arr)
    pulse = generate_pulse(wf)
    tgt = TargetState(range_m=7500.0, vr_mps=22.0, az_rad=0.0, el_rad=el0, snr_elem_sample_db=-18.0)
    n_valid = wf.n_fast - wf.n_pulse_samples + 1
    r_ax = range_axis_m(wf)
    v_ax = velocity_axis_mps(wf, arr.wavelength_m)
    kd_t = int(np.argmin(np.abs(v_ax - tgt.vr_mps)))
    kr_t = int(np.argmin(np.abs(r_ax - tgt.range_m)))

    for label, icm, min_gain, seed in (
        ("JDL-STAP slow tgt (rigid)", 0.0, 14.0, 601),
        ("JDL-STAP slow tgt (ICM=0.5)", 0.5, 12.0, 602),
    ):
        cl = ClutterConfig(platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=30.0, icm_vel_std_mps=icm, ref_range_m=7500.0)
        rng = np.random.default_rng(seed)
        cpi = synthesize_ea_cpi(radar, [tgt], T, pulse, scenario=JammerScenario(sidelobe=sl_cfg), rng=rng)
        cpi += synthesize_clutter_cpi(radar, cl, T, pulse, rng=rng)
        sc, _, _ = form_monopulse_cubes(cpi, w_sum, w_sum, w_sum)
        rd_c = range_doppler_map(sc, pulse, doppler_window="hann", range_window="taylor")
        rd_s, tel = jdl_stap_rd_map(radar, T, cpi, pulse, 0.0, sin_el, stap_cfg=STAPConfig())

        def _sinr(m: np.ndarray) -> float:
            pm = np.abs(m[:, :n_valid]) ** 2
            bg = max(float(np.median(pm)) / math.log(2.0), 1e-15)
            pk = float(np.max(pm[max(0, kd_t - 2) : kd_t + 3, max(0, kr_t - 2) : kr_t + 3]))
            return 10.0 * math.log10(pk / bg)

        gain_db = _sinr(rd_s) - _sinr(rd_c)
        ps = np.abs(rd_s) ** 2
        bgs = max(float(np.median(ps[:, :n_valid])) / math.log(2.0), 1e-15)
        cfar, _ = ca_cfar_2d(ps, pfa=1e-6, guard=(2, 2), train=(4, 6))
        lmax = ps == maximum_filter(ps, size=(5, 5))
        peaks = np.argwhere(cfar & lmax & ((ps / bgs) >= 10.0 ** 1.2) & (np.arange(wf.n_fast)[None, :] < n_valid))
        rows.append(
            (label, f"+{gain_db:.2f} dB / {tel['clutter_suppression_db']:.1f}dB", f"> +{min_gain:.0f} dB", "gain & 1 det", gain_db > min_gain and float(tel["clutter_suppression_db"]) > 30.0 and len(peaks) == 1)
        )

    print(f"{'Check':<30} | {'Measured':>18} | {'Theory/Ref':>12} | {'Criterion':>14} | {'Status'}")
    print("-" * 92)
    all_ok = True
    for name, meas, theo, crit, ok in rows:
        all_ok = all_ok and ok
        print(f"{name:<30} | {meas:>18} | {theo:>12} | {crit:>14} | {'PASS' if ok else 'FAIL'}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
