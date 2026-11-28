"""Phase 3 EP OFF vs EP ON closed-loop benchmark runner for aesa-ep-core."""

from __future__ import annotations

import math
import sys

import numpy as np

from aesa_ep.array import build_subarray_matrix
from aesa_ep.config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from aesa_ep.ea import (
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    RVGPOConfig,
    SidelobeJammerConfig,
    synthesize_ea_cpi,
)
from aesa_ep.ep import EPConfig
from aesa_ep.geometry import azel_to_uv, uv_to_azel
from aesa_ep.tracker import KinematicEPTracker, extract_detections
from aesa_ep.waveform import generate_pulse


def main() -> int:
    rows: list[tuple[str, str, str, str, bool]] = []
    arr = ArrayConfig(f0_hz=10.0e9, phase_bits=6)
    wf = WaveformConfig()
    radar = RadarConfig(array=arr, waveform=wf)
    T = build_subarray_matrix(arr, 0.0, 0.0)
    pulse = generate_pulse(wf)
    ep_cfg = EPConfig(freq_hop_hz=250.0e6)

    # 1. Sidelobe jammer
    tgt1 = TargetState(
        range_m=7500.0, vr_mps=55.0, az_rad=math.radians(1.0), el_rad=math.radians(-0.6), snr_elem_sample_db=-18.0
    )
    cpi1 = synthesize_ea_cpi(
        radar,
        [tgt1],
        T,
        pulse,
        scenario=JammerScenario(sidelobe=(SidelobeJammerConfig(math.radians(18.2), math.radians(-4.0), 18.0),)),
        rng=np.random.default_rng(101),
    )
    _, tel1_off = extract_detections(radar, T, cpi1, pulse, enable_ep=False)
    det1_on, tel1_on = extract_detections(radar, T, cpi1, pulse, enable_ep=True)
    az1, _ = uv_to_azel(det1_on[0].u, det1_on[0].v)
    ang1 = math.degrees(abs(float(az1) - tgt1.az_rad))
    rows.append(
        ("Sidelobe noise floor", f"+{tel1_off['noise_floor_db']:.2f} dB", f"{tel1_on['noise_floor_db']:+.2f} dB", "on <= 1.5 dB", tel1_on["noise_floor_db"] <= 1.5 and ang1 < 0.15)
    )

    # 2. Mainlobe ISRJ
    cpi2 = synthesize_ea_cpi(
        radar,
        [tgt1],
        T,
        pulse,
        scenario=JammerScenario(isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),)),
        rng=np.random.default_rng(204),
    )
    det2_off, _ = extract_detections(radar, T, cpi2, pulse, enable_ep=False)
    det2_on, tel2_on = extract_detections(radar, T, cpi2, pulse, enable_ep=True)
    r_err2 = abs(det2_on[0].range_m - tgt1.range_m)
    rows.append(
        ("ISRJ false targets", f"{len(det2_off)} dets", f"{len(det2_on)} det ({r_err2:.1f}m)", "1 det & err<6m", tel2_on["isrj_detected"] and len(det2_on) == 1 and r_err2 < 6.0)
    )

    # 3. Cross-Eye + 250 MHz closed-loop hop
    host3 = TargetState(range_m=5000.0, vr_mps=45.0, az_rad=0.0, el_rad=0.0, snr_elem_sample_db=-18.0)
    ce_cfg = CrossEyeConfig(
        baseline_m=14.0, amp_ratio=0.92, phase_rad=math.radians(178.0), jsr_db=32.0, f_cal_hz=10.0e9, path_delay_mismatch_s=2.0e-9
    )
    cpi3a = synthesize_ea_cpi(radar, [host3], T, pulse, scenario=JammerScenario(crosseye=(ce_cfg,)), rng=np.random.default_rng(301))
    det3_off, _ = extract_detections(radar, T, cpi3a, pulse, enable_ep=False)
    det3_on1, tel3_on1 = extract_detections(radar, T, cpi3a, pulse, ep_cfg=ep_cfg, enable_ep=True)
    az3_off = math.degrees(abs(float(uv_to_azel(det3_off[0].u, det3_off[0].v)[0])))
    tracker3 = KinematicEPTracker(5002.0, 45.0, 0.0, 0.0, 10.0e9)
    st3 = tracker3.step(det3_on1, dt_s=0.1, ep_cfg=ep_cfg)
    arr3b = ArrayConfig(f0_hz=st3.next_f0_hz, phase_bits=6)
    T3b = build_subarray_matrix(arr3b, 0.0, 0.0)
    cpi3b = synthesize_ea_cpi(
        RadarConfig(array=arr3b, waveform=wf),
        [TargetState(5000.0 - 4.5, 45.0, 0.0, 0.0, -18.0)],
        T3b,
        pulse,
        scenario=JammerScenario(crosseye=(ce_cfg,)),
        rng=np.random.default_rng(302),
    )
    det3_on2, tel3_on2 = extract_detections(RadarConfig(array=arr3b, waveform=wf), T3b, cpi3b, pulse, ep_cfg=ep_cfg, enable_ep=True)
    st3b = tracker3.step(det3_on2, dt_s=0.1, ep_cfg=ep_cfg)
    az3_on = math.degrees(abs(float(uv_to_azel(st3b.x[2], st3b.x[3])[0])))
    rows.append(
        ("Cross-Eye ang err (hop)", f"{az3_off:.2f} deg", f"{az3_on:.3f} deg", "flag & err<0.15", tel3_on1["crosseye_detected"] and not tel3_on2["crosseye_detected"] and az3_on < 0.15)
    )

    # 4. Synchronized RVGPO track retention
    rv_cfg = RVGPOConfig(jsr_db=14.0, dwell_s=0.2, pulloff_s=0.6, range_pull_rate_mps=50.0, range_pull_accel_mps2=40.0)
    u4, v4 = azel_to_uv(math.radians(0.5), math.radians(-0.3))
    tracker4 = KinematicEPTracker(8000.0, 50.0, float(u4), float(v4), arr.f0_hz)
    rng4 = np.random.default_rng(404)
    max_off_r = 0.0
    max_on_r = 0.0
    for k in range(11):
        t_k = k * 0.1
        r_t = 8000.0 - 50.0 * t_k
        cpi4 = synthesize_ea_cpi(
            radar,
            [TargetState(r_t, 50.0, math.radians(0.5), math.radians(-0.3), -15.0)],
            T,
            pulse,
            scenario=JammerScenario(rvgpo=(rv_cfg,)),
            t_cpi_start_s=t_k,
            rng=rng4,
        )
        d4, _ = extract_detections(radar, T, cpi4, pulse, enable_ep=True)
        max_off_r = max(max_off_r, abs(d4[0].range_m - r_t))
        s4 = tracker4.step(d4, dt_s=0.1)
        max_on_r = max(max_on_r, abs(float(s4.x[0]) - r_t))
    rows.append(
        ("RVGPO max range error", f"{max_off_r:.1f} m", f"{max_on_r:.2f} m", "on < 8.0 m", max_off_r > 15.0 and max_on_r < 8.0)
    )

    # 5. Combined Sidelobe + ISRJ + Cross-Eye closed-loop
    tgt5_az, tgt5_el = math.radians(0.8), math.radians(-0.5)
    u5, v5 = azel_to_uv(tgt5_az, tgt5_el)
    host5 = TargetState(5000.0, 60.0, tgt5_az, tgt5_el, -18.0)
    scen5 = JammerScenario(
        sidelobe=(SidelobeJammerConfig(math.radians(18.2), 0.0, 16.0),),
        isrj=(ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1),),
        crosseye=(ce_cfg,),
    )
    cpi5a = synthesize_ea_cpi(radar, [host5], T, pulse, scenario=scen5, rng=np.random.default_rng(501))
    det5_off, tel5_off = extract_detections(radar, T, cpi5a, pulse, enable_ep=False)
    det5_on1, tel5_on1 = extract_detections(radar, T, cpi5a, pulse, ep_cfg=ep_cfg, enable_ep=True)
    az5_off = math.degrees(abs(float(uv_to_azel(det5_off[0].u, det5_off[0].v)[0]) - tgt5_az)) if det5_off else 99.0
    tracker5 = KinematicEPTracker(5002.0, 60.0, float(u5), float(v5), 10.0e9)
    st5 = tracker5.step(det5_on1, dt_s=0.1, ep_cfg=ep_cfg)
    arr5b = ArrayConfig(f0_hz=st5.next_f0_hz, phase_bits=6)
    wf5b = WaveformConfig(code_type="subpulse_phase", subpulse_phases_rad=ep_cfg.subpulse_phases_rad)
    T5b = build_subarray_matrix(arr5b, 0.0, 0.0)
    p5b = generate_pulse(wf5b)
    cpi5b = synthesize_ea_cpi(
        RadarConfig(array=arr5b, waveform=wf5b),
        [TargetState(5000.0 - 6.0, 60.0, tgt5_az, tgt5_el, -18.0)],
        T5b,
        p5b,
        scenario=scen5,
        rng=np.random.default_rng(502),
    )
    det5_on2, tel5_on2 = extract_detections(RadarConfig(array=arr5b, waveform=wf5b), T5b, cpi5b, p5b, ep_cfg=ep_cfg, enable_ep=True)
    st5b = tracker5.step(det5_on2, dt_s=0.1, ep_cfg=ep_cfg)
    az5_on = math.degrees(abs(float(uv_to_azel(st5b.x[2], st5b.x[3])[0]) - tgt5_az))
    rows.append(
        ("Combined EA -> 2-CPI EP", f"{az5_off:.2f} deg", f"{az5_on:.3f} deg", "err < 0.20 deg", tel5_off["noise_floor_db"] > 15.0 and tel5_on1["isrj_detected"] and not tel5_on2["crosseye_detected"] and az5_on < 0.20)
    )

    print(f"{'Scenario':<25} | {'EP OFF':>13} | {'EP ON':>15} | {'Criterion':>16} | {'Status'}")
    print("-" * 86)
    all_ok = True
    for name, off_s, on_s, crit, ok in rows:
        all_ok = all_ok and ok
        print(f"{name:<25} | {off_s:>13} | {on_s:>15} | {crit:>16} | {'PASS' if ok else 'FAIL'}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
