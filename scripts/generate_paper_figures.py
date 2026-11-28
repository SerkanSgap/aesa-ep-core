"""Generate all 6 publication-grade PDF 1.4 and SVG figures from paper_results.json."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aesa_ep.paper_plots import Axes2D, VectorCanvas, draw_colorbar  # noqa: E402
from aesa_ep.report import colormap_viridis  # noqa: E402


NAVY = "#1B365D"
CRIMSON = "#B22222"
TEAL = "#0072B2"
AMBER = "#C85A00"
GREEN = "#1E7F43"
SLATE = "#475569"


def _draw_box(
    c: VectorCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    sub1: str,
    sub2: str = "",
    fill: str = "#F8FAFC",
    stroke: str = "#1E293B",
) -> None:
    c.rect(x, y, w, h, fill=fill, stroke=stroke, stroke_width=0.8, rx=3.0)
    if sub2:
        c.text(x + 0.5 * w, y + 12.5, title, size=7.2, anchor="middle", bold=True, color="#0F172A")
        c.text(x + 0.5 * w, y + 23.5, sub1, size=6.4, anchor="middle", color="#334155")
        c.text(x + 0.5 * w, y + 33.5, sub2, size=6.4, anchor="middle", color="#334155")
    else:
        c.text(x + 0.5 * w, y + 14.5, title, size=7.2, anchor="middle", bold=True, color="#0F172A")
        c.text(x + 0.5 * w, y + 27.5, sub1, size=6.4, anchor="middle", color="#334155")


def build_fig1_architecture(out_dir: Path) -> None:
    c = VectorCanvas(516.0, 194.0)
    c.text(258.0, 12.0, "Sub-Arrayed 16-Channel AESA Deterministic EP and JDL-STAP Architecture", size=8.6, anchor="middle", bold=True)

    # Top main chain (y=22..64)
    _draw_box(c, 10, 22, 82, 42, "Subarray Front End", "256 -> 16 (6-bit T)", "z_sub in C^(16xMxK)", fill="#EEF2FF", stroke=NAVY)
    _draw_box(c, 108, 22, 92, 42, "Censored LCMV", "Top-15% P_fast Excl.", "3-Constr. [a, da_u, da_v]", fill="#F0FDF4", stroke=GREEN)
    _draw_box(c, 216, 22, 94, 42, "Doppler + ISRJ EP", "Pulse-Support Mask", "Masked OMP & +/-5 Prop", fill="#F0FDF4", stroke=GREEN)
    _draw_box(c, 326, 22, 84, 42, "2D CA-CFAR & Mono.", "Pfa=1e-6, Sub-Bin Int.", "(R, v_r, u, v, Im(M))", fill="#F8FAFC", stroke=SLATE)
    _draw_box(c, 426, 22, 80, 42, "4-State EP Tracker", "Kalman + d^2 <= 25", "RVGPO Gate & Coast", fill="#FFF7ED", stroke=AMBER)

    c.arrow(92, 43, 108, 43, color=NAVY)
    c.arrow(200, 43, 216, 43, color=GREEN)
    c.arrow(310, 43, 326, 43, color=SLATE)
    c.arrow(410, 43, 426, 43, color=AMBER)

    # Bottom row (y=86..128)
    _draw_box(c, 10, 86, 82, 42, "3x16 AMF JDL-STAP", "Look-Down Clutter", "48-DOF Post-Doppler", fill="#ECFEFF", stroke=TEAL)
    _draw_box(c, 108, 86, 92, 42, "Subspace Projection", "U_J (lambda > 4 sigma^2)", "P_perp = I - U_J U_J^H", fill="#F0FDF4", stroke=GREEN)
    _draw_box(c, 216, 86, 94, 42, "Cross-Eye Detector", "|Im(M)| > tau_im OR", "rho_wf(P_perp z) > 0.05", fill="#FEF2F2", stroke=CRIMSON)
    _draw_box(c, 326, 86, 84, 42, "Closed-Loop Agility", "f0 Hop (+250 MHz)", "16-Subpulse Phase", fill="#FFF7ED", stroke=AMBER)

    # Vertical / routed interconnections
    c.arrow(51, 64, 51, 86, color=TEAL)
    # JDL-STAP to CA-CFAR (routed neatly below main line at y=74)
    c.polyline([92, 100, 100, 320, 320, 326], [107, 107, 74, 74, 54, 54], color=TEAL, width=0.8, dash=(3.0, 2.0))
    c.arrow(319, 54, 326, 54, color=TEAL, width=0.8)
    c.text(235, 70.5, "Look-down AMF RD bypass", size=6.0, anchor="middle", color=TEAL)

    # LCMV cov -> P_perp -> Cross-Eye -> CA-CFAR / Tracker
    c.arrow(154, 64, 154, 86, color=GREEN)
    c.text(158, 82, "R_hat", size=6.0, color=GREEN)
    c.arrow(200, 107, 216, 107, color=CRIMSON)
    c.arrow(368, 64, 368, 86, color=CRIMSON)
    c.polyline([310, 318, 318, 368], [107, 107, 146, 146], color=CRIMSON, width=0.8)
    # Cross-Eye flag to tracker bottom
    c.polyline([466, 466, 410], [64, 107, 107], color=AMBER, width=0.9)
    c.arrow(420, 107, 410, 107, color=AMBER)
    c.text(469, 86, "CE/ISRJ", size=6.2, color=AMBER)
    c.text(469, 94, "Flags", size=6.2, color=AMBER)

    # Bottom feedback bus to Tx waveform / array (y=158)
    c.polyline([368, 368, 51, 51], [128, 162, 162, 134], color=AMBER, width=1.0, dash=(4.0, 2.5))
    # Route up to Tx side of Subarray Front End cleanly along left margin x=5
    c.polyline([326, 318, 4, 4, 10], [116, 174, 174, 43, 43], color=AMBER, width=0.95, dash=(4.0, 2.0))
    c.arrow(4, 43, 10, 43, color=AMBER)
    c.text(190, 184, "Next-CPI Waveform & Agility Commands (f0 Hop, 16-Subpulse Code, 3-PRF Stagger, Golay)", size=6.6, anchor="middle", color=AMBER)

    c.save_pair(out_dir / "fig1_architecture")


def build_fig2_sidelobe(data: dict, out_dir: Path) -> None:
    c = VectorCanvas(516.0, 195.0)
    pat = data["exp2_sidelobe"]["pattern_slice"]
    az = np.asarray(pat["az_deg"], dtype=np.float64)
    p_off = np.asarray(pat["unadapted_db"], dtype=np.float64)
    p_0 = np.asarray(pat["lcmv_0pct_db"], dtype=np.float64)
    p_25 = np.asarray(pat["lcmv_25pct_db"], dtype=np.float64)

    ax1 = Axes2D(c, 42, 24, 198, 132, (-45.0, 45.0), (-70.0, 5.0))
    ax1.draw_frame("(a) Azimuth Pattern Cut (el = -4.0 deg)", "Azimuth (deg)", "Normalized Gain (dB)", [-40, -20, 0, 20, 40], [-60, -45, -30, -15, 0])
    # Jammer vertical line
    jx = ax1.sx(18.2)
    c.begin_clip(ax1.x, ax1.y, ax1.w, ax1.h)
    c.line(jx, ax1.y, jx, ax1.y + ax1.h, color=CRIMSON, width=0.75, dash=(3.0, 2.0))
    c.end_clip()
    c.text(jx + 3.0, ax1.y + 12.0, "Jammer 18.2 deg", size=6.6, color=CRIMSON)
    ax1.plot_line(az, p_off, color=SLATE, width=0.95, dash=(3.0, 2.0))
    ax1.plot_line(az, p_0, color=NAVY, width=1.15)
    ax1.plot_line(az, p_25, color=TEAL, width=1.0, dash=(5.0, 2.0))
    ax1.draw_legend(
        [("Unadapted", SLATE, (3.0, 2.0), None), ("LCMV (0% fail)", NAVY, None, None), ("LCMV (25% fail)", TEAL, (5.0, 2.0), None)],
        loc="tl",
        box_w=86.0,
    )

    # Panel (b): Angle RMSE vs JNR for T/R fail 0%, 10%, 25%
    rows = data["exp2_sidelobe"]["table"]
    n_tr = data["meta"]["trials"]
    jnrs = sorted({float(r["jnr_elem_db"]) for r in rows})
    ax2 = Axes2D(c, 294, 24, 204, 132, (-2.0, 32.0), (0.0, 0.35))
    ax2.draw_frame(f"(b) Monopulse Angle RMSE vs. JNR (N={n_tr})", "Element JNR (dB)", "Angle RMSE (deg)", [0, 10, 20, 30], [0.0, 0.1, 0.2, 0.3], yfmt="{:.2f}")

    style_map = {
        0.0: ("LCMV EP (0% fail)", NAVY, None, "o"),
        0.1: ("LCMV EP (10% fail)", TEAL, (4.0, 2.0), "^"),
        0.25: ("LCMV EP (25% fail)", AMBER, (2.0, 2.0), "s"),
    }
    leg_items = []
    for ff, (lbl, col, dash, mkr) in style_map.items():
        sub = sorted([r for r in rows if abs(float(r["tr_fail_frac"]) - ff) < 1e-6], key=lambda x: x["jnr_elem_db"])
        xs = [float(r["jnr_elem_db"]) for r in sub]
        ys = [float(r["ep_on_ang_rmse_deg"]) for r in sub]
        es = [float(r["ep_on_ang_std_deg"]) for r in sub]
        ax2.plot_line(xs, ys, color=col, width=1.15, dash=dash, marker=mkr, yerr=es)
        leg_items.append((lbl, col, dash, mkr))

    # Plot EP OFF detected points (at JNR=0, 10 dB where Pd > 0)
    off_pts = [r for r in rows if abs(float(r["tr_fail_frac"])) < 1e-6 and r["ep_off_ang_rmse_deg"] is not None]
    off_xs = [float(r["jnr_elem_db"]) for r in off_pts]
    off_ys = [float(r["ep_off_ang_rmse_deg"]) for r in off_pts]
    if off_xs:
        ax2.plot_line(off_xs, off_ys, color=CRIMSON, width=1.1, dash=(3.0, 2.0), marker="d")
    leg_items.append(("EP OFF (Pd=0 at >=20dB)", CRIMSON, (3.0, 2.0), "d"))
    ax2.draw_legend(leg_items, loc="tr", box_w=118.0)

    c.save_pair(out_dir / "fig2_lcmv_sidelobe_tr")


def _draw_rd_heatmap(
    c: VectorCanvas,
    mat_db: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    vmin: float,
    vmax: float,
    title: str,
    r_ticks_km: list[float],
    r_lim_km: tuple[float, float],
    v_ticks: list[float],
    v_lim: tuple[float, float],
    show_ylabel: bool = True,
) -> None:
    norm = (np.flipud(mat_db) - vmin) / max(vmax - vmin, 1e-9)
    rgb = colormap_viridis(norm)
    c.image_rgb(rgb, x, y, w, h)
    c.rect(x, y, w, h, fill=None, stroke="#1A202C", stroke_width=0.7)
    c.text(x + 0.5 * w, y - 5.5, title, size=7.6, anchor="middle", bold=True, color="#0F172A")
    for rk in r_ticks_km:
        px = x + ((rk - r_lim_km[0]) / (r_lim_km[1] - r_lim_km[0])) * w
        c.line(px, y + h, px, y + h + 2.2, color="#1A202C", width=0.6)
        c.text(px, y + h + 9.5, f"{rk:.1f}", size=6.8, anchor="middle", color="#334155")
    for vt in v_ticks:
        py = y + (1.0 - (vt - v_lim[0]) / (v_lim[1] - v_lim[0])) * h
        c.line(x - 2.2, py, x, py, color="#1A202C", width=0.6)
        if show_ylabel:
            c.text(x - 4.0, py + 2.2, f"{vt:.0f}", size=6.8, anchor="end", color="#334155")
    c.text(x + 0.5 * w, y + h + 20.0, "Range (km)", size=7.6, anchor="middle", color="#1E293B")
    if show_ylabel:
        c.text(x - 24.0, y + 0.5 * h, "Velocity (m/s)", size=7.6, anchor="middle", color="#1E293B", rotate_deg=-90.0)


def build_fig3_isrj(data: dict, out_dir: Path) -> None:
    c = VectorCanvas(516.0, 205.0)
    snap = data["exp3_isrj"]["snapshot"]
    r_km = snap["range_km"]
    v_ax = snap["vel_mps"]
    m_off = np.asarray(snap["off_db"], dtype=np.float64)
    m_on = np.asarray(snap["on_db"], dtype=np.float64)
    r_lim = (float(r_km[0]), float(r_km[-1]))
    v_lim = (float(v_ax[0]), float(v_ax[-1]))

    _draw_rd_heatmap(
        c, m_off, 36, 26, 92, 134, 0.0, 50.0, "(a1) EP OFF (JSR=25 dB, 3x)",
        [6.8, 7.5, 8.2], r_lim, [-60, -30, 0, 30, 60], v_lim, show_ylabel=True,
    )
    _draw_rd_heatmap(
        c, m_on, 136, 26, 92, 134, 0.0, 50.0, "(a2) Proposed OMP EP ON",
        [6.8, 7.5, 8.2], r_lim, [-60, -30, 0, 30, 60], v_lim, show_ylabel=False,
    )
    draw_colorbar(c, 232, 26, 7, 134, 0.0, 50.0, label="dB")

    # Panel (b): 4-way ablation mean false detections on hardest 0.5 us, 3x mode (plus 1.0 us 1x M4)
    rows = [r for r in data["exp3_isrj"]["ablation"] if abs(r["slice_width_us"] - 0.5) < 1e-6 and r["n_repeats"] == 3]
    rows.sort(key=lambda x: x["jsr_db"])
    jsrs = [float(r["jsr_db"]) for r in rows]
    n_tr = data["meta"]["trials"]

    y_max = max(12.0, max(float(r["M1_unadapted_false_mean"]) for r in rows) * 1.2)
    ax2 = Axes2D(c, 304, 26, 196, 134, (4.0, 26.0), (0.0, y_max))
    yticks = [round(y_max * k / 4.0) for k in range(5)]
    ax2.draw_frame(f"(b) False Alarms vs. JSR (0.5 us, 3x, N={n_tr})", "ISRJ JSR (dB)", "Mean False Detections / CPI", [5, 10, 15, 20, 25], yticks)

    specs = [
        ("M1 Unadapted MF", "M1_unadapted", CRIMSON, (3.0, 2.0), "s"),
        ("M2 Naive Blanking", "M2_naive", AMBER, (5.0, 2.0), "d"),
        ("M3 Pulse-Supp. LS-MMF", "M3_lsmmf", TEAL, (2.0, 2.0), "^"),
        ("M4 Proposed Masked OMP", "M4_proposed", NAVY, None, "o"),
    ]
    for _, key, col, dash, mkr in specs:
        ys = [float(r[f"{key}_false_mean"]) for r in rows]
        es = [float(r[f"{key}_false_std"]) for r in rows]
        ax2.plot_line(jsrs, ys, color=col, width=1.2, dash=dash, marker=mkr, yerr=es)
    ax2.draw_legend([(lbl, col, dash, mkr) for lbl, _, col, dash, mkr in specs], loc="tl", box_w=116.0)

    c.save_pair(out_dir / "fig3_isrj_ablation")


def build_fig4_crosseye(data: dict, out_dir: Path) -> None:
    c = VectorCanvas(516.0, 195.0)
    hrows = data["exp4_crosseye"]["phi180_horizon"]
    ax1 = Axes2D(c, 42, 24, 198, 132, (1.8, 7.7), (0.0, 0.20))
    ax1.draw_frame("(a) Exact phi=180 deg Wavefront Horizon", "Target Range (km)", "Wavefront Residual rho_wf", [2, 3, 4, 5, 6, 7], [0.0, 0.05, 0.10, 0.15, 0.20], yfmt="{:.2f}")

    c.begin_clip(ax1.x, ax1.y, ax1.w, ax1.h)
    py_th = ax1.sy(0.05)
    c.line(ax1.x, py_th, ax1.x + ax1.w, py_th, color=CRIMSON, width=0.85, dash=(4.0, 2.0))
    c.end_clip()
    c.text(ax1.x + ax1.w - 4.0, py_th - 4.0, "Threshold = 0.05", size=6.6, anchor="end", color=CRIMSON)

    for base_m, lbl, col, dash, mkr in ((16.0, "b = 16 m", NAVY, None, "o"), (14.0, "b = 14 m", TEAL, (4.0, 2.0), "^")):
        sub = sorted([r for r in hrows if abs(r["baseline_m"] - base_m) < 1e-6], key=lambda x: x["range_m"])
        xs = [float(r["range_m"]) / 1000.0 for r in sub]
        ys = [float(r["wf_residual_mean"]) for r in sub]
        es = [float(r["wf_residual_std"]) for r in sub]
        ax1.plot_line(xs, ys, color=col, width=1.15, dash=dash, marker=mkr, yerr=es)

    # Annotate P_perp coupling result from Part 4A inside top-right
    p4a = data["exp4_crosseye"]["coupled_pperp_ablation"]
    pt_row = next(r for r in p4a if "Point Target" in r["condition"])
    c.rect(ax1.x + 86, ax1.y + 8, 106, 33, fill="#F8FAFC", stroke="#CBD5E1", stroke_width=0.6)
    c.text(ax1.x + 90, ax1.y + 18, "Point Tgt + 18 dB SL:", size=6.4, bold=True, color="#0F172A")
    c.text(ax1.x + 90, ax1.y + 27.5, f"Unproj: {pt_row['unproj_wf_res_mean']:.3f} ({pt_row['unproj_trigger_rate']*100:.0f}% FA)", size=6.3, color=CRIMSON)
    c.text(ax1.x + 90, ax1.y + 37, f"P_perp: {pt_row['proj_wf_res_mean']:.4f} ({pt_row['proj_trigger_rate']*100:.0f}% FA)", size=6.3, color=GREEN)
    ax1.draw_legend([("b = 16 m (phi=180)", NAVY, None, "o"), ("b = 14 m (phi=180)", TEAL, (4.0, 2.0), "^")], loc="bl", box_w=92.0)

    # Panel (b): 2-CPI agility sweep
    arows = data["exp4_crosseye"]["agility_sweep"]
    n_tr = data["meta"]["trials"]
    y_max = max(2.2, max(float(r["ep_off_ang_rmse_deg"]) for r in arows) * 1.15)
    ax2 = Axes2D(c, 294, 24, 204, 132, (19.0, 37.0), (0.0, y_max))
    yticks2 = [round(y_max * k / 4.0, 1) for k in range(5)]
    ax2.draw_frame(f"(b) 2-CPI Cross-Eye Angle RMSE (N={n_tr})", "Cross-Eye JSR (dB)", "Angle RMSE (deg)", [20, 26, 32, 36], yticks2, yfmt="{:.1f}")

    # Plot EP OFF at 2.0 ns, plus CPI-1 coast and CPI-2 hop at 0.0, 0.5, 2.0 ns
    sub20 = sorted([r for r in arows if abs(r["path_delay_mismatch_ns"] - 2.0) < 1e-6], key=lambda x: x["jsr_db"])
    jsrs = [float(r["jsr_db"]) for r in sub20]
    ax2.plot_line(jsrs, [float(r["ep_off_ang_rmse_deg"]) for r in sub20], color=CRIMSON, width=1.2, dash=(3.0, 2.0), marker="d", yerr=[float(r["ep_off_ang_std_deg"]) for r in sub20])
    ax2.plot_line(jsrs, [float(r["cpi1_coast_rmse_deg"]) for r in sub20], color=SLATE, width=1.1, dash=(5.0, 2.0), marker="s")
    for mm, lbl, col, dash, mkr in (
        (0.0, "CPI-2 Hop (0.0 ns)", AMBER, (2.0, 2.0), "^"),
        (0.5, "CPI-2 Hop (0.5 ns)", TEAL, (4.0, 2.0), "s"),
        (2.0, "CPI-2 Hop (2.0 ns)", NAVY, None, "o"),
    ):
        sub_m = sorted([r for r in arows if abs(r["path_delay_mismatch_ns"] - mm) < 1e-6], key=lambda x: x["jsr_db"])
        ax2.plot_line([float(r["jsr_db"]) for r in sub_m], [float(r["cpi2_hop_rmse_deg"]) for r in sub_m], color=col, width=1.15, dash=dash, marker=mkr)

    ax2.draw_legend(
        [
            ("EP OFF (unadapted)", CRIMSON, (3.0, 2.0), "d"),
            ("CPI-1 Coast", SLATE, (5.0, 2.0), "s"),
            ("CPI-2 Hop (0.0 ns)", AMBER, (2.0, 2.0), "^"),
            ("CPI-2 Hop (0.5 ns)", TEAL, (4.0, 2.0), "s"),
            ("CPI-2 Hop (2.0 ns)", NAVY, None, "o"),
        ],
        loc="tl",
        box_w=104.0,
    )
    c.save_pair(out_dir / "fig4_crosseye_coupled")


def build_fig5_rvgpo(data: dict, out_dir: Path) -> None:
    c = VectorCanvas(252.0, 212.0)
    traj = data["exp5_rvgpo"]["trajectory"]
    ts = np.asarray(traj["t_s"], dtype=np.float64)
    r_t = np.asarray(traj["r_true_m"], dtype=np.float64)
    r_u = np.asarray(traj["r_unguarded_m"], dtype=np.float64)
    r_e = np.asarray(traj["r_ep_m"], dtype=np.float64)
    v_t = np.asarray(traj["v_true_mps"], dtype=np.float64)
    v_u = np.asarray(traj["v_unguarded_mps"], dtype=np.float64)
    v_e = np.asarray(traj["v_ep_mps"], dtype=np.float64)

    r_lo = min(float(np.min(r_t)), float(np.min(r_e))) - 10.0
    r_hi = max(float(np.max(r_u)), float(np.max(r_t))) + 15.0
    ax1 = Axes2D(c, 46, 22, 194, 68, (0.0, 1.0), (r_lo, r_hi))
    ax1.draw_frame("(a) Synchronized RVGPO Range Pull-Off", "", "Range (m)", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], list(np.linspace(round(r_lo, -1), round(r_hi, -1), 4)), xfmt="{:.1f}")
    ax1.plot_line(ts, r_u, color=CRIMSON, width=1.15, dash=(3.0, 2.0), marker="s")
    ax1.plot_line(ts, r_t, color=SLATE, width=1.0, dash=(2.0, 2.0))
    ax1.plot_line(ts, r_e, color=NAVY, width=1.25, marker="o")
    ax1.draw_legend([("Unguarded Peak", CRIMSON, (3.0, 2.0), "s"), ("True Host", SLATE, (2.0, 2.0), None), ("Gated EP Track", NAVY, None, "o")], loc="tl", box_w=88.0)

    v_lo = min(float(np.min(v_u)), float(np.min(v_t))) - 10.0
    v_hi = max(float(np.max(v_u)), float(np.max(v_t))) + 15.0
    ax2 = Axes2D(c, 46, 118, 194, 68, (0.0, 1.0), (v_lo, v_hi))
    ax2.draw_frame("(b) Radial Velocity Track Continuity", "Time (s)", "Velocity (m/s)", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], list(np.linspace(round(v_lo, -1), round(v_hi, -1), 4)), xfmt="{:.1f}")
    ax2.plot_line(ts, v_u, color=CRIMSON, width=1.15, dash=(3.0, 2.0), marker="s")
    ax2.plot_line(ts, v_t, color=SLATE, width=1.0, dash=(2.0, 2.0))
    ax2.plot_line(ts, v_e, color=NAVY, width=1.25, marker="o")

    c.save_pair(out_dir / "fig5_rvgpo_trajectory")


def build_fig6_stap(data: dict, out_dir: Path) -> None:
    c = VectorCanvas(516.0, 202.0)
    curves = data["exp6_stap"]["sinr_loss_curves"]
    fd_n = np.asarray(curves["norm_doppler"], dtype=np.float64)
    l_rig = np.asarray(curves["loss_rigid_db"], dtype=np.float64)
    l_icm = np.asarray(curves["loss_icm_db"], dtype=np.float64)

    ax1 = Axes2D(c, 42, 24, 192, 134, (-0.5, 0.5), (-55.0, 5.0))
    ax1.draw_frame("(a) Optimal STAP SINR Loss vs. Doppler", "Normalized Doppler (fd / PRF)", "SINR Loss (dB)", [-0.5, -0.25, 0.0, 0.25, 0.5], [-50, -40, -30, -20, -10, 0], xfmt="{:.2f}")
    ax1.plot_line(fd_n, l_rig, color=NAVY, width=1.25)
    ax1.plot_line(fd_n, l_icm, color=CRIMSON, width=1.1, dash=(4.0, 2.0))
    ax1.draw_legend([("Rigid Clutter (ICM=0)", NAVY, None, None), ("Wind Clutter (ICM=0.5)", CRIMSON, (4.0, 2.0), None)], loc="br", box_w=108.0)

    snap = data["exp6_stap"]["stap_snapshot"]
    r_km = snap["range_km"]
    v_ax = snap["vel_mps"]
    m_conv = np.asarray(snap["conv_db"], dtype=np.float64)
    m_stap = np.asarray(snap["stap_db"], dtype=np.float64)
    r_lim = (float(r_km[0]), float(r_km[-1]))
    v_lim = (float(v_ax[0]), float(v_ax[-1]))

    _draw_rd_heatmap(
        c, m_conv, 286, 24, 96, 134, 0.0, 40.0, "(b1) Conv. Doppler",
        [6.8, 7.5, 8.2], r_lim, [-60, -30, 0, 30, 60], v_lim, show_ylabel=True,
    )
    _draw_rd_heatmap(
        c, m_stap, 390, 24, 96, 134, 0.0, 40.0, "(b2) 3x16 AMF JDL-STAP",
        [6.8, 7.5, 8.2], r_lim, [-60, -30, 0, 30, 60], v_lim, show_ylabel=False,
    )
    # Mark slow target at R=7.5 km, vr=22.0 m/s cleanly on JDL-STAP panel
    tx = 390.0 + ((7.5 - r_lim[0]) / (r_lim[1] - r_lim[0])) * 96.0
    ty = 24.0 + (1.0 - (22.0 - v_lim[0]) / (v_lim[1] - v_lim[0])) * 134.0
    c.rect(tx - 5.0, ty - 5.0, 10.0, 10.0, fill=None, stroke="#FFFFFF", stroke_width=0.9)
    c.text(tx, ty - 8.0, "Tgt", size=6.6, anchor="middle", bold=True, color="#FFFFFF")
    draw_colorbar(c, 491, 24, 7, 134, 0.0, 40.0, label="dB")

    c.save_pair(out_dir / "fig6_stap_lookdown")


def build_fig7_golay_maneuver(v2_data: dict, out_dir: Path, v3_data: dict | None = None) -> None:
    c = VectorCanvas(516.0, 195.0)
    psl = v2_data["part8a_golay"]["psl_vs_doppler"]
    fns = [float(r["fd_norm"]) for r in psl]
    ax1 = Axes2D(c, 42, 24, 198, 132, (0.0, 0.20), (-105.0, -5.0))
    ax1.draw_frame("(a) Passband Worst-Case PSL vs. Doppler", "Residual Doppler Bound (Bd / PRF)", "Worst-Case PSL (dB)", [0.00, 0.05, 0.10, 0.15, 0.20], [-100, -75, -50, -25, -5], xfmt="{:.2f}")

    ax1.plot_line(fns, [max(-100.0, float(r["psl_16chip_db"])) for r in psl], color=CRIMSON, width=1.15, dash=(3.0, 2.0), marker="s")
    ax1.plot_line(fns, [max(-100.0, float(r["psl_golay_alt_db"])) for r in psl], color=AMBER, width=1.1, dash=(5.0, 2.0), marker="^")
    ax1.plot_line(fns, [max(-100.0, float(r["psl_golay_ptm_db"])) for r in psl], color=NAVY, width=1.25, marker="o")
    ax1.plot_line(fns, [max(-100.0, float(r["psl_lfm_taylor_db"])) for r in psl], color=TEAL, width=1.1, dash=(2.0, 2.0))
    ax1.draw_legend(
        [
            ("16-Chip Random Phase", CRIMSON, (3.0, 2.0), "s"),
            ("64-Chip Golay (Alt.)", AMBER, (5.0, 2.0), "^"),
            ("64-Chip Golay (PTM)", NAVY, None, "o"),
            ("Taylor LFM (55 dB)", TEAL, (2.0, 2.0), None),
        ],
        loc="br",
        box_w=108.0,
    )

    turn = v2_data["part8b_maneuver"]["crosseye_turning"]
    row_0ns = sorted([r for r in turn if r["mode"] == "ep_on_0ns_coast"], key=lambda x: x["t_s"])
    row_2ns = sorted([r for r in turn if r["mode"] == "ep_on_2ns_hop"], key=lambda x: x["t_s"])
    ts = [float(r["t_s"]) for r in row_2ns]
    y_max = max(1.6, max(float(r.get("ep_off_ang_mean_deg", 1.3)) for r in row_2ns) * 1.15)
    ax2 = Axes2D(c, 294, 24, 204, 132, (0.08, 0.52), (0.0, y_max))
    yticks2 = [round(y_max * k / 4.0, 2) for k in range(5)]
    ax2.draw_frame(f"(b) 1.5 deg/s Turning Target Cross-Eye (N={v2_data['meta']['trials']})", "Time (s)", "Angle Error Mean (deg)", [0.1, 0.2, 0.3, 0.4, 0.5], yticks2, xfmt="{:.1f}", yfmt="{:.2f}")

    ax2.plot_line(ts, [float(r["ep_off_ang_mean_deg"]) for r in row_2ns], color=CRIMSON, width=1.15, dash=(3.0, 2.0), marker="d", yerr=[float(r["ep_off_ang_std_deg"]) for r in row_2ns])
    ax2.plot_line(ts, [float(r["ang_err_mean_deg"]) for r in row_0ns], color=AMBER, width=1.15, dash=(4.0, 2.0), marker="s", yerr=[float(r["ang_err_std_deg"]) for r in row_0ns])
    leg2 = [
        ("EP OFF (pulled)", CRIMSON, (3.0, 2.0), "d"),
        ("EP ON 4-st (0.0 ns)", AMBER, (4.0, 2.0), "s"),
    ]
    if v3_data is not None and "part9d_sixstate_crosseye" in v3_data:
        row_6st = sorted(v3_data["part9d_sixstate_crosseye"], key=lambda x: x["t_s"])
        ax2.plot_line(
            [float(r["t_s"]) for r in row_6st],
            [float(r["state6_ang_err_mean_deg"]) for r in row_6st],
            color=TEAL,
            width=1.2,
            dash=(2.0, 1.5),
            marker="^",
            yerr=[float(r["state6_ang_err_std_deg"]) for r in row_6st],
        )
        leg2.append(("EP ON 6-st (0.0 ns)", TEAL, (2.0, 1.5), "^"))
    ax2.plot_line(ts, [float(r["ang_err_mean_deg"]) for r in row_2ns], color=NAVY, width=1.25, marker="o", yerr=[float(r["ang_err_std_deg"]) for r in row_2ns])
    leg2.append(("EP ON (2.0 ns + hop)", NAVY, None, "o"))
    ax2.draw_legend(leg2, loc="tl", box_w=108.0)
    c.save_pair(out_dir / "fig7_golay_maneuver")


def build_fig8_multiprf_rt(v3_data: dict, comp_data: dict, out_dir: Path) -> None:
    c = VectorCanvas(516.0, 195.0)
    rows = v3_data["part9a_velocity_sweep"]
    v_trues = [float(r["vr_true_mps"]) for r in rows]
    v_single = [float(r["single_prf_vr_mean_mps"]) for r in rows]
    v_multi = [float(r["multiprf_vr_mean_mps"]) for r in rows]
    e_multi = [float(r["multiprf_vr_std_mps"]) for r in rows]

    ax1 = Axes2D(c, 42, 24, 198, 132, (0.0, 450.0), (-90.0, 460.0))
    ax1.draw_frame(
        f"(a) Multi-PRF Unfolding Under SL+ISRJ (N={v3_data['meta']['trials']})",
        "True Radial Velocity (m/s)",
        "Estimated Velocity (m/s)",
        [0, 100, 200, 300, 400],
        [-75, 0, 150, 300, 450],
    )
    ax1.plot_line([0.0, 450.0], [0.0, 450.0], color=SLATE, width=0.85, dash=(3.0, 2.0))
    ax1.plot_line([0.0, 450.0], [75.0, 75.0], color=AMBER, width=0.7, dash=(2.0, 2.0))
    ax1.plot_line([0.0, 450.0], [-75.0, -75.0], color=AMBER, width=0.7, dash=(2.0, 2.0))
    ax1.plot_line(v_trues, v_single, color=CRIMSON, width=1.15, dash=(3.0, 2.0), marker="s")
    ax1.plot_line(v_trues, v_multi, color=NAVY, width=1.25, marker="o", yerr=e_multi)
    ax1.draw_legend(
        [
            ("Ideal v_est = v_true", SLATE, (3.0, 2.0), None),
            ("Single-PRF (10 kHz)", CRIMSON, (3.0, 2.0), "s"),
            ("3-PRF Staggered EP", NAVY, None, "o"),
        ],
        loc="tl",
        box_w=108.0,
    )

    # Panel (b): Arithmetic & Runtime Acceleration across Pipeline Configurations
    mflops_v2 = float(comp_data["flops_full_cpi"]["stages"]["ep_total_no_stap"]["mflops"])
    mflops_v3_lazy = float(comp_data["flops_v3_lazy_full_scm"]["stages"]["ep_total_no_stap"]["mflops"])
    mflops_v3_rmb = float(comp_data["flops_v3_optimized_rmb512"]["stages"]["ep_total_no_stap"]["mflops"])
    # Compare v2 unoptimized host timing (226.80 ms) vs measured v3 timings
    ms_v2_ref = 226.80
    ms_v3_lazy = float(comp_data["timings_ms"]["ep_on_end_to_end"]["mean"])
    ms_v3_rmb = float(comp_data["timings_ms"]["ep_on_rmb512_fast"]["mean"])

    ax2 = Axes2D(c, 294, 24, 178, 132, (0.0, 3.0), (0.0, 800.0))
    ax2.draw_frame("(b) EP Arithmetic & Host Latency Speedup", "", "EP Workload (MFLOPs / CPI)", [], [0, 200, 400, 600, 800])
    cats = ["v2 Full-SCM", "v3 Lazy+CFAR", "v3 + RMB-512"]
    xs_c = [0.5, 1.5, 2.5]
    m_vals = [mflops_v2, mflops_v3_lazy, mflops_v3_rmb]
    ms_vals = [ms_v2_ref, ms_v3_lazy, ms_v3_rmb]
    ms_scale = 800.0 / 250.0

    for x_pos, cat, mf, tms in zip(xs_c, cats, m_vals, ms_vals):
        cx = ax2.sx(x_pos)
        c.text(cx, ax2.y + ax2.h + 11.0, cat, size=6.6, anchor="middle", color="#0F172A")
        y0 = ax2.sy(0.0)
        y_mf = ax2.sy(mf)
        y_ms = ax2.sy(min(790.0, tms * ms_scale))
        c.rect(cx - 20.0, y_mf, 18.0, y0 - y_mf, fill=NAVY, stroke="#0F172A", stroke_width=0.5)
        c.rect(cx + 2.0, y_ms, 18.0, y0 - y_ms, fill=TEAL, stroke="#0F172A", stroke_width=0.5)
        c.text(cx - 11.0, y_mf - 3.0, f"{mf:.0f}", size=6.1, anchor="middle", bold=True, color=NAVY)
        c.text(cx + 11.0, y_ms - 3.0, f"{tms:.0f}ms", size=6.1, anchor="middle", bold=True, color=TEAL)

    # Right-axis CPU ms ticks and vertically rotated axis title safely inside 516 pt canvas
    for tv in (0, 125, 250):
        yy = ax2.sy(tv * ms_scale)
        c.text(ax2.x + ax2.w + 4.0, yy + 2.5, f"{tv}", size=6.6, anchor="start", color=TEAL)
    c.text(ax2.x + ax2.w + 29.0, ax2.y + 0.5 * ax2.h, "Host CPU Latency (ms)", size=7.2, anchor="middle", rotate_deg=90.0, color=TEAL)

    c.rect(ax2.x + 80, ax2.y + 5, 93, 25, fill="#FFFFFF", stroke="#CBD5E1", stroke_width=0.6)
    c.rect(ax2.x + 85, ax2.y + 10, 9, 6, fill=NAVY, stroke="#0F172A", stroke_width=0.4)
    c.text(ax2.x + 97, ax2.y + 15.5, "MFLOPs / CPI", size=6.3, color="#0F172A")
    c.rect(ax2.x + 85, ax2.y + 20, 9, 6, fill=TEAL, stroke="#0F172A", stroke_width=0.4)
    c.text(ax2.x + 97, ax2.y + 25.5, "Host CPU (ms)", size=6.3, color=TEAL)

    c.save_pair(out_dir / "fig8_multiprf_rt")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate IEEE paper figures (PDF + SVG).")
    parser.add_argument("--data", type=Path, default=ROOT / "paper" / "data" / "paper_results.json")
    parser.add_argument("--v2-data", type=Path, default=ROOT / "paper" / "data" / "exp8_v2_extensions.json")
    parser.add_argument("--v3-data", type=Path, default=ROOT / "paper" / "data" / "exp9_v3_multiprf.json")
    parser.add_argument("--comp-data", type=Path, default=ROOT / "paper" / "data" / "exp7_complexity.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper" / "figures")
    args = parser.parse_args()

    with args.data.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    build_fig1_architecture(args.out_dir)
    build_fig2_sidelobe(data, args.out_dir)
    build_fig3_isrj(data, args.out_dir)
    build_fig4_crosseye(data, args.out_dir)
    build_fig5_rvgpo(data, args.out_dir)
    build_fig6_stap(data, args.out_dir)
    v3_data = None
    if args.v3_data.exists():
        with args.v3_data.open("r", encoding="utf-8") as fh:
            v3_data = json.load(fh)
    count = 6
    if args.v2_data.exists():
        with args.v2_data.open("r", encoding="utf-8") as fh:
            v2_data = json.load(fh)
        build_fig7_golay_maneuver(v2_data, args.out_dir, v3_data=v3_data)
        count += 1
    if v3_data is not None and args.comp_data.exists():
        with args.comp_data.open("r", encoding="utf-8") as fh:
            comp_data = json.load(fh)
        build_fig8_multiprf_rt(v3_data, comp_data, args.out_dir)
        count += 1
    print(f"Generated {count} PDF+SVG figure pairs in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
