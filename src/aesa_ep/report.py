"""Zero-dependency scientific HTML5 + inline SVG + lossless PNG test report generator."""

from __future__ import annotations

import base64
from dataclasses import asdict
import html
import json
import math
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np
from scipy.fft import fft, fftshift

from .array import array_pattern_uv, build_subarray_matrix, monopulse_weights
from .benchmark import (
    StressReport,
    sweep_crosseye_agility,
    sweep_isrj_jsr_duty,
    sweep_rvgpo_engagement,
    sweep_sidelobe_tr_degradation,
)
from .clutter import (
    ClutterConfig,
    analytical_clutter_covariance,
    clutter_depression_sin_cos,
    synthesize_clutter_cpi,
)
from .config import ArrayConfig, RadarConfig, TargetState, WaveformConfig
from .ea import (
    CrossEyeConfig,
    ISRJConfig,
    JammerScenario,
    SidelobeJammerConfig,
    synthesize_ea_cpi,
)
from .ep import (
    EPConfig,
    apply_isrj_ep,
    detect_and_mitigate_isrj_slice,
    estimate_interference_covariance,
    lcmv_monopulse_weights,
)
from .geometry import azel_to_uv
from .processing import (
    _doppler_window,
    complex_monopulse_ratio,
    form_monopulse_cubes,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from .stap import STAPConfig, jdl_stap_rd_map, optimal_stap_sinr_loss
from .waveform import generate_pulse


_VIRIDIS_STOPS = np.array(
    [
        [68, 1, 84],
        [72, 24, 106],
        [71, 45, 123],
        [65, 68, 135],
        [56, 89, 140],
        [46, 109, 142],
        [37, 128, 142],
        [31, 146, 140],
        [33, 165, 133],
        [53, 183, 121],
        [86, 198, 103],
        [127, 211, 78],
        [173, 220, 48],
        [218, 227, 25],
        [253, 231, 37],
    ],
    dtype=np.float64,
)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)


def encode_png_rgb(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array into an uncompressed-filter RGB PNG stream."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB array, got shape {arr.shape}.")
    height, width, _ = arr.shape
    raw_rows = np.hstack(
        [np.zeros((height, 1), dtype=np.uint8), arr.reshape(height, width * 3)]
    ).tobytes()
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def colormap_viridis(norm: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] array to (..., 3) uint8 Viridis RGB."""
    t = np.clip(np.asarray(norm, dtype=np.float64), 0.0, 1.0)
    idx_grid = np.linspace(0.0, 1.0, len(_VIRIDIS_STOPS))
    channels = [
        np.interp(t, idx_grid, _VIRIDIS_STOPS[:, ch]) for ch in range(3)
    ]
    return np.clip(np.round(np.stack(channels, axis=-1)), 0.0, 255.0).astype(np.uint8)


def _nice_ticks(lo: float, hi: float, n_ticks: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    return list(np.linspace(lo, hi, n_ticks))


def _fmt_tick(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    if abs(val) >= 100.0:
        return f"{val:.0f}"
    if abs(val) >= 1.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def svg_line_plot(
    series: list[dict[str, Any]],
    x_label: str,
    y_label: str,
    title: str,
    width: int = 620,
    height: int = 265,
    x_lim: tuple[float, float] | None = None,
    y_lim: tuple[float, float] | None = None,
    vlines: list[tuple[float, str, str]] | None = None,
    shaded_x: list[tuple[float, float]] | None = None,
) -> str:
    """Render multi-series scientific SVG line plot."""
    m_left, m_right, m_top, m_bot = 62, 18, 28, 42
    pw = width - m_left - m_right
    ph = height - m_top - m_bot

    all_x = np.concatenate([np.asarray(s["x"], dtype=np.float64) for s in series])
    all_y = np.concatenate([np.asarray(s["y"], dtype=np.float64) for s in series])
    x0, x1 = x_lim if x_lim is not None else (float(np.min(all_x)), float(np.max(all_x)))
    y0, y1 = y_lim if y_lim is not None else (float(np.min(all_y)), float(np.max(all_y)))
    if x1 <= x0:
        x1 = x0 + 1.0
    if y1 <= y0:
        y1 = y0 + 1.0

    def sx(xv: float) -> float:
        return m_left + ((xv - x0) / (x1 - x0)) * pw

    def sy(yv: float) -> float:
        return m_top + (1.0 - (yv - y0) / (y1 - y0)) * ph

    clip_id = f"clip_{abs(hash((title, len(series), x0, y0))) % 10_000_000}"
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" class="fig-svg">',
        f'<defs><clipPath id="{clip_id}"><rect x="{m_left}" y="{m_top}" width="{pw}" height="{ph}"/></clipPath></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{m_left + pw / 2:.1f}" y="17" text-anchor="middle" class="svg-title">{html.escape(title)}</text>',
    ]

    if shaded_x:
        parts.append(f'<g clip-path="url(#{clip_id})">')
        for a, b in shaded_x:
            xa = sx(max(a, x0))
            xb = sx(min(b, x1))
            if xb > xa:
                parts.append(
                    f'<rect x="{xa:.2f}" y="{m_top}" width="{xb - xa:.2f}" height="{ph}" fill="#fee2e2" opacity="0.65"/>'
                )
        parts.append("</g>")

    for xt in _nice_ticks(x0, x1, 6):
        px = sx(xt)
        parts.append(
            f'<line x1="{px:.1f}" y1="{m_top}" x2="{px:.1f}" y2="{m_top + ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{m_top + ph + 15}" text-anchor="middle" class="svg-tick">{html.escape(_fmt_tick(xt))}</text>'
        )
    for yt in _nice_ticks(y0, y1, 5):
        py = sy(yt)
        parts.append(
            f'<line x1="{m_left}" y1="{py:.1f}" x2="{m_left + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{m_left - 6}" y="{py + 3.5:.1f}" text-anchor="end" class="svg-tick">{html.escape(_fmt_tick(yt))}</text>'
        )

    if vlines:
        parts.append(f'<g clip-path="url(#{clip_id})">')
        for vx, col, lbl in vlines:
            px = sx(vx)
            parts.append(
                f'<line x1="{px:.1f}" y1="{m_top}" x2="{px:.1f}" y2="{m_top + ph}" stroke="{col}" stroke-width="1.1" stroke-dasharray="4,3"/>'
            )
            if lbl:
                parts.append(
                    f'<text x="{px + 4:.1f}" y="{m_top + 13}" class="svg-note" fill="{col}">{html.escape(lbl)}</text>'
                )
        parts.append("</g>")

    parts.append(f'<g clip-path="url(#{clip_id})">')
    for s in series:
        xs = np.asarray(s["x"], dtype=np.float64)
        ys = np.asarray(s["y"], dtype=np.float64)
        pts = " ".join(f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(xs, ys))
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        sw = s.get("width", 1.5)
        parts.append(
            f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{sw}"{dash} points="{pts}"/>'
        )
    parts.append("</g>")

    parts.append(
        f'<rect x="{m_left}" y="{m_top}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{m_left + pw / 2:.1f}" y="{height - 6}" text-anchor="middle" class="svg-axis">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="15" y="{m_top + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 15 {m_top + ph / 2:.1f})" class="svg-axis">{html.escape(y_label)}</text>'
    )

    # Framed legend top-right inside plot
    leg_w = max(130, max(len(str(s["label"])) for s in series) * 6 + 34)
    leg_h = 10 + len(series) * 15
    lx = m_left + pw - leg_w - 8
    ly = m_top + 8
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{leg_w}" height="{leg_h}" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.8"/>'
    )
    for idx, s in enumerate(series):
        yy = ly + 13 + idx * 15
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        parts.append(
            f'<line x1="{lx + 7}" y1="{yy - 3}" x2="{lx + 23}" y2="{yy - 3}" stroke="{s["color"]}" stroke-width="1.6"{dash}/>'
        )
        parts.append(
            f'<text x="{lx + 28}" y="{yy}" class="svg-legend">{html.escape(str(s["label"]))}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def svg_scatter_plot(
    groups: list[dict[str, Any]],
    x_label: str,
    y_label: str,
    title: str,
    width: int = 560,
    height: int = 295,
    x_lim: tuple[float, float] | None = None,
    y_lim: tuple[float, float] | None = None,
    hlines: list[tuple[float, str, str]] | None = None,
    vlines: list[tuple[float, str, str]] | None = None,
) -> str:
    """Render multi-group scientific SVG scatter plot."""
    m_left, m_right, m_top, m_bot = 62, 18, 28, 42
    pw = width - m_left - m_right
    ph = height - m_top - m_bot

    all_x = np.concatenate([np.asarray(g["x"], dtype=np.float64) for g in groups])
    all_y = np.concatenate([np.asarray(g["y"], dtype=np.float64) for g in groups])
    x0, x1 = x_lim if x_lim is not None else (float(np.min(all_x)), float(np.max(all_x)))
    y0, y1 = y_lim if y_lim is not None else (float(np.min(all_y)), float(np.max(all_y)))

    def sx(xv: float) -> float:
        return m_left + ((xv - x0) / (x1 - x0)) * pw

    def sy(yv: float) -> float:
        return m_top + (1.0 - (yv - y0) / (y1 - y0)) * ph

    clip_id = f"sclip_{abs(hash((title, len(groups), x0, y0))) % 10_000_000}"
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" class="fig-svg">',
        f'<defs><clipPath id="{clip_id}"><rect x="{m_left}" y="{m_top}" width="{pw}" height="{ph}"/></clipPath></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{m_left + pw / 2:.1f}" y="17" text-anchor="middle" class="svg-title">{html.escape(title)}</text>',
    ]

    for xt in _nice_ticks(x0, x1, 6):
        px = sx(xt)
        parts.append(
            f'<line x1="{px:.1f}" y1="{m_top}" x2="{px:.1f}" y2="{m_top + ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{m_top + ph + 15}" text-anchor="middle" class="svg-tick">{html.escape(_fmt_tick(xt))}</text>'
        )
    for yt in _nice_ticks(y0, y1, 5):
        py = sy(yt)
        parts.append(
            f'<line x1="{m_left}" y1="{py:.1f}" x2="{m_left + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{m_left - 6}" y="{py + 3.5:.1f}" text-anchor="end" class="svg-tick">{html.escape(_fmt_tick(yt))}</text>'
        )

    parts.append(f'<g clip-path="url(#{clip_id})">')
    if hlines:
        for yv, col, lbl in hlines:
            py = sy(yv)
            parts.append(
                f'<line x1="{m_left}" y1="{py:.1f}" x2="{m_left + pw}" y2="{py:.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="4,3"/>'
            )
            if lbl:
                parts.append(
                    f'<text x="{m_left + 6}" y="{py - 4:.1f}" class="svg-note" fill="{col}">{html.escape(lbl)}</text>'
                )
    if vlines:
        for xv, col, _ in vlines:
            px = sx(xv)
            parts.append(
                f'<line x1="{px:.1f}" y1="{m_top}" x2="{px:.1f}" y2="{m_top + ph}" stroke="{col}" stroke-width="1" stroke-dasharray="2,3"/>'
            )

    for g in groups:
        xs = np.asarray(g["x"], dtype=np.float64)
        ys = np.asarray(g["y"], dtype=np.float64)
        marker = g.get("marker", "circle")
        col = g["color"]
        for x, y in zip(xs, ys):
            px, py = sx(float(x)), sy(float(y))
            if marker == "cross":
                parts.append(
                    f'<path d="M{px-3.5:.1f},{py-3.5:.1f} L{px+3.5:.1f},{py+3.5:.1f} M{px-3.5:.1f},{py+3.5:.1f} L{px+3.5:.1f},{py-3.5:.1f}" stroke="{col}" stroke-width="1.5"/>'
                )
            elif marker == "square":
                parts.append(
                    f'<rect x="{px-3:.1f}" y="{py-3:.1f}" width="6" height="6" fill="none" stroke="{col}" stroke-width="1.4"/>'
                )
            else:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{col}"/>')
    parts.append("</g>")

    parts.append(
        f'<rect x="{m_left}" y="{m_top}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{m_left + pw / 2:.1f}" y="{height - 6}" text-anchor="middle" class="svg-axis">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="15" y="{m_top + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 15 {m_top + ph / 2:.1f})" class="svg-axis">{html.escape(y_label)}</text>'
    )

    leg_w = max(145, max(len(str(g["label"])) for g in groups) * 6 + 28)
    leg_h = 10 + len(groups) * 15
    lx = m_left + 8
    ly = m_top + 8
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{leg_w}" height="{leg_h}" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.8"/>'
    )
    for idx, g in enumerate(groups):
        yy = ly + 13 + idx * 15
        col = g["color"]
        marker = g.get("marker", "circle")
        mx, my = lx + 12, yy - 3.5
        if marker == "cross":
            parts.append(
                f'<path d="M{mx-3},{my-3} L{mx+3},{my+3} M{mx-3},{my+3} L{mx+3},{my-3}" stroke="{col}" stroke-width="1.5"/>'
            )
        elif marker == "square":
            parts.append(f'<rect x="{mx-3}" y="{my-3}" width="6" height="6" fill="none" stroke="{col}" stroke-width="1.4"/>')
        else:
            parts.append(f'<circle cx="{mx}" cy="{my}" r="3" fill="{col}"/>')
        parts.append(f'<text x="{lx + 22}" y="{yy}" class="svg-legend">{html.escape(str(g["label"]))}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_heatmap_panel(
    data_db: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    vmin: float,
    vmax: float,
    width: int = 440,
    height: int = 275,
    marker: tuple[float, float] | None = None,
) -> str:
    """Embed calibrated lossless PNG heatmap inside a framed SVG axis box."""
    m_left, m_right, m_top, m_bot = 58, 62, 28, 42
    pw = width - m_left - m_right
    ph = height - m_top - m_bot

    norm = np.clip((data_db[::-1, :] - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    png_b64 = base64.b64encode(encode_png_rgb(colormap_viridis(norm))).decode("ascii")

    cbar_grad = np.linspace(1.0, 0.0, 128)[:, None] * np.ones((1, 8))
    cbar_b64 = base64.b64encode(encode_png_rgb(colormap_viridis(cbar_grad))).decode("ascii")

    x0, x1 = float(x_axis[0]), float(x_axis[-1])
    y0, y1 = float(y_axis[0]), float(y_axis[-1])

    def sx(xv: float) -> float:
        return m_left + ((xv - x0) / (x1 - x0)) * pw

    def sy(yv: float) -> float:
        return m_top + (1.0 - (yv - y0) / (y1 - y0)) * ph

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" class="fig-svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{m_left + pw / 2:.1f}" y="17" text-anchor="middle" class="svg-title">{html.escape(title)}</text>',
        f'<image href="data:image/png;base64,{png_b64}" x="{m_left}" y="{m_top}" width="{pw}" height="{ph}" preserveAspectRatio="none" style="image-rendering:pixelated"/>',
    ]

    if marker is not None:
        mx, my = sx(marker[0]), sy(marker[1])
        parts.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="6.5" fill="none" stroke="#ffffff" stroke-width="1.4"/>'
        )
        parts.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="7.8" fill="none" stroke="#111827" stroke-width="0.9"/>'
        )

    for xt in _nice_ticks(x0, x1, 5):
        px = sx(xt)
        parts.append(f'<line x1="{px:.1f}" y1="{m_top + ph}" x2="{px:.1f}" y2="{m_top + ph + 4}" stroke="#334155"/>')
        parts.append(f'<text x="{px:.1f}" y="{m_top + ph + 15}" text-anchor="middle" class="svg-tick">{html.escape(_fmt_tick(xt))}</text>')
    for yt in _nice_ticks(y0, y1, 5):
        py = sy(yt)
        parts.append(f'<line x1="{m_left - 4}" y1="{py:.1f}" x2="{m_left}" y2="{py:.1f}" stroke="#334155"/>')
        parts.append(f'<text x="{m_left - 6}" y="{py + 3.5:.1f}" text-anchor="end" class="svg-tick">{html.escape(_fmt_tick(yt))}</text>')

    parts.append(
        f'<rect x="{m_left}" y="{m_top}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{m_left + pw / 2:.1f}" y="{height - 6}" text-anchor="middle" class="svg-axis">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="15" y="{m_top + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 15 {m_top + ph / 2:.1f})" class="svg-axis">{html.escape(y_label)}</text>'
    )

    # Colorbar
    cx, cw = m_left + pw + 10, 12
    parts.append(
        f'<image href="data:image/png;base64,{cbar_b64}" x="{cx}" y="{m_top}" width="{cw}" height="{ph}" preserveAspectRatio="none"/>'
    )
    parts.append(f'<rect x="{cx}" y="{m_top}" width="{cw}" height="{ph}" fill="none" stroke="#334155" stroke-width="0.8"/>')
    for val in _nice_ticks(vmin, vmax, 5):
        py = m_top + (1.0 - (val - vmin) / max(vmax - vmin, 1e-12)) * ph
        parts.append(f'<text x="{cx + cw + 4}" y="{py + 3.5:.1f}" class="svg-tick">{val:.0f}</text>')
    parts.append(f'<text x="{cx + cw / 2:.1f}" y="{m_top + ph + 15}" text-anchor="middle" class="svg-tick">dB</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_diagnostic_data(
    seed: int = 2026,
    stress_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run deterministic diagnostic scenarios across spatial, ISRJ, Cross-Eye, STAP, and stress sweeps."""
    ep_cfg = EPConfig()
    arr = ArrayConfig(phase_bits=6, taper="uniform")
    wf = WaveformConfig()
    pulse = generate_pulse(wf)
    rng = np.random.default_rng(seed)

    # 1. LCMV adaptive beampattern (JNR=18 dB at az=18.2 deg, el=-4.0 deg)
    radar1 = RadarConfig(array=arr, waveform=wf)
    T1 = build_subarray_matrix(arr, 0.0, 0.0)
    w_sum_nom, _, _ = monopulse_weights(arr)
    sl1 = SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=math.radians(-4.0), jnr_elem_db=18.0)
    tgt1 = TargetState(7500.0, 55.0, math.radians(1.0), math.radians(-0.6), -18.0)
    cpi1 = synthesize_ea_cpi(radar1, [tgt1], T1, pulse, scenario=JammerScenario(sidelobe=(sl1,)), rng=rng)
    cov1 = estimate_interference_covariance(cpi1, censor_top_frac=ep_cfg.censor_top_frac)
    sp1 = lcmv_monopulse_weights(arr, T1, 0.0, 0.0, cov1, diag_load_db=ep_cfg.diag_load_db)

    az_deg_grid = np.linspace(-45.0, 45.0, 361)
    u_cut, v_cut = azel_to_uv(np.radians(az_deg_grid), np.full_like(az_deg_grid, math.radians(-4.0)))
    pat_nom = 20.0 * np.log10(np.abs(array_pattern_uv(arr, T1, w_sum_nom, np.asarray(u_cut), np.asarray(v_cut))) + 1e-12)
    pat_lcmv = 20.0 * np.log10(np.abs(array_pattern_uv(arr, T1, sp1.w_sum, np.asarray(u_cut), np.asarray(v_cut))) + 1e-12)
    pat_nom -= float(np.max(pat_nom))
    pat_lcmv -= float(np.max(pat_lcmv))
    j_idx = int(np.argmin(np.abs(az_deg_grid - 18.2)))
    null_depth_db = float(pat_nom[j_idx] - pat_lcmv[j_idx])

    # 2. Mainlobe ISRJ fast-time profile & range recovery
    tgt2 = TargetState(7500.0, 50.0, math.radians(0.8), math.radians(-0.4), -18.0)
    isrj2 = ISRJConfig(jsr_db=15.0, slice_width_s=1.0e-6, n_repeats=1)
    cpi2 = synthesize_ea_cpi(radar1, [tgt2], T1, pulse, scenario=JammerScenario(isrj=(isrj2,)), rng=rng)
    sc2, _, _ = form_monopulse_cubes(cpi2, w_sum_nom, w_sum_nom, w_sum_nom)
    w_d = _doppler_window("hann", wf.n_pulses)
    df2 = fftshift(fft(sc2 * w_d[:, None], axis=0), axes=0)
    rd_off2 = range_doppler_map(sc2, pulse, doppler_window="hann", range_window="taylor")
    rd_on2, rep2 = apply_isrj_ep(sc2, pulse, doppler_window="hann", range_window="taylor", cfg=ep_cfg)
    kd2 = int(np.argmax(np.max(np.abs(rd_on2), axis=1)))
    res2 = rep2[kd2]
    y_fd2 = df2[kd2]
    p_fd2 = np.abs(y_fd2) ** 2
    ne2 = max(float(np.median(p_fd2)) / math.log(2.0), 1e-15)

    r_ax = range_axis_m(wf)
    kr_lo = max(0, int(np.argmin(np.abs(r_ax - 7500.0))) - 25)
    kr_hi = min(wf.n_fast, kr_lo + 265)
    fast_idx = np.arange(kr_lo, kr_hi, dtype=np.float64)
    fast_pow_db = 10.0 * np.log10(np.maximum(p_fd2[kr_lo:kr_hi], 1e-15) / ne2)
    blank_spans: list[tuple[float, float]] = []
    in_span = False
    span_start = 0.0
    for idx_k in range(kr_lo, kr_hi):
        blanked = not bool(res2.clean_mask[idx_k])
        if blanked and not in_span:
            in_span = True
            span_start = float(idx_k) - 0.5
        elif not blanked and in_span:
            in_span = False
            blank_spans.append((span_start, float(idx_k) - 0.5))
    if in_span:
        blank_spans.append((span_start, float(kr_hi) - 0.5))

    rmask = (r_ax >= 7100.0) & (r_ax <= 8100.0)
    r_zoom_km = r_ax[rmask] / 1000.0
    nf_off2 = max(float(np.median(np.abs(rd_off2[:, : wf.n_fast - wf.n_pulse_samples + 1]) ** 2)) / math.log(2.0), 1e-15)
    nf_on2 = max(float(np.median(np.abs(rd_on2[:, : wf.n_fast - wf.n_pulse_samples + 1]) ** 2)) / math.log(2.0), 1e-15)
    prof_off2 = 10.0 * np.log10(np.maximum(np.abs(rd_off2[kd2, rmask]) ** 2, 1e-15) / nf_off2)
    prof_on2 = 10.0 * np.log10(np.maximum(np.abs(rd_on2[kd2, rmask]) ** 2, 1e-15) / nf_on2)

    # 3. Cross-Eye complex monopulse plane
    w_s, w_da, w_de = monopulse_weights(arr)
    ce_clean_re, ce_clean_im = [], []
    ce_atk_re, ce_atk_im = [], []
    ce_hop_re, ce_hop_im = [], []

    for k in range(10):
        az_k = math.radians(-1.2 + 2.4 * (k / 9.0))
        t_k = TargetState(5000.0, 45.0, az_k, 0.0, -18.0)
        c_k = synthesize_ea_cpi(radar1, [t_k], T1, pulse, rng=rng)
        sc_k, dac_k, _ = form_monopulse_cubes(c_k, w_s, w_da, w_de)
        rds = range_doppler_map(sc_k, pulse, doppler_window="hann", range_window="taylor")
        rdda = range_doppler_map(dac_k, pulse, doppler_window="hann", range_window="taylor")
        kd_p, kr_p = np.unravel_index(int(np.argmax(np.abs(rds))), rds.shape)
        m_val = complex_monopulse_ratio(rdda[kd_p, kr_p], rds[kd_p, kr_p])
        ce_clean_re.append(float(np.real(m_val)))
        ce_clean_im.append(float(np.imag(m_val)))

    arr_hop = ArrayConfig(f0_hz=10.25e9, phase_bits=6)
    radar_hop = RadarConfig(array=arr_hop, waveform=wf)
    T_hop = build_subarray_matrix(arr_hop, 0.0, 0.0)
    host_ce = TargetState(5000.0, 45.0, 0.0, 0.0, -18.0)
    for jsr_val in (20.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0):
        ce_cfg = CrossEyeConfig(
            baseline_m=14.0,
            amp_ratio=0.92,
            phase_rad=math.radians(178.0),
            jsr_db=jsr_val,
            f_cal_hz=10.0e9,
            path_delay_mismatch_s=2.0e-9,
        )
        c_atk = synthesize_ea_cpi(radar1, [host_ce], T1, pulse, scenario=JammerScenario(crosseye=(ce_cfg,)), rng=rng)
        sca, daca, _ = form_monopulse_cubes(c_atk, w_s, w_da, w_de)
        rdsa = range_doppler_map(sca, pulse, doppler_window="hann", range_window="taylor")
        rddaa = range_doppler_map(daca, pulse, doppler_window="hann", range_window="taylor")
        kda, kra = np.unravel_index(int(np.argmax(np.abs(rdsa))), rdsa.shape)
        ma = complex_monopulse_ratio(rddaa[kda, kra], rdsa[kda, kra])
        ce_atk_re.append(float(np.real(ma)))
        ce_atk_im.append(float(np.imag(ma)))

        c_hop = synthesize_ea_cpi(radar_hop, [host_ce], T_hop, pulse, scenario=JammerScenario(crosseye=(ce_cfg,)), rng=rng)
        sch, dach, _ = form_monopulse_cubes(c_hop, w_s, w_da, w_de)
        rdsh = range_doppler_map(sch, pulse, doppler_window="hann", range_window="taylor")
        rddah = range_doppler_map(dach, pulse, doppler_window="hann", range_window="taylor")
        kdh, krh = np.unravel_index(int(np.argmax(np.abs(rdsh))), rdsh.shape)
        mh = complex_monopulse_ratio(rddah[kdh, krh], rdsh[kdh, krh])
        ce_hop_re.append(float(np.real(mh)))
        ce_hop_im.append(float(np.imag(mh)))

    # 4. Look-down clutter + JDL-STAP
    clutter = ClutterConfig(platform_speed_mps=150.0, platform_alt_m=1500.0, cnr_elem_db=30.0, ref_range_m=7500.0)
    sin_el, _ = clutter_depression_sin_cos(clutter)
    el0 = math.asin(sin_el)
    radar_ld = RadarConfig(array=arr, waveform=wf, steer_el_rad=el0)
    T_ld = build_subarray_matrix(arr, 0.0, sin_el)
    sl_ld = (SidelobeJammerConfig(az_rad=math.radians(18.2), el_rad=el0, jnr_elem_db=18.0),)
    tgt_ld = TargetState(7500.0, 22.0, 0.0, el0, -18.0)
    cpi_ld = synthesize_ea_cpi(radar_ld, [tgt_ld], T_ld, pulse, scenario=JammerScenario(sidelobe=sl_ld), rng=rng)
    cpi_ld += synthesize_clutter_cpi(radar_ld, clutter, T_ld, pulse, rng=rng)
    sc_ld, _, _ = form_monopulse_cubes(cpi_ld, w_s, w_s, w_s)
    rd_ld_conv = range_doppler_map(sc_ld, pulse, doppler_window="hann", range_window="taylor")
    rd_ld_stap, stap_tel = jdl_stap_rd_map(radar_ld, T_ld, cpi_ld, pulse, 0.0, sin_el, stap_cfg=STAPConfig())

    rmask_ld = (r_ax >= 5500.0) & (r_ax <= 9500.0)
    r_ld_km = r_ax[rmask_ld] / 1000.0
    v_ld = velocity_axis_mps(wf, arr.wavelength_m)
    rd_conv_db = 10.0 * np.log10(np.maximum(np.abs(rd_ld_conv[:, rmask_ld]) ** 2, 1e-15))
    rd_stap_db = 10.0 * np.log10(np.maximum(np.abs(rd_ld_stap[:, rmask_ld]) ** 2, 1e-15))

    wf8 = WaveformConfig(n_pulses=8)
    r8 = RadarConfig(array=arr, waveform=wf8, steer_el_rad=el0)
    r_ex8 = analytical_clutter_covariance(r8, clutter, T_ld, n_pulses_st=8, sidelobe_jammers=sl_ld)
    fd_grid = np.linspace(-5000.0, 5000.0, 81)
    sinr_loss_db = optimal_stap_sinr_loss(r8, T_ld, r_ex8, 0.0, sin_el, fd_grid, n_pulses_st=8)

    # 5. Phase 4 stress summary
    stress_data: dict[str, Any] | None = None
    if stress_json_path is not None and Path(stress_json_path).exists():
        stress_data = json.loads(Path(stress_json_path).read_text(encoding="utf-8"))
    if stress_data is None:
        rep_fb = StressReport(
            seed=seed,
            n_trials=2,
            sidelobe=tuple(sweep_sidelobe_tr_degradation(n_trials=2, seed=seed)),
            isrj=tuple(sweep_isrj_jsr_duty(n_trials=2, seed=seed)),
            crosseye=tuple(sweep_crosseye_agility(n_trials=2, seed=seed)),
            rvgpo=tuple(sweep_rvgpo_engagement(n_trials=2, seed=seed)),
        )
        stress_data = json.loads(json.dumps(asdict(rep_fb)))

    return {
        "seed": seed,
        "lcmv": {
            "az_deg": az_deg_grid,
            "pat_nom_db": pat_nom,
            "pat_lcmv_db": pat_lcmv,
            "null_depth_db": null_depth_db,
            "eig_ratio_db": sp1.max_eig_ratio_db,
        },
        "isrj": {
            "fast_idx": fast_idx,
            "fast_pow_db": fast_pow_db,
            "blank_spans": blank_spans,
            "r_zoom_km": r_zoom_km,
            "prof_off_db": prof_off2,
            "prof_on_db": prof_on2,
            "power_ratio": res2.power_ratio,
            "extracted_bins": res2.extracted_bins,
        },
        "crosseye": {
            "clean_re": ce_clean_re,
            "clean_im": ce_clean_im,
            "atk_re": ce_atk_re,
            "atk_im": ce_atk_im,
            "hop_re": ce_hop_re,
            "hop_im": ce_hop_im,
            "im_thresh": ep_cfg.crosseye_im_thresh,
        },
        "stap": {
            "r_km": r_ld_km,
            "v_mps": v_ld,
            "rd_conv_db": rd_conv_db,
            "rd_stap_db": rd_stap_db,
            "fd_khz": fd_grid / 1000.0,
            "sinr_loss_db": sinr_loss_db,
            "telemetry": stap_tel,
        },
        "stress": stress_data,
    }


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = "".join(
            f'<td class="{"num" if i > 0 else "txt"}">{html.escape(v)}</td>'
            for i, v in enumerate(row)
        )
        trs.append(f"<tr>{tds}</tr>")
    return f'<table><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def render_diagnostic_html(data: dict[str, Any]) -> str:
    """Render build_diagnostic_data output into a standalone scientific HTML5 report."""
    lcmv = data["lcmv"]
    fig1_svg = svg_line_plot(
        [
            {"x": lcmv["az_deg"], "y": lcmv["pat_nom_db"], "color": "#475569", "dash": "5,4", "label": "Quiescent uniform sum"},
            {"x": lcmv["az_deg"], "y": lcmv["pat_lcmv_db"], "color": "#1d4ed8", "label": "LCMV adaptive sum"},
        ],
        x_label="Azimuth Angle (deg, el = -4.0 deg)",
        y_label="Normalized Gain (dB)",
        title="Sidelobe Jammer Suppression: Quiescent vs LCMV (6-bit, 16 Subarrays)",
        x_lim=(-45.0, 45.0),
        y_lim=(-60.0, 3.0),
        vlines=[(18.2, "#b91c1c", "Jammer 18.2 deg")],
    )

    isrj = data["isrj"]
    fig2_left = svg_line_plot(
        [{"x": isrj["fast_idx"], "y": isrj["fast_pow_db"], "color": "#1d4ed8", "label": "Doppler-bin power / noise"}],
        x_label="Fast-Time Sample Index",
        y_label="Pre-Compression Power / Noise (dB)",
        title="ISRJ Blind Support Blanking (Shaded = Excised)",
        width=470,
        height=255,
        y_lim=(-5.0, 45.0),
        shaded_x=isrj["blank_spans"],
    )
    fig2_right = svg_line_plot(
        [
            {"x": isrj["r_zoom_km"], "y": isrj["prof_off_db"], "color": "#b91c1c", "dash": "4,3", "label": "EP OFF"},
            {"x": isrj["r_zoom_km"], "y": isrj["prof_on_db"], "color": "#0f766e", "label": "EP ON (Masked OMP)"},
        ],
        x_label="Slant Range (km)",
        y_label="Compressed SNR (dB)",
        title="Target Range Profile (7.5 km, vr = +50 m/s)",
        width=470,
        height=255,
        y_lim=(-5.0, 50.0),
        vlines=[(7.5, "#334155", "True 7.50 km")],
    )

    ce = data["crosseye"]
    fig3_svg = svg_scatter_plot(
        [
            {"x": ce["clean_re"], "y": ce["clean_im"], "color": "#0f766e", "marker": "circle", "label": "Clean 6-bit point targets (n=10)"},
            {"x": ce["atk_re"], "y": ce["atk_im"], "color": "#b91c1c", "marker": "cross", "label": "Cross-Eye 178 deg, 10.0 GHz (JSR 20-36 dB)"},
            {"x": ce["hop_re"], "y": ce["hop_im"], "color": "#1d4ed8", "marker": "square", "label": "Post-hop 10.25 GHz (2.0 ns dispersion)"},
        ],
        x_label="Re(M) — Monopulse Indicated Angle Error",
        y_label="Im(M) — Quadrature Wavefront Anomaly",
        title="Complex Monopulse Ratio Plane M = (-j Delta) / Sigma",
        width=600,
        height=300,
        x_lim=(-0.4, 0.6),
        y_lim=(-0.22, 0.08),
        hlines=[
            (ce["im_thresh"], "#475569", f"+{ce['im_thresh']:.3f} threshold"),
            (-ce["im_thresh"], "#475569", f"-{ce['im_thresh']:.3f} threshold"),
        ],
        vlines=[(0.0, "#94a3b8", "")],
    )

    stap = data["stap"]
    fig4_left = svg_heatmap_panel(
        stap["rd_conv_db"],
        stap["r_km"],
        stap["v_mps"],
        x_label="Slant Range (km)",
        y_label="Radial Velocity (m/s)",
        title="Conventional Sum RD (CNR 30 dB + JNR 18 dB)",
        vmin=20.0,
        vmax=65.0,
        width=460,
        height=270,
        marker=(7.5, 22.0),
    )
    fig4_right = svg_heatmap_panel(
        stap["rd_stap_db"],
        stap["r_km"],
        stap["v_mps"],
        x_label="Slant Range (km)",
        y_label="Radial Velocity (m/s)",
        title="JDL-STAP AMF RD (3x16 Space-Doppler)",
        vmin=-5.0,
        vmax=30.0,
        width=460,
        height=270,
        marker=(7.5, 22.0),
    )
    fig4_sinr = svg_line_plot(
        [{"x": stap["fd_khz"], "y": stap["sinr_loss_db"], "color": "#1d4ed8", "label": "Optimal 8-pulse full-STAP"}],
        x_label="Doppler Frequency (kHz)",
        y_label="SINR Loss vs Thermal Noise (dB)",
        title="Optimal STAP SINR Loss (Look-Down el = -11.54 deg, CNR 28 dB + JNR 18 dB)",
        width=620,
        height=250,
        x_lim=(-5.0, 5.0),
        y_lim=(-50.0, 2.0),
        vlines=[(0.0, "#b91c1c", "Mainbeam clutter 0 kHz")],
    )

    stress = data["stress"]
    sl_rows = [
        [
            f"{p['jnr_elem_db']:.0f}",
            f"{100.0 * p['tr_fail_frac']:.0f}%",
            f"{p['ep_off_noise_db']:+.2f}",
            f"{p['ep_on_noise_db']:+.2f}",
            f"{p['ep_off_pd']:.2f}",
            f"{p['ep_on_pd']:.2f}",
            "N/A" if p["ep_off_ang_rmse_deg"] is None or (isinstance(p["ep_off_ang_rmse_deg"], float) and not math.isfinite(p["ep_off_ang_rmse_deg"])) else f"{p['ep_off_ang_rmse_deg']:.3f}",
            f"{p['ep_on_ang_rmse_deg']:.3f}",
        ]
        for p in stress["sidelobe"]
    ]
    isrj_rows = [
        [
            f"{p['slice_width_us']:.1f}",
            f"{p['n_repeats']}",
            f"{p['jsr_db']:.0f}",
            f"{p['ep_off_pd']:.2f}",
            f"{p['ep_on_pd']:.2f}",
            f"{p['ep_off_false_dets']:.1f}",
            f"{p['ep_on_false_dets']:.1f}",
            f"{p['ep_on_range_rmse_m']:.2f}",
        ]
        for p in stress["isrj"]
    ]
    ce_rows = [
        [
            f"{p['path_delay_mismatch_ns']:.1f}",
            f"{p['jsr_db']:.0f}",
            f"{p['ep_off_ang_rmse_deg']:.3f}",
            f"{p['ce_detect_rate']:.2f}",
            f"{p['ep_on_cpi1_coast_rmse_deg']:.3f}",
            f"{p['ep_on_cpi2_hop_rmse_deg']:.3f}",
        ]
        for p in stress["crosseye"]
    ]
    rv_rows = [
        [
            f"{p['pull_rate_mps']:.0f}",
            f"{p['jsr_db']:.0f}",
            f"{p['unguarded_break_rate']:.2f}",
            f"{p['ep_break_rate']:.2f}",
            f"{p['unguarded_max_r_err_m']:.1f}",
            f"{p['ep_max_r_err_m']:.2f}",
            f"{p['ep_max_v_err_mps']:.2f}",
        ]
        for p in stress["rvgpo"]
    ]

    sl_table = _html_table(
        ["JNR (dB)", "T/R Fail", "OFF Floor (dB)", "ON Floor (dB)", "OFF Pd", "ON Pd", "OFF RMSE (deg)", "ON RMSE (deg)"],
        sl_rows,
    )
    isrj_table = _html_table(
        ["Slice (us)", "Repeats", "JSR (dB)", "OFF Pd", "ON Pd", "OFF False", "ON False", "ON Range RMSE (m)"],
        isrj_rows,
    )
    ce_table = _html_table(
        ["Dispersion (ns)", "JSR (dB)", "OFF RMSE (deg)", "CE Det Rate", "CPI1 Coast (deg)", "CPI2 Hop (deg)"],
        ce_rows,
    )
    rv_table = _html_table(
        ["Pull Rate (m/s)", "JSR (dB)", "Unguarded Brk", "EP Brk", "Ung Max R (m)", "EP Max R (m)", "EP Max V (m/s)"],
        rv_rows,
    )

    stap_tel = stap["telemetry"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>aesa-ep-core Engineering Test Report</title>
<style>
  body {{
    font-family: "Liberation Sans", Arial, Helvetica, sans-serif;
    color: #111827;
    background: #ffffff;
    max-width: 1020px;
    margin: 28px auto;
    padding: 0 20px 40px 20px;
    line-height: 1.48;
    font-size: 13.5px;
  }}
  header {{
    border-bottom: 2px solid #111827;
    padding-bottom: 10px;
    margin-bottom: 18px;
  }}
  h1 {{ font-size: 20px; margin: 0 0 4px 0; font-weight: 700; }}
  .subtitle {{ color: #475569; font-size: 12.5px; margin: 0; }}
  h2 {{
    font-size: 15px;
    margin: 26px 0 8px 0;
    padding-bottom: 4px;
    border-bottom: 1px solid #cbd5e1;
  }}
  h3 {{ font-size: 13.5px; margin: 16px 0 6px 0; }}
  p {{ margin: 6px 0 10px 0; }}
  .meta-grid {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 16px 0;
    font-size: 12.5px;
  }}
  .meta-grid td {{
    border: 1px solid #cbd5e1;
    padding: 5px 8px;
  }}
  .meta-grid td.k {{ background: #f8fafc; font-weight: 600; width: 22%; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 16px 0;
    font-size: 12px;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 4px 7px;
  }}
  th {{
    background: #f8fafc;
    font-weight: 600;
    text-align: left;
  }}
  td.num {{
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  .fig-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: flex-start;
  }}
  .fig-box {{
    border: 1px solid #e2e8f0;
    padding: 8px;
    background: #ffffff;
    margin: 8px 0 12px 0;
  }}
  .caption {{
    font-size: 12px;
    color: #334155;
    margin-top: 4px;
  }}
  .svg-title {{ font-size: 12px; font-weight: 600; fill: #111827; }}
  .svg-axis {{ font-size: 11px; fill: #1e293b; }}
  .svg-tick {{ font-size: 10px; fill: #334155; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  .svg-legend {{ font-size: 10.5px; fill: #1e293b; }}
  .svg-note {{ font-size: 10px; font-weight: 600; }}
  @media print {{
    body {{ margin: 0; max-width: none; font-size: 11.5px; }}
    .fig-box {{ break-inside: avoid; }}
    table {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<header>
  <h1>aesa-ep-core: Sub-Arrayed X-Band AESA Electronic Protection &amp; STAP Test Report</h1>
  <p class="subtitle">Deterministic I/Q Baseband Verification Memo (PRNG seed={data["seed"]}, Phase 4 Monte Carlo trials={stress["n_trials"]})</p>
</header>

<table class="meta-grid">
  <tr><td class="k">Array Reference</td><td>10.0 GHz X-Band, 16x16 URA (lambda/2), 4x4 digital subarrays, 6-bit phase shifters</td><td class="k">Waveform / CPI</td><td>10 MHz LFM, 10 us pulse, 20 MHz fs, 10 kHz PRF, 64 pulses</td></tr>
  <tr><td class="k">LCMV Null Depth</td><td>{lcmv["null_depth_db"]:.2f} dB at az=18.2 deg (eig ratio {lcmv["eig_ratio_db"]:.1f} dB)</td><td class="k">ISRJ Contrast Ratio</td><td>{isrj["power_ratio"]:.1f}x; extracted target bin={isrj["extracted_bins"]}</td></tr>
  <tr><td class="k">STAP Clutter Suppr.</td><td>{stap_tel["clutter_suppression_db"]:.2f} dB ({stap_tel["input_clutter_floor_db"]:+.1f} dB to {stap_tel["output_noise_floor_db"]:+.1f} dB)</td><td class="k">JDL Dimension</td><td>{stap_tel["jdl_dim"]} (3 Doppler bins x 16 subarrays)</td></tr>
</table>

<h2>1. Spatial Electronic Protection (LCMV Adaptive Monopulse)</h2>
<p>Power-censored fast-time covariance estimation excludes mainlobe targets and trains diagonal-loaded LCMV weights on the broadband sidelobe emitter at 18.2 deg azimuth, placing an adaptive spatial null of {lcmv["null_depth_db"]:.2f} dB without distorting the mainbeam.</p>
<div class="fig-box">
  {fig1_svg}
  <div class="caption">Figure 1: Azimuth array pattern cut at el = -4.0 deg comparing quiescent uniform sum weights against diagonal-loaded LCMV weights.</div>
</div>

<h2>2. Blind Mainlobe ISRJ Extraction</h2>
<p>In fast time inside the target Doppler bin, transmit/receive isolation leaves clean listen slots interleaved between higher-power repeater bursts. Adaptive morphological blanking excises the shaded intervals before masked fractional OMP reconstructs the 7.50 km target without false comb peaks.</p>
<div class="fig-box">
  <div class="fig-row">
    {fig2_left}
    {fig2_right}
  </div>
  <div class="caption">Figure 2: (Left) Pre-compression Doppler-bin power with blindly excised retransmit intervals shaded. (Right) Compressed range profile around 7.50 km with EP OFF vs. EP ON.</div>
</div>

<h2>3. Cross-Eye Wavefront &amp; Quadrature Monopulse Detection</h2>
<p>Two-element retrodirective Cross-Eye bending at 178 deg relative phase shifts Re(M) off boresight while inducing quadrature component Im(M) outside the +/-{ce["im_thresh"]:.3f} threshold band. Commanding a 250 MHz carrier hop breaks the 180 deg cancellation condition when RF loop path dispersion is present (2.0 ns), collapsing M back to the clean target cluster.</p>
<div class="fig-box">
  {fig3_svg}
  <div class="caption">Figure 3: Complex monopulse ratio M = (-j Delta) / Sigma across 10 clean 6-bit point targets, 8 Cross-Eye attacks (JSR 20-36 dB), and 8 post-hop CPIs.</div>
</div>

<h2>4. Airborne Look-Down Clutter Ridge &amp; JDL-STAP</h2>
<p>With platform speed 150 m/s and depression el = -11.54 deg (CNR = 30 dB, sidelobe JNR = 18 dB), a slow closing target at vr = +22 m/s and R = 7.50 km is obscured in conventional Range-Doppler processing. Post-Doppler 3x16 JDL-STAP suppresses the clutter-plus-jammer floor by {stap_tel["clutter_suppression_db"]:.2f} dB and isolates the target cleanly.</p>
<div class="fig-box">
  <div class="fig-row">
    {fig4_left}
    {fig4_right}
  </div>
  <div style="margin-top:8px;">{fig4_sinr}</div>
  <div class="caption">Figure 4: (Top) Conventional sum vs. AMF-normalized JDL-STAP Range-Doppler maps with marker at (7.50 km, +22 m/s). (Bottom) Theoretical 8-pulse optimal STAP SINR loss curve.</div>
</div>

<h2>5. Parametric Monte Carlo Stress Tables (Phase 4)</h2>
<h3>5.1 Sidelobe Jammer &amp; Random T/R Module Failure</h3>
{sl_table}
<h3>5.2 Mainlobe ISRJ JSR &times; Duty Mode</h3>
{isrj_table}
<h3>5.3 Cross-Eye JSR &times; Path-Delay Dispersion (2-CPI Agility)</h3>
{ce_table}
<h3>5.4 Synchronized RVGPO 11-CPI Engagement</h3>
{rv_table}
</body>
</html>
"""


def generate_diagnostic_report(
    out_html: str | Path,
    seed: int = 2026,
    stress_json_path: str | Path | None = None,
) -> Path:
    """Build diagnostic datasets and write self-contained HTML report to out_html."""
    data = build_diagnostic_data(seed=seed, stress_json_path=stress_json_path)
    doc = render_diagnostic_html(data)
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
