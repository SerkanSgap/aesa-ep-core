"""Pure-Python dual-backend publication vector plotter (PDF 1.4 + SVG).

Generates identical IEEE-column-width figures as standalone PDF 1.4 vector
graphics (with exact xref tables and Type1 Helvetica/Symbol metrics) and
standalone SVG files using numpy and stdlib only.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import html
import math
from pathlib import Path
import zlib

import numpy as np

from .report import colormap_viridis, encode_png_rgb


# Approximate normalized Helvetica glyph width table (units of 1/1000 em) for
# PDF text centering/right-alignment matching SVG text-anchor.
_NARROW_CHARS = set("iIljtf.,:;!|()[]' ")
_WIDE_CHARS = set("mwMWGOQ@#%&")


def _approx_text_width_pt(text: str, size_pt: float, bold: bool = False) -> float:
    scale = 1.05 if bold else 1.0
    units = 0.0
    for ch in text:
        if ch in _NARROW_CHARS:
            units += 0.30
        elif ch in _WIDE_CHARS:
            units += 0.80
        elif ch.isupper():
            units += 0.67
        elif ch.isdigit():
            units += 0.56
        else:
            units += 0.52
    return units * size_pt * scale


def _pdf_escape(text: str) -> str:
    # Map common scientific symbols to ASCII-safe WinAnsi / Latin-1 fallbacks for PDF Type1
    clean = (
        text.replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2212", "-")
        .replace("\u00b0", " deg")
        .replace("\u00b1", "+/-")
        .replace("\u03bc", "u")
        .replace("\u03c3", "sigma")
        .replace("\u03c6", "phi")
        .replace("\u03b2", "beta")
        .replace("\u00d7", "x")
        .replace("\u2264", "<=")
        .replace("\u2265", ">=")
    )
    out = []
    for ch in clean:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "(":
            out.append("\\(")
        elif ch == ")":
            out.append("\\)")
        elif 32 <= ord(ch) <= 126:
            out.append(ch)
        else:
            out.append("?")
    return "".join(out)


def _hex_to_rgb01(color: str) -> tuple[float, float, float]:
    c = color.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    r = int(c[0:2], 16) / 255.0
    g = int(c[2:4], 16) / 255.0
    b = int(c[4:6], 16) / 255.0
    return r, g, b


@dataclass
class _RasterImage:
    name: str
    rgb: np.ndarray
    x: float
    y: float
    w: float
    h: float


@dataclass
class VectorCanvas:
    """Dual SVG + PDF 1.4 vector canvas with top-left origin in points."""

    width: float
    height: float
    _svg_parts: list[str] = field(default_factory=list)
    _pdf_cmds: list[str] = field(default_factory=list)
    _images: list[_RasterImage] = field(default_factory=list)
    _clip_counter: int = 0

    def __post_init__(self) -> None:
        self._svg_parts.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {self.width:.2f} {self.height:.2f}" '
            f'width="{self.width:.2f}pt" height="{self.height:.2f}pt">'
        )
        self.rect(0.0, 0.0, self.width, self.height, fill="#FFFFFF", stroke=None)

    def _py(self, y: float) -> float:
        return self.height - y

    def begin_clip(self, x: float, y: float, w: float, h: float) -> None:
        self._clip_counter += 1
        cid = f"clip_{self._clip_counter}"
        self._svg_parts.append(
            f'<defs><clipPath id="{cid}"><rect x="{x:.2f}" y="{y:.2f}" '
            f'width="{w:.2f}" height="{h:.2f}"/></clipPath></defs>'
            f'<g clip-path="url(#{cid})">'
        )
        self._pdf_cmds.append(f"q {x:.2f} {self._py(y + h):.2f} {w:.2f} {h:.2f} re W n")

    def end_clip(self) -> None:
        self._svg_parts.append("</g>")
        self._pdf_cmds.append("Q")

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = None,
        stroke: str | None = "#1A202C",
        stroke_width: float = 0.75,
        fill_opacity: float = 1.0,
        rx: float = 0.0,
    ) -> None:
        rx_attr = f' rx="{rx:.2f}"' if rx > 0.0 else ""
        fill_attr = f'fill="{fill}"' if fill else 'fill="none"'
        op_attr = f' fill-opacity="{fill_opacity:.2f}"' if (fill and fill_opacity < 1.0) else ""
        stroke_attr = (
            f' stroke="{stroke}" stroke-width="{stroke_width:.2f}"' if stroke else ' stroke="none"'
        )
        self._svg_parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"'
            f'{rx_attr} {fill_attr}{op_attr}{stroke_attr}/>'
        )
        py = self._py(y + h)
        if fill and stroke:
            rf, gf, bf = _hex_to_rgb01(fill)
            rs, gs, bs = _hex_to_rgb01(stroke)
            self._pdf_cmds.append(
                f"q {rf:.3f} {gf:.3f} {bf:.3f} rg {rs:.3f} {gs:.3f} {bs:.3f} RG "
                f"{stroke_width:.2f} w {x:.2f} {py:.2f} {w:.2f} {h:.2f} re B Q"
            )
        elif fill:
            rf, gf, bf = _hex_to_rgb01(fill)
            self._pdf_cmds.append(
                f"q {rf:.3f} {gf:.3f} {bf:.3f} rg {x:.2f} {py:.2f} {w:.2f} {h:.2f} re f Q"
            )
        elif stroke:
            rs, gs, bs = _hex_to_rgb01(stroke)
            self._pdf_cmds.append(
                f"q {rs:.3f} {gs:.3f} {bs:.3f} RG {stroke_width:.2f} w "
                f"{x:.2f} {py:.2f} {w:.2f} {h:.2f} re S Q"
            )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#1A202C",
        width: float = 0.8,
        dash: tuple[float, float] | None = None,
    ) -> None:
        dash_attr = f' stroke-dasharray="{dash[0]:.2f},{dash[1]:.2f}"' if dash else ""
        self._svg_parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width:.2f}"{dash_attr}/>'
        )
        r, g, b = _hex_to_rgb01(color)
        dash_pdf = f"[{dash[0]:.2f} {dash[1]:.2f}] 0 d " if dash else "[] 0 d "
        self._pdf_cmds.append(
            f"q {r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w {dash_pdf}"
            f"{x1:.2f} {self._py(y1):.2f} m {x2:.2f} {self._py(y2):.2f} l S Q"
        )

    def polyline(
        self,
        xs: np.ndarray | list[float],
        ys: np.ndarray | list[float],
        color: str = "#1B365D",
        width: float = 1.25,
        dash: tuple[float, float] | None = None,
    ) -> None:
        if len(xs) < 2:
            return
        pts_svg = " ".join(f"{float(x):.2f},{float(y):.2f}" for x, y in zip(xs, ys))
        dash_attr = f' stroke-dasharray="{dash[0]:.2f},{dash[1]:.2f}"' if dash else ""
        self._svg_parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width:.2f}"'
            f'{dash_attr} points="{pts_svg}"/>'
        )
        r, g, b = _hex_to_rgb01(color)
        dash_pdf = f"[{dash[0]:.2f} {dash[1]:.2f}] 0 d " if dash else "[] 0 d "
        segs = [f"{float(xs[0]):.2f} {self._py(float(ys[0])):.2f} m"]
        for x, y in zip(xs[1:], ys[1:]):
            segs.append(f"{float(x):.2f} {self._py(float(y)):.2f} l")
        self._pdf_cmds.append(
            f"q 1 J 1 j {r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w {dash_pdf}"
            + " ".join(segs)
            + " S Q"
        )

    def polygon(
        self,
        xs: list[float],
        ys: list[float],
        fill: str,
        stroke: str | None = None,
        stroke_width: float = 0.6,
    ) -> None:
        pts_svg = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))
        st_attr = f' stroke="{stroke}" stroke-width="{stroke_width:.2f}"' if stroke else ' stroke="none"'
        self._svg_parts.append(f'<polygon fill="{fill}"{st_attr} points="{pts_svg}"/>')
        rf, gf, bf = _hex_to_rgb01(fill)
        segs = [f"{xs[0]:.2f} {self._py(ys[0]):.2f} m"]
        for x, y in zip(xs[1:], ys[1:]):
            segs.append(f"{x:.2f} {self._py(y):.2f} l")
        op = "B" if stroke else "f"
        st_cmd = ""
        if stroke:
            rs, gs, bs = _hex_to_rgb01(stroke)
            st_cmd = f" {rs:.3f} {gs:.3f} {bs:.3f} RG {stroke_width:.2f} w"
        self._pdf_cmds.append(f"q {rf:.3f} {gf:.3f} {bf:.3f} rg{st_cmd} " + " ".join(segs) + f" h {op} Q")

    def circle(self, cx: float, cy: float, r_pt: float, fill: str, stroke: str = "#FFFFFF") -> None:
        self._svg_parts.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_pt:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="0.5"/>'
        )
        # Approximate circle via 4 cubic Beziers in PDF
        k = 0.5522847 * r_pt
        py = self._py(cy)
        rf, gf, bf = _hex_to_rgb01(fill)
        rs, gs, bs = _hex_to_rgb01(stroke)
        path = (
            f"{cx + r_pt:.2f} {py:.2f} m "
            f"{cx + r_pt:.2f} {py + k:.2f} {cx + k:.2f} {py + r_pt:.2f} {cx:.2f} {py + r_pt:.2f} c "
            f"{cx - k:.2f} {py + r_pt:.2f} {cx - r_pt:.2f} {py + k:.2f} {cx - r_pt:.2f} {py:.2f} c "
            f"{cx - r_pt:.2f} {py - k:.2f} {cx - k:.2f} {py - r_pt:.2f} {cx:.2f} {py - r_pt:.2f} c "
            f"{cx + k:.2f} {py - r_pt:.2f} {cx + r_pt:.2f} {py - k:.2f} {cx + r_pt:.2f} {py:.2f} c"
        )
        self._pdf_cmds.append(
            f"q {rf:.3f} {gf:.3f} {bf:.3f} rg {rs:.3f} {gs:.3f} {bs:.3f} RG 0.5 w {path} B Q"
        )

    def marker(self, cx: float, cy: float, kind: str, size: float, color: str) -> None:
        if kind == "o":
            self.circle(cx, cy, size, fill=color, stroke="#FFFFFF")
        elif kind == "s":
            self.rect(cx - size, cy - size, 2.0 * size, 2.0 * size, fill=color, stroke="#FFFFFF", stroke_width=0.5)
        elif kind == "^":
            self.polygon(
                [cx, cx - 1.15 * size, cx + 1.15 * size],
                [cy - 1.2 * size, cy + size, cy + size],
                fill=color,
                stroke="#FFFFFF",
                stroke_width=0.5,
            )
        elif kind == "d":
            self.polygon(
                [cx, cx + 1.2 * size, cx, cx - 1.2 * size],
                [cy - 1.2 * size, cy, cy + 1.2 * size, cy],
                fill=color,
                stroke="#FFFFFF",
                stroke_width=0.5,
            )

    def arrow(self, x1: float, y1: float, x2: float, y2: float, color: str = "#1E293B", width: float = 0.9) -> None:
        self.line(x1, y1, x2, y2, color=color, width=width)
        ang = math.atan2(y2 - y1, x2 - x1)
        head = 4.2
        a1 = ang + math.radians(152.0)
        a2 = ang - math.radians(152.0)
        self.polygon(
            [x2, x2 + head * math.cos(a1), x2 + head * math.cos(a2)],
            [y2, y2 + head * math.sin(a1), y2 + head * math.sin(a2)],
            fill=color,
        )

    def text(
        self,
        x: float,
        y: float,
        label: str,
        size: float = 8.0,
        color: str = "#111827",
        anchor: str = "start",
        bold: bool = False,
        rotate_deg: float = 0.0,
    ) -> None:
        weight = "bold" if bold else "normal"
        rot_attr = f' transform="rotate({rotate_deg:.1f} {x:.2f} {y:.2f})"' if abs(rotate_deg) > 1e-3 else ""
        self._svg_parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="{size:.2f}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="{anchor}"{rot_attr}>{html.escape(label)}</text>'
        )
        font_ref = "/F2" if bold else "/F1"
        r, g, b = _hex_to_rgb01(color)
        pdf_lbl = _pdf_escape(label)
        tw = _approx_text_width_pt(pdf_lbl, size, bold=bold)
        offset = 0.5 * tw if anchor == "middle" else (tw if anchor == "end" else 0.0)
        py = self._py(y)
        if abs(rotate_deg - (-90.0)) < 1.0:
            # Rotate +90 deg CCW in PDF coords so text reads bottom-to-top
            tx = x
            ty = py - offset
            tm = f"0 1 -1 0 {tx:.2f} {ty:.2f}"
        elif abs(rotate_deg - 90.0) < 1.0:
            # Rotate -90 deg CW in PDF coords so text reads top-to-bottom
            tx = x
            ty = py + offset
            tm = f"0 -1 1 0 {tx:.2f} {ty:.2f}"
        else:
            tx = x - offset
            ty = py
            tm = f"1 0 0 1 {tx:.2f} {ty:.2f}"
        self._pdf_cmds.append(
            f"q {r:.3f} {g:.3f} {b:.3f} rg BT {font_ref} {size:.2f} Tf {tm} Tm ({pdf_lbl}) Tj ET Q"
        )

    def image_rgb(self, rgb: np.ndarray, x: float, y: float, w: float, h: float) -> None:
        arr = np.asarray(rgb, dtype=np.uint8)
        png_bytes = encode_png_rgb(arr)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        self._svg_parts.append(
            f'<image x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'preserveAspectRatio="none" href="data:image/png;base64,{b64}"/>'
        )
        name = f"/Im{len(self._images) + 1}"
        self._images.append(_RasterImage(name=name, rgb=arr, x=x, y=y, w=w, h=h))
        py = self._py(y + h)
        self._pdf_cmds.append(f"q {w:.2f} 0 0 {h:.2f} {x:.2f} {py:.2f} cm {name} Do Q")

    def to_svg(self) -> str:
        return "\n".join(self._svg_parts) + "\n</svg>\n"

    def to_pdf_bytes(self) -> bytes:
        stream_bytes = ("\n".join(self._pdf_cmds) + "\n").encode("latin-1")
        stream_comp = zlib.compress(stream_bytes, level=6)

        # Build numbered PDF 1.4 objects
        objects: list[bytes] = []
        # 1: Catalog
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        # 2: Pages
        objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")

        # Image XObjects start at object 7
        xobj_entries = " ".join(f"{img.name} {7 + i} 0 R" for i, img in enumerate(self._images))
        xobj_dict = f"/XObject << {xobj_entries} >>" if self._images else ""
        res_dict = f"<< /Font << /F1 5 0 R /F2 6 0 R >> {xobj_dict} >>"
        # 3: Page
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.2f} {self.height:.2f}] "
            f"/Resources {res_dict} /Contents 4 0 R >>".encode("latin-1")
        )
        # 4: Contents
        objects.append(
            b"<< /Length " + str(len(stream_comp)).encode("ascii") + b" /Filter /FlateDecode >>\nstream\n"
            + stream_comp
            + b"\nendstream"
        )
        # 5: Helvetica Regular, 6: Helvetica Bold
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

        for img in self._images:
            ih, iw, _ = img.rgb.shape
            raw = zlib.compress(img.rgb.tobytes(), level=6)
            hdr = (
                f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(raw)} >>\nstream\n"
            ).encode("latin-1")
            objects.append(hdr + raw + b"\nendstream")

        buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for idx, obj_body in enumerate(objects, start=1):
            offsets.append(len(buf))
            buf.extend(f"{idx} 0 obj\n".encode("ascii"))
            buf.extend(obj_body)
            buf.extend(b"\nendobj\n")

        xref_pos = len(buf)
        buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        buf.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        buf.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        return bytes(buf)

    def save_pair(self, stem_path: str | Path) -> tuple[Path, Path]:
        stem = Path(stem_path)
        stem.parent.mkdir(parents=True, exist_ok=True)
        svg_path = stem.with_suffix(".svg")
        pdf_path = stem.with_suffix(".pdf")
        svg_path.write_text(self.to_svg(), encoding="utf-8")
        pdf_path.write_bytes(self.to_pdf_bytes())
        return pdf_path, svg_path


@dataclass
class Axes2D:
    """Cartesian plotting axes inside a VectorCanvas."""

    canvas: VectorCanvas
    x: float
    y: float
    w: float
    h: float
    xlim: tuple[float, float]
    ylim: tuple[float, float]

    def sx(self, xv: float) -> float:
        x0, x1 = self.xlim
        return self.x + ((xv - x0) / max(x1 - x0, 1e-12)) * self.w

    def sy(self, yv: float) -> float:
        y0, y1 = self.ylim
        return self.y + (1.0 - (yv - y0) / max(y1 - y0, 1e-12)) * self.h

    def draw_frame(
        self,
        title: str,
        xlabel: str,
        ylabel: str,
        xticks: list[float],
        yticks: list[float],
        xfmt: str = "{:.0f}",
        yfmt: str = "{:.0f}",
    ) -> None:
        for xt in xticks:
            px = self.sx(xt)
            self.canvas.line(px, self.y, px, self.y + self.h, color="#E2E8F0", width=0.45, dash=(2.5, 2.0))
            self.canvas.line(px, self.y + self.h, px, self.y + self.h + 2.5, color="#1A202C", width=0.65)
            self.canvas.text(px, self.y + self.h + 10.0, xfmt.format(xt), size=7.2, anchor="middle", color="#334155")
        for yt in yticks:
            py = self.sy(yt)
            self.canvas.line(self.x, py, self.x + self.w, py, color="#E2E8F0", width=0.45, dash=(2.5, 2.0))
            self.canvas.line(self.x - 2.5, py, self.x, py, color="#1A202C", width=0.65)
            self.canvas.text(self.x - 4.5, py + 2.5, yfmt.format(yt), size=7.2, anchor="end", color="#334155")
        self.canvas.rect(self.x, self.y, self.w, self.h, fill=None, stroke="#1A202C", stroke_width=0.75)
        if title:
            self.canvas.text(self.x + 0.5 * self.w, self.y - 6.0, title, size=8.4, anchor="middle", bold=True, color="#0F172A")
        if xlabel:
            self.canvas.text(self.x + 0.5 * self.w, self.y + self.h + 21.0, xlabel, size=8.0, anchor="middle", color="#1E293B")
        if ylabel:
            self.canvas.text(self.x - 27.0, self.y + 0.5 * self.h, ylabel, size=8.0, anchor="middle", color="#1E293B", rotate_deg=-90.0)

    def plot_line(
        self,
        xs: list[float] | np.ndarray,
        ys: list[float] | np.ndarray,
        color: str,
        width: float = 1.2,
        dash: tuple[float, float] | None = None,
        marker: str | None = None,
        yerr: list[float] | np.ndarray | None = None,
    ) -> None:
        self.canvas.begin_clip(self.x, self.y, self.w, self.h)
        pxs = [self.sx(float(xv)) for xv in xs]
        pys = [self.sy(float(yv)) for yv in ys]
        self.canvas.polyline(pxs, pys, color=color, width=width, dash=dash)
        if yerr is not None:
            for xv, yv, ev in zip(xs, ys, yerr):
                if ev and float(ev) > 0.0:
                    px = self.sx(float(xv))
                    py_lo = self.sy(float(yv) - float(ev))
                    py_hi = self.sy(float(yv) + float(ev))
                    self.canvas.line(px, py_lo, px, py_hi, color=color, width=0.65)
                    self.canvas.line(px - 2.0, py_lo, px + 2.0, py_lo, color=color, width=0.65)
                    self.canvas.line(px - 2.0, py_hi, px + 2.0, py_hi, color=color, width=0.65)
        if marker:
            for px, py in zip(pxs, pys):
                self.canvas.marker(px, py, marker, size=2.3, color=color)
        self.canvas.end_clip()

    def draw_legend(
        self,
        items: list[tuple[str, str, tuple[float, float] | None, str | None]],
        loc: str = "tr",
        box_w: float = 104.0,
    ) -> None:
        lh = 7.0 + 11.5 * len(items)
        lx = self.x + self.w - box_w - 5.0 if "r" in loc else self.x + 5.0
        ly = self.y + 5.0 if "t" in loc else self.y + self.h - lh - 5.0
        self.canvas.rect(lx, ly, box_w, lh, fill="#FFFFFF", stroke="#CBD5E1", stroke_width=0.6, fill_opacity=0.92)
        for idx, (lbl, col, dash, mkr) in enumerate(items):
            yy = ly + 9.5 + idx * 11.5
            self.canvas.line(lx + 5.0, yy - 2.2, lx + 20.0, yy - 2.2, color=col, width=1.2, dash=dash)
            if mkr:
                self.canvas.marker(lx + 12.5, yy - 2.2, mkr, size=2.0, color=col)
            self.canvas.text(lx + 24.0, yy, lbl, size=6.9, color="#1E293B")


def draw_colorbar(
    canvas: VectorCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    vmin: float,
    vmax: float,
    label: str = "dB",
) -> None:
    grad = np.linspace(1.0, 0.0, 128)[:, None] * np.ones((1, 8))
    rgb = colormap_viridis(grad)
    canvas.image_rgb(rgb, x, y, w, h)
    canvas.rect(x, y, w, h, fill=None, stroke="#1A202C", stroke_width=0.65)
    for frac, val in ((0.0, vmax), (0.5, 0.5 * (vmin + vmax)), (1.0, vmin)):
        yy = y + frac * h
        canvas.line(x + w, yy, x + w + 2.0, yy, color="#1A202C", width=0.6)
        canvas.text(x + w + 3.5, yy + 2.3, f"{val:.0f}", size=6.8, color="#334155")
    canvas.text(x + w * 0.5, y - 5.0, label, size=7.0, anchor="middle", color="#1E293B")
