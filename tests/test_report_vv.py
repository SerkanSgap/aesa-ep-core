"""Verification tests for Phase 7 lossless PNG encoder and HTML/SVG report."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

import numpy as np

from aesa_ep.benchmark import (
    StressReport,
    sweep_crosseye_agility,
    sweep_isrj_jsr_duty,
    sweep_rvgpo_engagement,
    sweep_sidelobe_tr_degradation,
)
from aesa_ep.report import encode_png_rgb, generate_diagnostic_report


class TestReportVV(unittest.TestCase):
    def test_png_encoder_valid_chunks_and_crc(self) -> None:
        rgb = np.zeros((12, 16, 3), dtype=np.uint8)
        rgb[:, :, 0] = 200
        rgb[3:8, 4:10, 1] = 150
        png = encode_png_rgb(rgb)

        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        pos = 8
        chunks: dict[bytes, bytes] = {}
        while pos < len(png):
            length = struct.unpack("!I", png[pos : pos + 4])[0]
            tag = png[pos + 4 : pos + 8]
            payload = png[pos + 8 : pos + 8 + length]
            crc_stored = struct.unpack("!I", png[pos + 8 + length : pos + 12 + length])[0]
            crc_calc = zlib.crc32(tag + payload) & 0xFFFFFFFF
            self.assertEqual(crc_stored, crc_calc)
            chunks[tag] = payload
            pos += 12 + length

        w, h, bit_depth, color_type, _, _, _ = struct.unpack("!IIBBBBB", chunks[b"IHDR"])
        self.assertEqual((w, h, bit_depth, color_type), (16, 12, 8, 2))
        raw = zlib.decompress(chunks[b"IDAT"])
        self.assertEqual(len(raw), 12 * (1 + 16 * 3))
        self.assertIn(b"IEND", chunks)

    def test_generate_diagnostic_report_self_contained_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Supply precomputed minimal stress JSON so test runs rapidly
            from dataclasses import asdict
            from aesa_ep.benchmark import _sanitize_json

            rep = StressReport(
                seed=11,
                n_trials=1,
                sidelobe=tuple(sweep_sidelobe_tr_degradation((20.0,), (0.0,), n_trials=1, seed=11)),
                isrj=tuple(sweep_isrj_jsr_duty((15.0,), ((1.0, 1),), n_trials=1, seed=11)),
                crosseye=tuple(sweep_crosseye_agility((32.0,), (2.0,), n_trials=1, seed=11)),
                rvgpo=tuple(sweep_rvgpo_engagement((16.0,), (50.0,), n_trials=1, seed=11)),
            )
            stress_path = tmp / "stress.json"
            stress_path.write_text(json.dumps(_sanitize_json(asdict(rep))), encoding="utf-8")

            html_path = tmp / "report.html"
            out = generate_diagnostic_report(html_path, seed=11, stress_json_path=stress_path)
            doc = out.read_text(encoding="utf-8")

            self.assertTrue(doc.startswith("<!DOCTYPE html>"))
            doc_no_svg_ns = doc.replace('xmlns="http://www.w3.org/2000/svg"', "")
            self.assertNotIn("http://", doc_no_svg_ns)
            self.assertNotIn("https://", doc_no_svg_ns)
            self.assertNotIn("<script", doc.lower())
            self.assertGreaterEqual(doc.count("<svg"), 6)
            self.assertGreaterEqual(doc.count("data:image/png;base64,"), 4)
            for fig in ("Figure 1:", "Figure 2:", "Figure 3:", "Figure 4:"):
                self.assertIn(fig, doc)
            lower = doc.lower()
            for banned in (
                "cutting-edge",
                "next-gen",
                "digital twin",
                "cockpit",
                "seamless",
                "comprehensive",
                "showcase",
            ):
                self.assertNotIn(banned, lower)


if __name__ == "__main__":
    unittest.main()
