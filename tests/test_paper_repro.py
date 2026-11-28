"""Automated integrity, citation, figure, and reproducibility tests for the IEEE paper."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"

BANNED_AI_PHRASES = (
    "cutting-edge",
    "revolutionary",
    "robust",
    "comprehensive",
    "seamless",
    "novel paradigm",
    "delve",
    "leverage",
    "foster",
    "pivotal",
    "notably",
    "crucial",
    "harness",
    "it is worth noting",
    "showcase",
    "digital twin",
    "holistic",
    "synergy",
    "landscape",
    "underscore",
    "elevate",
    "game-changer",
    "paramount",
    "unprecedented",
)


class PaperReproTestSuite(unittest.TestCase):
    def test_bibtex_citations_exact_bijection(self) -> None:
        tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
        bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

        bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
        self.assertGreaterEqual(len(bib_keys), 29)

        cited_keys: set[str] = set()
        for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
            for k in grp.split(","):
                cited_keys.add(k.strip())

        undefined = cited_keys - bib_keys
        orphan = bib_keys - cited_keys
        self.assertEqual(undefined, set(), f"Undefined BibTeX keys in main.tex: {undefined}")
        self.assertEqual(orphan, set(), f"Uncited orphan BibTeX keys in references.bib: {orphan}")

    def test_latex_structure_ascii_and_environments(self) -> None:
        tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
        self.assertIn(r"\documentclass[journal]{IEEEtran}", tex)
        self.assertIn(r"\bibliographystyle{IEEEtran}", tex)
        self.assertIn(r"\bibliography{references}", tex)

        # Ensure standard pdflatex ASCII cleanliness (no raw Unicode math symbols/dashes)
        non_ascii = [(i + 1, ch) for i, ch in enumerate(tex) if ord(ch) > 127]
        self.assertEqual(non_ascii, [], f"Non-ASCII characters found in main.tex: {non_ascii[:10]}")

        begins = re.findall(r"\\begin\{([^}]+)\}", tex)
        ends = re.findall(r"\\end\{([^}]+)\}", tex)
        self.assertEqual(len(begins), len(ends), "Mismatched \\begin / \\end counts in main.tex")
        for env in set(begins) | set(ends):
            self.assertEqual(begins.count(env), ends.count(env), f"Environment mismatch for {env}")

    def test_zero_banned_ai_phrases_and_exclamation(self) -> None:
        for fname in ("main.tex", "preview_ieee.html"):
            fpath = PAPER_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing {fpath}")
            txt = fpath.read_text(encoding="utf-8")
            if fname == "preview_ieee.html":
                # Exclude third-party bibliography titles (e.g., Wang & Xia TSP 2010).
                txt = re.sub(r'<ol class="refs">.*?</ol>', "", txt, flags=re.S)
            low = txt.lower()
            for phrase in BANNED_AI_PHRASES:
                self.assertNotRegex(
                    low,
                    rf"\b{re.escape(phrase)}\b",
                    f"Banned AI-style phrase '{phrase}' found in {fname}",
                )
        # Ensure zero exclamation marks in LaTeX body text (ignoring [!t] float specifiers and \! kerning)
        tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
        tex_no_comments = "\n".join(line.split("%", 1)[0] for line in tex.splitlines())
        tex_prose = re.sub(r"\[![htbp!]+\]|\\!", "", tex_no_comments)
        self.assertNotIn("!", tex_prose)

    def test_vector_pdf_and_svg_figures_valid(self) -> None:
        tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
        inc_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
        self.assertEqual(len(inc_figs), 8)

        for rel in inc_figs:
            pdf_path = PAPER_DIR / rel
            svg_path = pdf_path.with_suffix(".svg")
            self.assertTrue(pdf_path.exists(), f"Missing PDF figure: {pdf_path}")
            self.assertTrue(svg_path.exists(), f"Missing SVG figure: {svg_path}")

            raw = pdf_path.read_bytes()
            self.assertTrue(raw.startswith(b"%PDF-1.4"), f"Invalid PDF header in {pdf_path}")
            self.assertTrue(raw.rstrip().endswith(b"%%EOF"), f"Missing %%EOF in {pdf_path}")

            # Verify every active 'n' xref byte offset points directly to '<id> 0 obj'
            xref_match = re.search(rb"xref\n0 (\d+)\n(.*?)trailer", raw, flags=re.S)
            self.assertIsNotNone(xref_match, f"Missing xref table in {pdf_path}")
            n_entries = int(xref_match.group(1))
            entries = xref_match.group(2).decode("ascii").splitlines()
            self.assertEqual(len(entries), n_entries)
            for idx, line in enumerate(entries[1:], start=1):
                off = int(line.split()[0])
                expected_prefix = f"{idx} 0 obj".encode("ascii")
                self.assertTrue(
                    raw[off : off + len(expected_prefix)] == expected_prefix,
                    f"Corrupt xref offset {off} for obj {idx} in {pdf_path}",
                )

            # Verify standalone SVG XML well-formedness
            tree = ET.parse(svg_path)
            self.assertTrue(tree.getroot().tag.endswith("svg"))

    def test_paper_data_json_sanity_and_claims(self) -> None:
        data_path = PAPER_DIR / "data" / "paper_results.json"
        self.assertTrue(data_path.exists())
        d = json.loads(data_path.read_text(encoding="utf-8"))

        # Check recursive finiteness
        def _check_finite(obj: object) -> None:
            if isinstance(obj, float):
                self.assertTrue(math.isfinite(obj))
            elif isinstance(obj, dict):
                for v in obj.values():
                    _check_finite(v)
            elif isinstance(obj, list):
                for v in obj:
                    _check_finite(v)

        _check_finite(d)

        # Coupled P_perp claim check (63.3% unprojected false alarms -> 0% projected)
        p4a = d["exp4_crosseye"]["coupled_pperp_ablation"]
        pt_row = next(r for r in p4a if "Point Target" in r["condition"])
        self.assertGreaterEqual(pt_row["unproj_trigger_rate"], 0.50)
        self.assertLessEqual(pt_row["proj_trigger_rate"], 0.02)

        # Proposed ISRJ M4 check
        for row in d["exp3_isrj"]["ablation"]:
            self.assertGreaterEqual(row["M4_proposed_pd"], 0.95)
            self.assertLessEqual(row["M4_proposed_false_mean"], 0.05)

        # Look-down JDL-STAP suppression check
        for row in d["exp6_stap"]["stap_monte_carlo"]:
            self.assertGreaterEqual(row["clutter_suppression_mean_db"], 30.0)

    def test_v2_complexity_extension_data_and_tarball(self) -> None:
        import tarfile

        for name in ("exp7_complexity.json", "exp8_v2_extensions.json", "exp9_v3_multiprf.json"):
            p = PAPER_DIR / "data" / name
            self.assertTrue(p.exists(), f"Missing {p}")

        c_data = json.loads((PAPER_DIR / "data" / "exp7_complexity.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(float(c_data["flops_full_cpi"]["cpi_duration_ms"]), 6.4, places=3)
        self.assertGreater(float(c_data["flops_full_cpi"]["stages"]["ep_total_no_stap"]["mflops"]), 500.0)
        self.assertLess(float(c_data["flops_v3_optimized_rmb512"]["stages"]["ep_total_no_stap"]["mflops"]), 150.0)

        v2 = json.loads((PAPER_DIR / "data" / "exp8_v2_extensions.json").read_text(encoding="utf-8"))
        self.assertIn("meta", v2)
        self.assertAlmostEqual(float(v2["part8b_maneuver"]["rvgpo_maneuver"]["ep_break_rate"]), 0.0, places=3)
        self.assertAlmostEqual(float(v2["part8b_maneuver"]["rvgpo_maneuver"]["rvgpo_flag_rate"]), 1.0, places=3)

        v3 = json.loads((PAPER_DIR / "data" / "exp9_v3_multiprf.json").read_text(encoding="utf-8"))
        self.assertIn("meta", v3)
        self.assertAlmostEqual(float(v3["part9b_blind_speed_crossing"]["multiprf_break_rate"]), 0.0, places=3)
        self.assertGreater(float(v3["part9c_keystone_rcm"]["keystone_gain_db"]), 3.0)
        c5 = next(r for r in v3["part9d_sixstate_crosseye"] if r["cpi"] == 5)
        self.assertLess(float(c5["state6_ang_err_mean_deg"]), float(c5["state4_ang_err_mean_deg"]) * 0.4)

        tgz = PAPER_DIR / "aesa_ep_core_ieee_submission.tar.gz"
        self.assertTrue(tgz.exists(), f"Missing Overleaf submission tarball: {tgz}")
        with tarfile.open(tgz, "r:gz") as tf:
            members = set(tf.getnames())
        for req in ("main.tex", "references.bib", "README_BUILD.md"):
            self.assertIn(req, members)
        for k in range(1, 9):
            self.assertTrue(any(m.endswith(".pdf") and f"fig{k}_" in m for m in members))


if __name__ == "__main__":
    unittest.main()
