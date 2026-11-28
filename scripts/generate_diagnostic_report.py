"""CLI runner to generate the standalone Phase 7 HTML/SVG diagnostic report."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from aesa_ep.report import generate_diagnostic_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate standalone HTML/SVG diagnostic report.")
    parser.add_argument("--out", type=str, default="outputs/diagnostic_report.html")
    parser.add_argument("--stress-json", type=str, default="outputs/phase4/stress_report.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    stress_arg = Path(args.stress_json) if args.stress_json else None
    out_path = generate_diagnostic_report(
        args.out,
        seed=args.seed,
        stress_json_path=stress_arg,
    )
    elapsed = time.perf_counter() - t0
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Generated {out_path} ({size_kb:.1f} KiB) in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
