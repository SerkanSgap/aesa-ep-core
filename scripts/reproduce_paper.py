"""Single-command reproducibility runner for aesa-ep-core benchmarks and paper."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce all paper data, figures, preview, and tests.")
    parser.add_argument("--quick", action="store_true", help="Run reduced-trial smoke pass for CI sanity.")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    py = sys.executable
    if args.quick:
        _run([py, "scripts/run_paper_experiments.py", "--trials", "3", "--rvgpo-trials", "3", "--stap-trials", "3", "--workers", str(args.workers)])
        _run([py, "scripts/benchmark_complexity.py", "--runs", "3"])
        _run([py, "scripts/run_v2_extensions.py", "--trials", "3"])
        _run([py, "scripts/run_v3_multiprf.py", "--trials", "3"])
    else:
        _run([py, "scripts/run_paper_experiments.py", "--trials", "30", "--rvgpo-trials", "20", "--stap-trials", "20", "--workers", str(args.workers)])
        _run([py, "scripts/benchmark_complexity.py", "--runs", "15"])
        _run([py, "scripts/run_v2_extensions.py", "--trials", "20"])
        _run([py, "scripts/run_v3_multiprf.py", "--trials", "20", "--workers", str(args.workers)])

    _run([py, "scripts/generate_paper_figures.py"])
    _run([py, "scripts/render_paper_preview.py"])
    _run([py, "-m", "unittest", "discover", "-s", "tests", "-v"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
