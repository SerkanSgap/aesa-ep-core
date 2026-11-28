# Building the IEEE Paper (`aesa-ep-core`)

## 1. Regenerate Monte Carlo Data and Vector Figures
From the repository root (`aesa-ep-core/`):

```powershell
python scripts/reproduce_paper.py --trials 30 --rvgpo-trials 20 --stap-trials 20 --v2-trials 20 --workers 6
```

Or run individual stages:

```powershell
python scripts/run_paper_experiments.py --trials 30 --rvgpo-trials 20 --stap-trials 20 --workers 6
python scripts/benchmark_complexity.py --runs 15
python scripts/run_v2_extensions.py --trials 20 --workers 4
python scripts/run_v3_multiprf.py --trials 20 --workers 4
python scripts/generate_paper_figures.py
python scripts/render_paper_preview.py
```

Outputs:
- `paper/data/paper_results.json` and `exp1_vv.csv` .. `exp6_stap_combined.csv`
- `paper/data/exp7_complexity.{json,csv}`
- `paper/data/exp8_v2_extensions.json`, `exp8a_golay_psl.csv`, `exp8b_crosseye_turning.csv`
- `paper/data/exp9_v3_multiprf.json`, `exp9_multiprf_sweep.csv`
- `paper/figures/fig1_architecture.{pdf,svg}` .. `fig8_multiprf_rt.{pdf,svg}`
- `paper/preview_ieee.html` (standalone print-ready two-column HTML preview)
- `paper/aesa_ep_core_ieee_submission.tar.gz` (Overleaf-ready LaTeX + vector PDF bundle)

## 2. Compile LaTeX PDF (`IEEEtran`)
If a TeX distribution (TeX Live or MiKTeX with `IEEEtran.cls`) is available locally, or after uploading `paper/` to Overleaf:

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The manuscript uses standard `IEEEtran`, ASCII-safe LaTeX escapes (`--`, `---`, math symbols), and vector PDF 1.4 figures generated directly from the verified data bundle.
