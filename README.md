# aesa-ep-core

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24635242.svg)](https://doi.org/10.5281/zenodo.24635242)

Deterministic baseband I/Q signal processing, Electronic Protection (EP/ECCM), and Space-Time Adaptive Processing (STAP) testbed for a sub-arrayed X-band (`10.0 GHz`) `16x16 -> 4x4` AESA radar with 6-bit phase shifters.

## Scope and Architecture

All propagation, array combining, Electronic Attack (EA), Electronic Protection (EP), Kalman gating, and STAP stages are implemented strictly deterministically in `numpy` and `scipy` without machine learning heuristics or external datasets.

- **Front-End & Channel (`array.py`, `geometry.py`, `channel.py`, `waveform.py`)**: Disjoint `4x4` subarray combining matrix `T` preserving exact `sigma_n^2 * diag(T^H T)` thermal noise scaling under T/R faults; stop-and-hop kinematics with optional radial acceleration (`ar_mps2`) and angular turn rates (`az_rate_radps`, `el_rate_radps`); Taylor (`-55 dB`) LFM, 16-subpulse phase coding, and Prouhet-Thue-Morse (PTM) 64-chip Golay complementary pulse pairs.
- **Electronic Attack Models (`ea.py`, `clutter.py`)**: Broadband sidelobe noise, periodic/multi-repeat ISRJ, two-source retrodirective Cross-Eye with dispersion, synchronized/unsynchronized RVGPO, and look-down ground clutter with truncated Karhunen-Loeve ICM.
- **Electronic Protection, Multi-PRF & STAP (`ep.py`, `tracker.py`, `multiprf.py`, `stap.py`, `complexity.py`)**:
  1. Power-censored (`15%`), diagonally loaded (`5 dB`) three-constraint derivative LCMV monopulse with optional RMB snapshot decimation (`K=512`).
  2. Blind pulse-support ISRJ segmentation, regime-adaptive closing/dilation, fractional masked OMP (`minimize_scalar`), `+/-5`-bin Doppler mask propagation, and LS ISL-minimizing mismatched filters.
  3. Dual quadrature (`|Im(M)|`) + `P_perp`-projected subarray wavefront curvature detector paired with closed-loop `+250 MHz` frequency agility.
  4. Closed-loop 4-state (`[R, v_r, u, v]`) and 6-state constant-angular-rate (`[R, v_r, u, v, u_dot, v_dot]`) Kalman tracker with circular log-parabolic Doppler interpolation and `d^2 <= 25` Mahalanobis RVGPO gating.
  5. Summed-area integral-image 2D CA-CFAR, lazy per-peak monopulse extraction (`10.88x` RD FLOP reduction; `7.08x` full-EP FLOP reduction with RMB-512), staggered 3-PRF CRT velocity unfolding (`+/-749.5 m/s` at X-band), Perry-DiPietro-Fante Keystone range-walk compensation, post-Doppler `3x16` (`48`-DOF) AMF JDL-STAP, and analytical CPI FLOP estimator.

## Installation

```bash
pip install -e .
```

## Verification & Paper Reproduction

Run all unit, analytical V&V, and manuscript reproducibility checks:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Regenerate all Monte Carlo sweeps, complexity benchmarks, Golay PTM/maneuvering extensions, staggered multi-PRF/Keystone trials, `8` vector figures (PDF 1.4 + SVG), and the IEEE TAES two-column HTML preview:

```bash
python scripts/reproduce_paper.py
```

For LaTeX compilation (Overleaf or local TeX Live / MiKTeX), use [paper/main.tex](paper/main.tex), [paper/references.bib](paper/references.bib) (`29` verified citations), or the packaged archive `paper/aesa_ep_core_ieee_submission.tar.gz`.
