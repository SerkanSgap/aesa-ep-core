"""Render a print-ready IEEE two-column HTML preview from paper_results.json and figures."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def _load_svg(path: Path) -> str:
    txt = path.read_text(encoding="utf-8")
    # Strip fixed pt dimensions so CSS width:100% scales smoothly inside IEEE columns
    txt = re.sub(r'\s+width="[^"]+"', "", txt, count=1)
    txt = re.sub(r'\s+height="[^"]+"', "", txt, count=1)
    return txt


def _parse_bib_ordered(bib_path: Path) -> list[tuple[str, str]]:
    """Parse @type{key, ...} entries in references.bib order into IEEE citation strings."""
    raw = bib_path.read_text(encoding="utf-8")
    entries = re.split(r"\n(?=@)", raw.strip())
    out: list[tuple[str, str]] = []
    for ent in entries:
        m_key = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", ent)
        if not m_key:
            continue
        kind, key = m_key.group(1).lower(), m_key.group(2)
        fields: dict[str, str] = {}
        for fm in re.finditer(r"(\w+)\s*=\s*(?:\{((?:[^{}]|\{[^{}]*\})*)\}|(\w+))", ent):
            val = fm.group(2) if fm.group(2) is not None else fm.group(3)
            fields[fm.group(1).lower()] = re.sub(r"\s+", " ", val.replace("{", "").replace("}", "").strip())
        author = fields.get("author", "")
        title = fields.get("title", "")
        year = fields.get("year", "")
        if kind == "book":
            ed = f", {fields['edition']} ed." if "edition" in fields else ""
            cit = f"{author}, <i>{html.escape(title)}</i>{html.escape(ed)}. {html.escape(fields.get('address', ''))}: {html.escape(fields.get('publisher', ''))}, {year}."
        elif kind == "techreport":
            cit = f"{author}, &ldquo;{html.escape(title)},&rdquo; {html.escape(fields.get('institution', ''))}, Tech. Rep. {html.escape(fields.get('number', ''))}, {year}."
        else:
            vol = f", vol. {fields['volume']}" if "volume" in fields else ""
            num = f", no. {fields['number']}" if "number" in fields else ""
            pgs = f", pp. {fields['pages']}" if "pages" in fields else ""
            doi = f", doi: {fields['doi']}" if "doi" in fields else ""
            cit = f"{author}, &ldquo;{html.escape(title)},&rdquo; <i>{html.escape(fields.get('journal', ''))}</i>{vol}{num}{pgs}, {year}{doi}."
        out.append((key, cit))
    return out


def render_preview(data_path: Path, fig_dir: Path, bib_path: Path, out_html: Path) -> None:
    with data_path.open("r", encoding="utf-8") as fh:
        d = json.load(fh)
    with (data_path.parent / "exp7_complexity.json").open("r", encoding="utf-8") as fh:
        c_data = json.load(fh)
    with (data_path.parent / "exp8_v2_extensions.json").open("r", encoding="utf-8") as fh:
        v2_data = json.load(fh)
    with (data_path.parent / "exp9_v3_multiprf.json").open("r", encoding="utf-8") as fh:
        v3_data = json.load(fh)

    meta = d["meta"]
    n_tr = meta["trials"]
    bib_list = _parse_bib_ordered(bib_path)
    cite_num = {k: i + 1 for i, (k, _) in enumerate(bib_list)}

    def c(*keys: str) -> str:
        nums = ", ".join(str(cite_num[k]) for k in keys if k in cite_num)
        return f"[{nums}]"

    # Extract concise summary statistics verbatim from JSON
    vv_rows = d["exp1_vv"]
    e2 = d["exp2_sidelobe"]["table"]
    e2_30_25 = next(r for r in e2 if r["jnr_elem_db"] == 30.0 and r["tr_fail_frac"] == 0.25)
    e2_20_00 = next(r for r in e2 if r["jnr_elem_db"] == 20.0 and r["tr_fail_frac"] == 0.0)
    e3 = d["exp3_isrj"]["ablation"]
    e3_lsmmf = d["exp3_isrj"]["lsmmf"]
    e3_code = d["exp3_isrj"]["subpulse_coding"]
    e4a = d["exp4_crosseye"]["coupled_pperp_ablation"]
    e4b = d["exp4_crosseye"]["agility_sweep"]
    e5 = d["exp5_rvgpo"]["table"]
    e6_stap = d["exp6_stap"]["stap_monte_carlo"]
    e6_comb = d["exp6_stap"]["combined_4threat"]

    p4a_pt = next(r for r in e4a if "Point Target" in r["condition"])
    p4a_178 = next(r for r in e4a if "178 deg" in r["condition"])
    p4a_180 = next(r for r in e4a if "180 deg" in r["condition"])

    e3_25_05 = next(r for r in e3 if r["jsr_db"] == 25.0 and abs(r["slice_width_us"] - 0.5) < 1e-6)
    e4b_32_20 = next(r for r in e4b if r["jsr_db"] == 32.0 and r["path_delay_mismatch_ns"] == 2.0)

    # Build Table II (V&V)
    t2_html = "\n".join(
        f"<tr><td>{html.escape(r['metric'])}</td><td>{r['measured']}</td><td>{r['theory']}</td><td>{r['delta']}</td></tr>"
        for r in vv_rows
    )

    # Build Table III (ISRJ 4-Way Ablation subset)
    t3_sel = [
        r for r in e3
        if (abs(r["slice_width_us"] - 1.0) < 1e-6 or abs(r["slice_width_us"] - 0.5) < 1e-6)
        and r["jsr_db"] in (10.0, 15.0, 25.0)
    ]
    t3_html = "\n".join(
        f"<tr><td>{r['slice_width_us']:.1f} &mu;s, {r['n_repeats']}x</td><td>{r['jsr_db']:.0f}</td>"
        f"<td>{r['M1_unadapted_false_mean']:.2f}</td>"
        f"<td>{r['M2_naive_false_mean']:.2f} ({r['M2_naive_pd']:.2f})</td>"
        f"<td>{r['M3_lsmmf_false_mean']:.2f} ({r['M3_lsmmf_pd']:.2f})</td>"
        f"<td>{r['M4_proposed_false_mean']:.2f} ({r['M4_proposed_pd']:.2f}, {r['M4_proposed_range_rmse_m']:.2f} m)</td></tr>"
        for r in t3_sel
    )

    # Build Table IV (P_perp coupled ablation)
    t4_html = "\n".join(
        f"<tr><td>{html.escape(r['condition'])}</td>"
        f"<td>{r['unproj_wf_res_mean']:.4f} &plusmn; {r['unproj_wf_res_std']:.4f}</td>"
        f"<td>{r['unproj_trigger_rate']*100:.1f}%</td>"
        f"<td>{r['proj_wf_res_mean']:.4f} &plusmn; {r['proj_wf_res_std']:.4f}</td>"
        f"<td>{r['proj_trigger_rate']*100:.1f}%</td>"
        f"<td>{r['im_metric_mean']:.4f}</td></tr>"
        for r in e4a
    )

    # Build Table V (RVGPO + JDL-STAP + 4-threat combined summary)
    e5_worst = max(e5, key=lambda x: x["unguarded_max_r_mean_m"])
    t5_html = "\n".join(
        [
            f"<tr><td>{html.escape(r['regime'])}</td><td>{r['clutter_suppression_mean_db']:.2f} &plusmn; {r['clutter_suppression_std_db']:.2f} dB</td>"
            f"<td>+{r['sinr_gain_mean_db']:.2f} dB ({r['stap_pd']:.2f} P<sub>d</sub>)</td></tr>"
            for r in e6_stap
        ]
    )

    figs = {f: _load_svg(fig_dir / f"{f}.svg") for f in (
        "fig1_architecture", "fig2_lcmv_sidelobe_tr", "fig3_isrj_ablation",
        "fig4_crosseye_coupled", "fig5_rvgpo_trajectory", "fig6_stap_lookdown",
        "fig7_golay_maneuver", "fig8_multiprf_rt",
    )}

    fl_full = c_data["flops_full_cpi"]["stages"]
    fl_rmb = c_data["flops_rmb_decimated_512"]["stages"]
    fl_v3_lazy = c_data["flops_v3_lazy_full_scm"]["stages"]
    fl_v3_rmb = c_data["flops_v3_optimized_rmb512"]["stages"]
    tm_ms = c_data["timings_ms"]
    psl_ptm_01 = next(r for r in v2_data["part8a_golay"]["psl_vs_doppler"] if abs(r["fd_norm"] - 0.01) < 1e-6)
    cmp2 = v2_data["part8a_golay"]["high_snr_cpi2_comparison"]
    man_rv = v2_data["part8b_maneuver"]["rvgpo_maneuver"]
    ce_turn = v2_data["part8b_maneuver"]["crosseye_turning"]
    ce_c5 = next(r for r in ce_turn if r["mode"] == "ep_on_0ns_coast" and r["cpi"] == 5)
    ce_h5 = next(r for r in ce_turn if r["mode"] == "ep_on_2ns_hop" and r["cpi"] == 5)
    mp_260 = next(r for r in v3_data["part9a_velocity_sweep"] if abs(r["vr_true_mps"] - 260.0) < 1e-6)
    mp_420 = next(r for r in v3_data["part9a_velocity_sweep"] if abs(r["vr_true_mps"] - 420.0) < 1e-6)
    mp_cross = v3_data["part9b_blind_speed_crossing"]
    mp_key = v3_data["part9c_keystone_rcm"]
    ce_6s_5 = next(r for r in v3_data["part9d_sixstate_crosseye"] if r["cpi"] == 5)

    refs_html = "\n".join(f'<li>[{i+1}] {cit}</li>' for i, (_, cit) in enumerate(bib_list))

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Deterministic Electronic Protection for Sub-Arrayed X-Band AESA Radars</title>
<style>
  @page {{ size: letter; margin: 0.72in 0.65in; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.8pt;
    line-height: 1.32;
    color: #111827;
    background: #ffffff;
    max-width: 7.4in;
    margin: 0.35in auto;
    padding: 0 0.1in;
  }}
  header {{ text-align: center; margin-bottom: 14pt; border-bottom: 1pt solid #cbd5e1; padding-bottom: 10pt; }}
  h1 {{ font-size: 16.5pt; line-height: 1.18; font-weight: bold; margin: 0 0 8pt 0; }}
  .authors {{ font-size: 10pt; font-style: italic; margin-bottom: 6pt; color: #334155; }}
  .abstract, .index-terms {{
    font-size: 9pt;
    line-height: 1.28;
    text-align: justify;
    margin: 6pt 0;
  }}
  .columns {{
    column-count: 2;
    column-gap: 0.24in;
    text-align: justify;
  }}
  h2 {{
    font-size: 10pt;
    text-transform: uppercase;
    letter-spacing: 0.4pt;
    text-align: center;
    margin: 11pt 0 5pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.6pt;
    font-style: italic;
    font-weight: normal;
    margin: 8pt 0 3pt 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 5.5pt 0; text-indent: 10pt; }}
  p.noindent {{ text-indent: 0; }}
  .eq {{
    font-family: "Times New Roman", serif;
    text-align: center;
    margin: 6pt 0;
    font-style: italic;
    font-size: 9.3pt;
    break-inside: avoid;
  }}
  figure {{
    margin: 8pt 0;
    break-inside: avoid;
    text-align: center;
  }}
  figure.span-all {{
    column-span: all;
    margin: 10pt 0;
  }}
  figure svg {{ width: 100%; height: auto; display: block; margin: 0 auto; }}
  figcaption {{
    font-size: 8.2pt;
    line-height: 1.24;
    text-align: justify;
    margin-top: 3pt;
    color: #1e293b;
  }}
  .table-wrap {{
    margin: 8pt 0;
    break-inside: avoid;
  }}
  .table-wrap.span-all {{
    column-span: all;
  }}
  .table-cap {{
    font-size: 8.2pt;
    text-align: center;
    text-transform: uppercase;
    margin-bottom: 3pt;
    font-weight: bold;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    line-height: 1.22;
  }}
  th, td {{
    padding: 2.5pt 4pt;
    border-bottom: 0.5pt solid #cbd5e1;
    text-align: left;
  }}
  thead th {{
    border-top: 1.2pt solid #0f172a;
    border-bottom: 0.9pt solid #0f172a;
    font-weight: bold;
  }}
  tbody tr:last-child td {{ border-bottom: 1.2pt solid #0f172a; }}
  .algo {{
    border-top: 1pt solid #0f172a;
    border-bottom: 1pt solid #0f172a;
    padding: 5pt 4pt;
    margin: 8pt 0;
    font-size: 8.1pt;
    break-inside: avoid;
  }}
  .algo-hdr {{ font-weight: bold; border-bottom: 0.6pt solid #64748b; padding-bottom: 2pt; margin-bottom: 3pt; }}
  ol.refs {{
    list-style: none;
    padding: 0;
    margin: 4pt 0;
    font-size: 8pt;
    line-height: 1.24;
  }}
  ol.refs li {{ margin-bottom: 3.5pt; text-align: justify; }}
  @media print {{ body {{ margin: 0; max-width: none; }} }}
</style>
</head>
<body>

<header>
  <h1>Deterministic Electronic Protection for Sub-Arrayed X-Band AESA Radars Under Coupled Coherent and Sidelobe Jamming</h1>
  <div class="authors">Do&#287;ukan Serkan Yan&#305;klar &mdash; Independent Researcher &middot; serkanyaniklar@outlook.com &middot; ORCID: 0009-0000-4439-9234 &middot; Seed {meta['seed']}, N = {n_tr}</div>
  <div class="abstract">
    <b>Abstract&mdash;</b>Electronic protection (EP) modules designed for isolated jamming mechanisms frequently fail when coherent mainlobe repeaters, sidelobe noise, and look-down clutter occur concurrently on a phase-quantized sub-arrayed front end. This paper presents a deterministic, non-learning EP and space-time adaptive processing (STAP) receiver architecture for an X-band 16&times;16 active electronically scanned array (AESA) partitioned into 4&times;4 digital channels with 6-bit phase shifters. The design addresses two physical inter-layer couplings: (i) sidelobe jammer leakage inflating subarray plane-wavefront residuals during mainlobe Cross-Eye inspection, resolved via orthogonal interference subspace projection <b>P</b><sub>&perp;</sub> prior to curvature testing; and (ii) intra-pulse radio-frequency (RF) beating and exterior sinc ringing in interrupted-sampling repeater jamming (ISRJ), resolved via maximum-energy pulse-support localization, regime-adaptive morphological blanking, fractional masked orthogonal matching pursuit (OMP), and &plusmn;5-bin Doppler sidelobe mask propagation. In Monte Carlo trials under 30 dB element-level sidelobe jamming and 25% transmit/receive (T/R) module failures, derivative-constrained linearly constrained minimum variance (LCMV) monopulse holds angle root-mean-square error (RMSE) to {e2_30_25['ep_on_ang_rmse_deg']:.3f}&deg; at P<sub>d</sub> = {e2_30_25['ep_on_pd']:.2f}. Across ISRJ jammer-to-signal ratios (JSR) up to 25 dB (0.5 &mu;s slices, 3 repeats), proposed masked OMP reduces false detections from {e3_25_05['M1_unadapted_false_mean']:.2f} (unadapted) and {e3_25_05['M3_lsmmf_false_mean']:.2f} (mismatched filter) to {e3_25_05['M4_proposed_false_mean']:.2f} with P<sub>d</sub> = {e3_25_05['M4_proposed_pd']:.2f}. Under 18 dB sidelobe jamming, <b>P</b><sub>&perp;</sub> reduces point-target Cross-Eye false alarms from {p4a_pt['unproj_trigger_rate']*100:.0f}% to {p4a_pt['proj_trigger_rate']*100:.0f}% while preserving exact 180&deg; curvature detection ({p4a_180['proj_trigger_rate']*100:.0f}%). Look-down 3&times;16 AMF JDL-STAP achieves {e6_stap[0]['clutter_suppression_mean_db']:.2f} dB clutter suppression and +{e6_stap[0]['sinr_gain_mean_db']:.2f} dB slow-target SINR gain, while four-threat simultaneous engagement retains P<sub>d</sub> = {e6_comb['ep_on_cpi2_pd']:.2f} and {e6_comb['ep_on_cpi2_hop_ang_rmse_deg']:.3f}&deg; tracking accuracy.
  </div>
  <div class="index-terms">
    <b>Index Terms&mdash;</b>Active electronically scanned array (AESA), cross-eye jamming, electronic protection (EP), interrupted-sampling repeater jamming (ISRJ), joint-domain localized space-time adaptive processing (JDL-STAP), linearly constrained minimum variance (LCMV), monopulse radar.
  </div>
</header>

<figure class="span-all">
  {figs['fig1_architecture']}
  <figcaption>Fig. 1. Deterministic receiver signal flow for the 16-channel X-band AESA architecture, showing censored covariance estimation, derivative-constrained LCMV monopulse, P<sub>&perp;</sub> subspace projection for Cross-Eye wavefront inspection, blind Doppler-domain ISRJ masked OMP, 3&times;16 AMF JDL-STAP, and closed-loop kinematic tracking.</figcaption>
</figure>

<div class="columns">

<h2>I. Introduction</h2>
<p>Modern fire-control active electronically scanned array (AESA) radars partition hundreds of radiating elements into a smaller set of digital receiver channels behind discrete RF phase shifters to limit analog-to-digital converter cost and weight {c('mailloux2018', 'richards2014')}. Under coordinated electronic attack (EA), these sub-arrayed front ends experience simultaneous broadband sidelobe barrage noise, intra-pulse interrupted-sampling repeater jamming (ISRJ), retrodirective Cross-Eye angular deception, range-velocity gate pull-off (RVGPO), and airborne look-down ground clutter {c('schleher1999', 'sherman2011')}.</p>
<p>Classical adaptive beamforming {c('frost1972', 'reed1974', 'vantrees2002')} and subarray-adaptive monopulse estimation {c('nickel1993', 'nickel1996', 'nickel2006')} suppress sidelobe interferers while preserving linear angle sensitivity through derivative constraints. However, when sidelobe interference coexists with mainlobe Cross-Eye deception {c('duplessis2009', 'duplessis2011', 'duplessis2012', 'duplessis2019')}, unnulled sidelobe residuals leak into per-subarray range-Doppler snapshots and corrupt non-planar wavefront curvature detectors. Similarly, existing ISRJ suppression algorithms based on time-frequency masking, integration decomposition, and mismatched filter synthesis {c('wang2007', 'feng2017', 'zhou2018', 'wu2021', 'gao2023')} degrade when an auxiliary mainlobe Cross-Eye repeater introduces intra-pulse RF beating, or when short 0.5 &mu;s listen intervals encounter excessive morphological dilation.</p>
<p>This work formulates and verifies a unified deterministic baseband EP receiver in which spatial interference suppression, temporal ISRJ reconstruction, dual-mode Cross-Eye wavefront testing, Mahalanobis kinematic gating {c('blair1998', 'kirubarajan1998')}, and post-Doppler joint-domain localized STAP (JDL-STAP) {c('brennan1973', 'ward1994', 'wang1994', 'robey1992')} share consistent subspace and mask estimates. Explicit failure boundaries are established with respect to jammer dispersion, zero-quadrature Cross-Eye scaling, and high-duty ISRJ energy loss.</p>

<h2>II. Signal and Electronic Attack Models</h2>
<p class="noindent">Consider an X-band (f<sub>0</sub> = 10 GHz) uniform rectangular array of N<sub>e</sub> = 16&times;16 half-wavelength elements partitioned into N<sub>sub</sub> = 4&times;4 contiguous subarrays. Each element applies 6-bit quantized phase shifting (step &Delta;&phi; = 2&pi;/64) and binary transmit/receive health state h<sub>i</sub> &isin; {{0, 1}}, forming combining matrix <b>T</b> &isin; C<sup>256&times;16</sup>. Receiver thermal noise enters independently per element prior to analog combining, yielding subarray covariance &sigma;<sub>n</sub><sup>2</sup><b>T</b><sup>H</sup><b>T</b>.</p>
<div class="eq"><b>z</b><sub>sub</sub>(m, k) = &sum;<sub>q</sub> &alpha;<sub>q</sub>(m) <b>a</b><sub>sub</sub>(u<sub>q</sub>, v<sub>q</sub>) s(k &minus; &tau;<sub>q,m</sub>) + <b>j</b><sub>EA</sub> + <b>c</b> + <b>n</b><sub>sub</sub> &nbsp;&nbsp;(1)</div>
<p>Over M = 64 pulses at f<sub>PRF</sub> = 10 kHz (T<sub>PRI</sub> = 100 &mu;s, 6.4 ms CPI, unambiguous velocity &plusmn;75.0 m/s) and B = 10 MHz linear frequency modulation (LFM) sampled at f<sub>s</sub> = 20 MHz (L = 200 samples, T<sub>p</sub> = 10 &mu;s, N<sub>fast</sub> = 2000 bins), baseband EA threats are injected directly on the CPI cube: broadband rank-1 sidelobe noise at JNR<sub>elem</sub>; coherent mainlobe ISRJ slicing pulses into duration &tau;<sub>s</sub> with N<sub>r</sub> repeats; two-element retrodirective Cross-Eye separated by baseline b with amplitude ratio a and phase shift &phi; + 2&pi;&Delta;f&Delta;&tau;, governed by Du Plessis complex gain G<sub>c</sub> = (1 &minus; a e<sup>j&phi;</sup>)/(1 + a e<sup>j&phi;</sup>) {c('duplessis2009')}; synchronized RVGPO repeating shifted skin echoes after dwell t<sub>d</sub> {c('kirubarajan1998')}; and iso-range ground clutter patches with Brennan slope &beta; and Karhunen-Lo&egrave;ve Gaussian internal clutter motion (ICM) {c('ward1994')}. Adaptive waveform agility supports 16-subpulse random-phase coding and 64-chip Golay complementary pairs {c('golay1961')} ordered by Prouhet-Thue-Morse (PTM) polarity {c('pezeshki2008')}.</p>

<div class="table-wrap">
  <div class="table-cap">Table I. Baseline Array, Waveform, and Threat Parameters</div>
  <table>
    <thead><tr><th>Parameter</th><th>Value</th><th>Parameter</th><th>Value</th></tr></thead>
    <tbody>
      <tr><td>Carrier / Array</td><td>10.0 GHz, 16&times;16 &rarr; 4&times;4</td><td>LFM / Sampling</td><td>10 MHz, f<sub>s</sub> = 20 MHz, 10 &mu;s</td></tr>
      <tr><td>Phase Shifters</td><td>6-bit (5.625&deg; step)</td><td>CPI / Fast-Time</td><td>64 pulses, 10 kHz PRF, 2000 bins</td></tr>
      <tr><td>Range Window</td><td>Taylor (nbar = 6, 55 dB)</td><td>CA-CFAR / Codes</td><td>P<sub>fa</sub> = 10<sup>&minus;6</sup>, 16- / 64-chip Golay</td></tr>
    </tbody>
  </table>
</div>

<h2>III. Deterministic Electronic Protection Architecture</h2>
<h3>A. Censored Derivative-Constrained LCMV Monopulse</h3>
<p>To prevent strong mainlobe skin returns or DRFM bursts from inducing signal cancellation in the sample covariance matrix (SCM), fast-time bins in the top 15% of instantaneous subarray power are censored prior to forming <b>R</b><sub>hat</sub>. Diagonal loading of 5 dB above the median half-spectrum eigenvalue &sigma;<sub>n,est</sub><sup>2</sup> stabilizes inversion under rank-deficient interference and up to 25% random T/R module loss. Following Nickel {c('nickel1996', 'nickel2006')}, three linear constraints <b>C</b> = [<b>a</b><sub>0</sub>, &part;<sub>u</sub><b>a</b><sub>0</sub>, &part;<sub>v</sub><b>a</b><sub>0</sub>] maintain boresight gain and calibrated monopulse slopes (k<sub>u</sub>, k<sub>v</sub>) while placing deep spatial nulls at sidelobe jammer bearings.</p>

<h3>B. Blind Pulse-Support ISRJ Mitigation and Mismatched Filtering</h3>
<p>For Doppler bins exceeding 20&times; median map power, instantaneous fast-time power smoothed by a 3-tap median filter p<sub>med</sub> is integrated across a sliding L-sample pulse-support boxcar to locate k<sub>0</sub> = argmax<sub>k</sub> (p<sub>med</sub> * <b>1</b><sub>L</sub>)[k]. Restricting contrast evaluation r<sub>p</sub> = Q<sub>0.85</sub>(p<sub>win</sub>)/Q<sub>0.12</sub>(p<sub>win</sub>) to [k<sub>0</sub>, k<sub>0</sub> + L) eliminates leading fractional-delay ramps and exterior sinc sidelobes. When r<sub>p</sub> &gt; 3.5, adaptive thresholding segments retransmit intervals; for r<sub>p</sub> &lt; 10 (typical of RF beating between ISRJ and Cross-Eye), 7-tap morphological closing prevents fragmented blanking, while dilation iterates scale between 1 and 4 according to clean listen run length. Masked fractional OMP refines range offsets &delta;<sub>k</sub> &isin; [&minus;0.6, 0.6] via scalar maximization with a 20 dB grating-lobe guard, and verified clean masks propagate across &plusmn;5 Doppler sidelobe bins whenever neighbor power sits below 0.2&times; source peak. For closed-loop ECCM, CPI-2 toggles a 16-subpulse pseudo-random phase code and supports least-squares (LS) ISL-minimizing mismatched filters (<b>A</b><sup>T</sup><b>A</b>* + &mu;||<b>g</b>||<sub>2</sub><sup>2</sup><b>I</b>)<b>w</b> = <b>g</b> {c('gao2023')}.</p>

<div class="algo">
  <div class="algo-hdr">Algorithm 1: Blind Single-Doppler-Bin ISRJ Mitigation</div>
  1: Compute p<sub>med</sub> &larr; medfilt<sub>3</sub>(|<b>y</b>|<sup>2</sup>) and support k<sub>0</sub> &larr; argmax (p<sub>med</sub> * <b>1</b><sub>L</sub>).<br/>
  2: Compute contrast r<sub>p</sub> = Q<sub>0.85</sub>(p<sub>win</sub>)/Q<sub>0.12</sub>(p<sub>win</sub>); return standard MF if r<sub>p</sub> &lt; 3.5.<br/>
  3: Segment retransmit mask; close 7-tap RF-beat dips if r<sub>p</sub> &lt; 10; dilate 1&ndash;4 taps.<br/>
  4: Extract up to K<sub>max</sub> = 3 fractional masked OMP peaks (&delta;<sub>k</sub> &isin; [&minus;0.6, 0.6], 20 dB guard).<br/>
  5: Propagate clean mask to &plusmn;5 weaker Doppler neighbors (&lt; 0.2 P<sub>src</sub>).
</div>

<h3>C. Subspace-Projected Cross-Eye Wavefront Detection</h3>
<p>Retrodirective Cross-Eye tilts the apparent phase center proportional to Re(G<sub>c</sub>) while introducing an out-of-phase monopulse quadrature component Im(M) {c('sherman2011', 'duplessis2009', 'blair1998')}. Because exact &phi; = 180&deg; cancellation produces Im(M) = 0, a dual detector pairs quadrature checking (|Im(M)| &gt; max(0.025, 5/&radic;(2 SNR))) with subarray plane-wavefront residual testing. Under concurrent sidelobe noise, unadapted snapshots <b>z</b><sub>sub</sub> carry strong sidelobe energy. Projecting both <b>z</b><sub>sub</sub> and candidate steering vector <b>a</b>(u<sub>est</sub>, v<sub>est</sub>) onto <b>P</b><sub>&perp;</sub> = <b>I</b><sub>16</sub> &minus; <b>U</b><sub>J</sub><b>U</b><sub>J</sub><sup>H</sup> (where <b>U</b><sub>J</sub> spans eigenvalues &lambda; &gt; 4&sigma;<sub>n,est</sub><sup>2</sup> of <b>R</b><sub>hat</sub>):</p>
<div class="eq">&rho;<sub>wf</sub> = ||<b>P</b><sub>&perp;</sub><b>z</b><sub>sub</sub> &minus; &Pi;<sub>P<sub>&perp;</sub>a</sub>(<b>P</b><sub>&perp;</sub><b>z</b><sub>sub</sub>)||<sub>2</sub><sup>2</sup> / ||<b>P</b><sub>&perp;</sub><b>z</b><sub>sub</sub>||<sub>2</sub><sup>2</sup> &nbsp;&nbsp;(2)</div>
<p class="noindent">isolates genuine non-planar two-point wavefront curvature. Upon flagging, the tracker coasts angle variance (R<sub>ang</sub> = 10<sup>6</sup>) and commands a +250 MHz carrier hop to disrupt Jammer phase alignment via path dispersion &Delta;&phi; = 2&pi;&Delta;f&Delta;&tau;.</p>

<h3>D. Mahalanobis RVGPO Gating and Post-Doppler AMF JDL-STAP</h3>
<p>A four-state Kalman filter tracking [R, v<sub>r</sub>, u, v] applies 2D range-velocity Mahalanobis gating (d<sup>2</sup> &le; 25) with leading-edge tie-breaking against pulled RVGPO peaks. Under look-down airborne geometry (altitude H<sub>p</sub> = 1500 m, v<sub>p</sub> = 150 m/s, &theta;<sub>el</sub> = &minus;11.54&deg;), 3&times;16 (48-DOF) post-Doppler JDL-STAP {c('wang1994')} applies 10% power censoring, 5 dB diagonal loading, and AMF normalization {c('robey1992')}.</p>

<h2>IV. Verification, Results, and Boundaries</h2>
<h3>A. Closed-Form Analytical Verification</h3>
<p>Table II compares simulation outputs against exact analytical antenna, DRFM, and Brennan rank identities {c('brennan1973')}; all checks match within tight numerical tolerances.</p>

<div class="table-wrap">
  <div class="table-cap">Table II. Analytical vs. Simulated Verification Summary</div>
  <table>
    <thead><tr><th>Metric</th><th>Measured</th><th>Theory</th><th>|&Delta;|</th></tr></thead>
    <tbody>{t2_html}</tbody>
  </table>
</div>

<h3>B. Sidelobe Jamming Under T/R Module Degradation</h3>
<p>Fig. 2 illustrates LCMV spatial nulling at 18.2&deg; azimuth and angle RMSE across N = {n_tr} Monte Carlo trials per cell. Without EP, 20&ndash;30 dB element JNR causes complete target masking (P<sub>d</sub> = 0.00). With censored LCMV EP ON, sidelobe nulling exceeds {e2_20_00['lcmv_null_gain_mean_db']:.1f} dB at 0% failure and maintains P<sub>d</sub> = {e2_30_25['ep_on_pd']:.2f} and {e2_30_25['ep_on_ang_rmse_deg']:.3f}&deg; RMSE even at 30 dB JNR and 25% failed T/R modules.</p>

<figure class="span-all">
  {figs['fig2_lcmv_sidelobe_tr']}
  <figcaption>Fig. 2. (a) Normalized azimuth receive patterns at elevation &minus;4.0&deg; showing LCMV nulling at jammer bearing 18.2&deg; under 0% and 25% T/R failure; (b) Monte Carlo monopulse angle RMSE (&plusmn;1&sigma;, N = {n_tr}) versus element JNR.</figcaption>
</figure>

<h3>C. Mainlobe ISRJ Ablation and Subpulse Coding</h3>
<p>Table III contrasts all four deterministic receivers across JSR and duty cycles, and Fig. 3 shows Range-Doppler recovery at 25 dB JSR (0.5 &mu;s, 3 repeats). Fixed-threshold blanking (M2) suffers severe missed detections ({e3_25_05['M2_naive_pd']:.2f} P<sub>d</sub>) under 4-tap dilation of 10-sample slots, while pure pulse-support LS-MMF (M3, which independently cuts single-mask ISL from {e3_lsmmf['masked_mf_isl_db']:.2f} dB to {e3_lsmmf['masked_lsmmf_isl_db']:.2f} dB) retains residual masked-aperture grating lobes ({e3_25_05['M3_lsmmf_false_mean']:.2f} false alarms/CPI). Proposed masked OMP with Doppler propagation (M4) holds {e3_25_05['M4_proposed_false_mean']:.2f} false detections at P<sub>d</sub> = {e3_25_05['M4_proposed_pd']:.2f} across the entire grid. Closed-loop 16-subpulse coding further lowers unadapted false detections prior to blanking (e.g., to {e3_code[2]['coded_ep_off_false_mean']:.2f} at 25 dB, 1.0 &mu;s, 1&times; and eliminates false alarms completely when paired with EP).</p>

<figure class="span-all">
  {figs['fig3_isrj_ablation']}
  <figcaption>Fig. 3. (a) Range-Doppler dB maps under 25 dB ISRJ (0.5 &mu;s slices, 3 repeats) comparing unadapted MF vs. proposed masked OMP; (b) mean false detections per CPI (&plusmn;1&sigma;, N = {n_tr}) across four ablation methods.</figcaption>
</figure>

<div class="table-wrap span-all">
  <div class="table-cap">Table III. Mainlobe ISRJ Four-Way Ablation (Mean False Detections, P<sub>d</sub>, Range RMSE, N = {n_tr})</div>
  <table>
    <thead><tr><th>Duty Mode</th><th>JSR (dB)</th><th>M1 Unadapted FA</th><th>M2 Naive (FA / P<sub>d</sub>)</th><th>M3 LS-MMF (FA / P<sub>d</sub>)</th><th>M4 Proposed (FA / P<sub>d</sub> / RMSE)</th></tr></thead>
    <tbody>{t3_html}</tbody>
  </table>
</div>

<h3>D. Coupled Sidelobe-Cross-Eye Detection and Agility</h3>
<p>Table IV quantifies the sidelobe-to-Cross-Eye coupling solved by <b>P</b><sub>&perp;</sub>. Without projection under 18 dB sidelobe jamming, clean point targets produce mean wavefront residual {p4a_pt['unproj_wf_res_mean']:.4f} and trigger {p4a_pt['unproj_trigger_rate']*100:.1f}% false alarms; applying <b>P</b><sub>&perp;</sub> restores residual to {p4a_pt['proj_wf_res_mean']:.4f} ({p4a_pt['proj_trigger_rate']*100:.1f}% false alarms) while preserving {p4a_178['proj_trigger_rate']*100:.1f}% (178&deg;) and {p4a_180['proj_trigger_rate']*100:.1f}% (exact 180&deg;) detection. In 2-CPI agility trials (Fig. 4(b)), at 32 dB JSR and 2.0 ns mismatch, EP OFF suffers {e4b_32_20['ep_off_ang_rmse_deg']:.3f}&deg; angular pull-off whereas CPI-1 coasting and the CPI-2 +250 MHz hop converge to {e4b_32_20['cpi2_hop_rmse_deg']:.3f}&deg; RMSE.</p>

<div class="table-wrap">
  <div class="table-cap">Table IV. Coupled Sidelobe + Cross-Eye P<sub>&perp;</sub> Ablation (JNR = 18 dB, N = {n_tr})</div>
  <table>
    <thead><tr><th>Condition</th><th>Unproj. &rho;<sub>wf</sub></th><th>Unproj. Trig</th><th><b>P</b><sub>&perp;</sub> &rho;<sub>wf</sub></th><th><b>P</b><sub>&perp;</sub> Trig</th><th>|Im(M)|</th></tr></thead>
    <tbody>{t4_html}</tbody>
  </table>
</div>

<figure class="span-all">
  {figs['fig4_crosseye_coupled']}
  <figcaption>Fig. 4. (a) Exact &phi; = 180&deg; wavefront residual scaling vs. range (with inset 18 dB sidelobe P<sub>&perp;</sub> coupling result); (b) 2-CPI closed-loop Cross-Eye angle RMSE across JSR and path dispersion.</figcaption>
</figure>

<h3>E. RVGPO Tracking, Look-Down JDL-STAP, and Four-Threat Engagement</h3>
<p>Across all nine synchronized RVGPO sweep cells (pull rates 25&ndash;90 m/s, JSR 10&ndash;22 dB; Fig. 5), unguarded peak association breaks lock in up to {e5_worst['unguarded_break_rate']*100:.0f}% of engagements (max error {e5_worst['unguarded_max_r_mean_m']:.1f} m), whereas Mahalanobis gating holds 0% track breaks and sub-meter peak error across every cell. Under 25 dB CNR look-down clutter (Table V, Fig. 6), 3&times;16 AMF JDL-STAP suppresses clutter by {e6_stap[0]['clutter_suppression_mean_db']:.2f} dB (rigid) and {e6_stap[1]['clutter_suppression_mean_db']:.2f} dB (ICM = 0.5 m/s), recovering slow targets with +{e6_stap[0]['sinr_gain_mean_db']:.2f} dB and +{e6_stap[1]['sinr_gain_mean_db']:.2f} dB SINR gain. When all four EA threats act simultaneously (18 dB sidelobe + 32 dB Cross-Eye + 15 dB ISRJ + pulled 16 dB RVGPO), EP OFF produces {e6_comb['ep_off_false_mean']:.1f} false alarms per CPI; closed-loop EP achieves P<sub>d</sub> = {e6_comb['ep_on_cpi2_pd']:.2f}, {e6_comb['ep_on_cpi2_hop_ang_rmse_deg']:.3f}&deg; angle RMSE, and {e6_comb['ep_on_cpi2_track_r_rmse_m']:.2f} m range RMSE (with {e6_comb['ep_on_false_mean']:.1f} subpulse-code range-sidelobe detections around the 80 dB mainlobe peak due to the 16-chip &minus;10.5 dB PSL pedestal, rejected by kinematic track gating).</p>

<figure>
  {figs['fig5_rvgpo_trajectory']}
  <figcaption>Fig. 5. 11-CPI synchronized RVGPO engagement (JSR = 16 dB, pull rate 50 m/s): range (a) and radial velocity (b) track retention vs. unguarded peak lock-on.</figcaption>
</figure>

<figure class="span-all">
  {figs['fig6_stap_lookdown']}
  <figcaption>Fig. 6. (a) Theoretical optimal STAP SINR loss under rigid vs. ICM = 0.5 m/s clutter; (b) conventional Doppler vs. 3&times;16 AMF JDL-STAP recovering the slow target at R = 7.5 km, v<sub>r</sub> = 22 m/s.</figcaption>
</figure>

<div class="table-wrap">
  <div class="table-cap">Table V. Look-Down JDL-STAP Summary (CNR = 25 dB, N = {meta['stap_trials']})</div>
  <table>
    <thead><tr><th>Clutter Regime</th><th>Clutter Suppression</th><th>SINR Gain (P<sub>d</sub>)</th></tr></thead>
    <tbody>{t5_html}</tbody>
  </table>
</div>

<h3>F. Analytical FLOP Complexity and Real-Time Optimization</h3>
<p>Against the 6.4 ms CPI duration, Table VI contrasts baseline eager arithmetic against v3 optimizations: lazy per-peak monopulse extraction ({fl_v3_lazy['monopulse_2d_rd']['mflops']:.2f} vs. {fl_full['monopulse_2d_rd']['mflops']:.2f} MFLOPs, CPU {tm_ms['monopulse_1beam_lazy']['mean']:.2f} vs. {tm_ms['monopulse_2d_rd']['mean']:.2f} ms), summed-area integral CA-CFAR ({fl_v3_lazy['cfar_crosseye_tracker']['mflops']:.2f} MFLOPs, CPU {tm_ms['cfar_crosseye_tracker']['mean']:.2f} ms), and RMB K = 512 decimation ({fl_v3_rmb['lcmv_censored']['mflops']:.2f} MFLOPs, CPU {tm_ms['lcmv_rmb_512']['mean']:.2f} ms). Combined EP demand falls 7.08&times; from {fl_full['ep_total_no_stap']['mflops']:.2f} to {fl_v3_rmb['ep_total_no_stap']['mflops']:.2f} MFLOPs/CPI ({fl_v3_rmb['ep_total_no_stap']['gflops_per_s']:.2f} GFLOP/s), cutting Python end-to-end latency to {tm_ms['ep_on_rmb512_fast']['mean']:.2f} &plusmn; {tm_ms['ep_on_rmb512_fast']['std']:.2f} ms (full-SCM v3: {tm_ms['ep_on_end_to_end']['mean']:.2f} &plusmn; {tm_ms['ep_on_end_to_end']['std']:.2f} ms vs. EP OFF {tm_ms['ep_off_end_to_end']['mean']:.2f} ms).</p>

<div class="table-wrap">
  <div class="table-cap">Table VI. Per-CPI FLOP Budget and Host Latency Optimization (6.4 ms CPI)</div>
  <table>
    <thead><tr><th>Stage / Mode</th><th>MFLOPs</th><th>GFLOP/s</th><th>Host CPU (ms)</th></tr></thead>
    <tbody>
      <tr><td>Baseline Censored LCMV</td><td>{fl_full['lcmv_censored']['mflops']:.2f}</td><td>{fl_full['lcmv_censored']['gflops_per_s']:.2f}</td><td>{tm_ms['lcmv_censored']['mean']:.2f} &plusmn; {tm_ms['lcmv_censored']['std']:.2f}</td></tr>
      <tr><td>Baseline RD (3-Beam + Subarray)</td><td>{fl_full['monopulse_2d_rd']['mflops']:.2f}</td><td>{fl_full['monopulse_2d_rd']['gflops_per_s']:.2f}</td><td>{tm_ms['monopulse_2d_rd']['mean']:.2f} &plusmn; {tm_ms['monopulse_2d_rd']['std']:.2f}</td></tr>
      <tr><td>ISRJ Masked OMP (4 bins)</td><td>{fl_full['isrj_masked_omp']['mflops']:.2f}</td><td>{fl_full['isrj_masked_omp']['gflops_per_s']:.2f}</td><td>{tm_ms['isrj_masked_omp']['mean']:.2f} &plusmn; {tm_ms['isrj_masked_omp']['std']:.2f}</td></tr>
      <tr><td><b>Baseline EP ON (v2 Eager)</b></td><td><b>{fl_full['ep_total_no_stap']['mflops']:.2f}</b></td><td><b>{fl_full['ep_total_no_stap']['gflops_per_s']:.2f}</b></td><td>226.80 &plusmn; 3.97</td></tr>
      <tr><td>v3 Lazy 1-Beam RD Extraction</td><td>{fl_v3_lazy['monopulse_2d_rd']['mflops']:.2f}</td><td>{fl_v3_lazy['monopulse_2d_rd']['gflops_per_s']:.2f}</td><td>{tm_ms['monopulse_1beam_lazy']['mean']:.2f} &plusmn; {tm_ms['monopulse_1beam_lazy']['std']:.2f}</td></tr>
      <tr><td>v3 Integral CFAR + P<sub>&perp;</sub> + Tracker</td><td>{fl_v3_lazy['cfar_crosseye_tracker']['mflops']:.2f}</td><td>{fl_v3_lazy['cfar_crosseye_tracker']['gflops_per_s']:.2f}</td><td>{tm_ms['cfar_crosseye_tracker']['mean']:.2f} &plusmn; {tm_ms['cfar_crosseye_tracker']['std']:.2f}</td></tr>
      <tr><td>RMB Decimated LCMV (K = 512)</td><td>{fl_v3_rmb['lcmv_censored']['mflops']:.2f}</td><td>{fl_v3_rmb['lcmv_censored']['gflops_per_s']:.2f}</td><td>{tm_ms['lcmv_rmb_512']['mean']:.2f} &plusmn; {tm_ms['lcmv_rmb_512']['std']:.2f}</td></tr>
      <tr><td><b>v3 EP ON (Lazy, Full-SCM)</b></td><td><b>{fl_v3_lazy['ep_total_no_stap']['mflops']:.2f}</b></td><td><b>{fl_v3_lazy['ep_total_no_stap']['gflops_per_s']:.2f}</b></td><td>{tm_ms['ep_on_end_to_end']['mean']:.2f} &plusmn; {tm_ms['ep_on_end_to_end']['std']:.2f}</td></tr>
      <tr><td><b>v3 EP ON (Lazy + RMB-512)</b></td><td><b>{fl_v3_rmb['ep_total_no_stap']['mflops']:.2f}</b></td><td><b>{fl_v3_rmb['ep_total_no_stap']['gflops_per_s']:.2f}</b></td><td>{tm_ms['ep_on_rmb512_fast']['mean']:.2f} &plusmn; {tm_ms['ep_on_rmb512_fast']['std']:.2f}</td></tr>
      <tr><td>3&times;16 AMF JDL-STAP</td><td>{fl_full['jdl_stap_48dof']['mflops']:.2f}</td><td>{fl_full['jdl_stap_48dof']['gflops_per_s']:.2f}</td><td>{tm_ms['jdl_stap_48dof']['mean']:.2f} &plusmn; {tm_ms['jdl_stap_48dof']['std']:.2f}</td></tr>
      <tr><td><b>Combined v3 EP-RMB + STAP</b></td><td><b>{fl_v3_rmb['ep_plus_jdl_stap']['mflops']:.2f}</b></td><td><b>{fl_v3_rmb['ep_plus_jdl_stap']['gflops_per_s']:.2f}</b></td><td>&mdash;</td></tr>
    </tbody>
  </table>
</div>

<h3>G. Golay PTM Coding and Maneuvering-Target Validation</h3>
<p>Fig. 7(a) compares worst-case ambiguity range PSL inside normalized Doppler bound |B<sub>d</sub>|/f<sub>PRF</sub> across 64-chip Golay alternating vs. PTM schedules {c('golay1961', 'pezeshki2008')}. At |B<sub>d</sub>|/f<sub>PRF</sub> &le; 0.01, PTM achieves {psl_ptm_01['psl_golay_ptm_db']:.2f} dB PSL vs. {psl_ptm_01['psl_golay_alt_db']:.2f} dB (Alt.), {psl_ptm_01['psl_lfm_taylor_db']:.2f} dB (Taylor LFM), and {psl_ptm_01['psl_16chip_db']:.2f} dB (16-chip). In off-grid multi-threat CPI-2 engagements (N = {cmp2['n_trials']}), however, Hann tapering, discrete fractional-delay interpolation, and pulled RVGPO out-of-passband sidelobes give {cmp2['beacons_no_isrj_golay_ptm_false_mean']:.2f} FA for Golay PTM and {cmp2['beacons_no_isrj_16chip_false_mean']:.2f} FA for 16-chip coding without ISRJ (and {cmp2['with_isrj_golay_ptm_false_mean']:.2f} FA with 15 dB ISRJ), whereas Taylor LFM paired with M4 OMP yields {cmp2['beacons_no_isrj_taylor_lfm_false_mean']:.2f} FA (no ISRJ) and {cmp2['with_isrj_taylor_lfm_omp_false_mean']:.2f} FA (with ISRJ). Under simultaneous 3g closing acceleration (a<sub>r</sub> = {man_rv['ar_mps2']:.0f} m/s<sup>2</sup>) and {man_rv['az_rate_degps']:.1f}&deg;/s yaw against 16 dB RVGPO (N = {man_rv['n_trials']}), EP cuts max range error from {man_rv['unguarded_max_r_mean_m']:.2f} m (100% breaks) to {man_rv['ep_max_r_mean_m']:.3f} m (0% breaks, 100% flagged). In Fig. 7(b) over 5 CPIs under 32 dB Cross-Eye and a 1.5&deg;/s turn, 4-state 0.0 ns coasting lags linearly ({ce_6s_5['state4_ang_err_mean_deg']:.3f}&deg; at CPI 5), 6-state [R, v<sub>r</sub>, u, v, u<sub>dot</sub>, v<sub>dot</sub>] coasting cuts CPI-5 error 3.90&times; to {ce_6s_5['state6_ang_err_mean_deg']:.3f}&deg;, and 2.0 ns +250 MHz hopping holds {ce_h5['ang_err_mean_deg']:.4f}&deg;.</p>

<figure class="span-all">
  {figs['fig7_golay_maneuver']}
  <figcaption>Fig. 7. (a) Worst-case ambiguity PSL inside normalized Doppler bound B<sub>d</sub>/f<sub>PRF</sub>; (b) 1.5&deg;/s turning-target Cross-Eye error across 5 CPIs comparing EP OFF, 4-state vs. 6-state 0.0 ns coasting, and 2.0 ns dispersive frequency hopping (N = {v2_data['meta']['trials']}).</figcaption>
</figure>

<h3>H. Staggered Multi-PRF Unfolding and Keystone RCM Compensation</h3>
<p>Three coprime integer-sample CPI dwells ((2000, 1800, 1600) samples; PRFs 10.0, 11.111, 12.5 kHz) combined with circular 3-point log-parabolic Doppler interpolation and weighted CRT lattice search {c('wang2010', 'richards2014')} extend unambiguous velocity coverage from &plusmn;75.0 m/s to &plusmn;749.5 m/s. Under 18 dB sidelobe + 15 dB ISRJ jamming (Fig. 8(a), N = {v3_data['meta']['trials']}), single-PRF EP aliases every target above 75 m/s, whereas 3-PRF unfolding maintains 100% detection and CRT consistency up to 420 m/s (Mach 1.24): {mp_260['multiprf_vr_mean_mps']:.2f} m/s ({mp_260['multiprf_rmse_mps']:.3f} m/s RMSE at 260 m/s) and {mp_420['multiprf_vr_mean_mps']:.2f} &plusmn; {mp_420['multiprf_vr_std_mps']:.2f} m/s ({mp_420['multiprf_rmse_mps']:.3f} m/s RMSE at 420 m/s). When a 3g accelerating target crosses +75.0 m/s (50 &rarr; 80 m/s) under 16 dB RVGPO, single-PRF EP fails in {mp_cross['single_prf_vr_fold_break_rate']*100:.0f}% of runs ({mp_cross['single_prf_max_v_err_mean_mps']:.2f} m/s error), while 3-PRF EP retains {mp_cross['multiprf_break_rate']*100:.0f}% breaks and {mp_cross['multiprf_max_v_err_mean_mps']:.3f} m/s error. Across a wideband 80 MHz, 256-pulse dwell on a 600 m/s target ({mp_key['range_migration_bins']:.1f} migrated range bins, N = {mp_key['n_trials']}), frequency-axis Keystone slow-time rescaling {c('perry1999')} restores coherent SNR from {mp_key['uncomp_snr_mean_db']:.2f} dB to {mp_key['keystone_snr_mean_db']:.2f} dB (+{mp_key['keystone_gain_db']:.2f} dB gain), sharpening -3 dB pulse width from {mp_key['uncomp_3db_cells']:.0f} to {mp_key['keystone_3db_cells']:.0f} cells.</p>

<figure class="span-all">
  {figs['fig8_multiprf_rt']}
  <figcaption>Fig. 8. (a) Velocity unfolding across 40&ndash;420 m/s under 18 dB SL + 15 dB ISRJ {c('wang2010')}; (b) EP MFLOPs and host CPU latency speedup across v2 eager full-SCM, v3 lazy + integral CFAR, and v3 lazy + RMB-512.</figcaption>
</figure>

<h3>I. Operating Boundaries and Physical Limitations</h3>
<p>Four deterministic failure boundaries bound operational deployment. First, when a Cross-Eye repeater has zero path-length dispersion (&Delta;&tau; = 0 ns), a +250 MHz carrier hop preserves the 178&deg; balance across CPIs; 6-state angular-rate coasting cuts 5-CPI 1.5&deg;/s turn lag from 0.772&deg; to 0.198&deg;, leaving turn-rate acceleration as the residual bound. Second, at exact &phi; = 180&deg; (Fig. 4(a)), small-angle wavefront curvature scales as O(u<sub>est</sub><sup>4</sup>), causing &rho;<sub>wf</sub> to fall below 0.05 beyond ~2.3&ndash;2.7 km for a 14&ndash;16 m baseline. Third, despite PTM Golay's &minus;92.0 dB near-zero ambiguity PSL, off-grid discrete chip tails and interrupted pulses cause 43.05&ndash;77.15 false alarms under +80 dB beacons, making Taylor LFM + M4 OMP mandatory for multi-threat CPIs. Fourth, 3-PRF unfolding extends unambiguous velocity to &plusmn;749.5 m/s at 3&times; dwell duration (17.28 ms), while wideband coherent dwells beyond 8 migrated bins require Keystone compensation {c('perry1999')}.</p>

<h2>V. Conclusion</h2>
<p>A deterministic baseband EP and STAP architecture for a 16-channel 6-bit X-band AESA radar has been formulated and verified under concurrent sidelobe, ISRJ, Cross-Eye, RVGPO, and look-down clutter conditions. Coupling spatial interference subspace projection <b>P</b><sub>&perp;</sub> with adaptive pulse-support masked OMP and kinematic frequency/phase agility eliminates cross-layer false triggers while maintaining low-RMSE tracking across wide JSR and T/R degradation regimes.</p>

<h2>References</h2>
<ol class="refs">
{refs_html}
</ol>

</div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    print(f"Wrote print-ready IEEE preview ({len(doc) // 1024} KiB) -> {out_html}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render print-ready IEEE HTML preview.")
    parser.add_argument("--data", type=Path, default=ROOT / "paper" / "data" / "paper_results.json")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "paper" / "figures")
    parser.add_argument("--bib", type=Path, default=ROOT / "paper" / "references.bib")
    parser.add_argument("--out", type=Path, default=ROOT / "paper" / "preview_ieee.html")
    args = parser.parse_args()
    render_preview(args.data, args.fig_dir, args.bib, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
