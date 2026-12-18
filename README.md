# What Trace and Retrace Agree On: Cross-Spectral Quality Grading and Evidence-Removal Auditing for Silicon WaveMode AFM

[![License: MIT](https://img.shields.io/badge/license-MIT-2da44e)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![Release v1.0.5](https://img.shields.io/badge/release-v1.0.5-0b2545)](pyproject.toml)
[![2-Minute Video: YouTube](https://img.shields.io/badge/YouTube-2--Minute%20Video-FF0000)](https://youtu.be/UAt5W1RM3Co)
[![SiQual-Jev Weights: Hugging Face](https://img.shields.io/badge/Hugging%20Face-SiQual--Jev%20LoRA%20Archive-FFD21E)](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights)

**Team Z² Probe** · **Kun Zhao** *(Team Leader)*, **Ziyi Wang**  
*Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan*  
**Event:** Machine Learning for Microscopy Hackathon 3 (MLM3), Challenge 1.12 (*Data quality*, Nanosurf Silicon WaveMode AFM)

- **Online dashboard:** [https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/](https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/)
- **2-page report (PDF):** [`submission/challenge_1_12/summary_2page_public.pdf`](submission/challenge_1_12/summary_2page_public.pdf)
- **2-minute video walkthrough:** [YouTube (`https://youtu.be/UAt5W1RM3Co`)](https://youtu.be/UAt5W1RM3Co) *(release assets archive: [GitHub Release `v1.0.5`](https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality/releases/tag/v1.0.5))*
- **Archived `SiQual-Jev` LoRA weights (optional):** [Hugging Face `W751747834/z2probe-mic3-afm-silicon-quality-weights`](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights) *(Apache-2.0; not required to run `SiQual-Phys`)*

---

## Two Complementary Solutions & End-to-End Workflow

> **Two operating rules govern automated silicon WaveMode AFM:** measure only what trace and retrace agree on after fast-axis lag removal (**Solution 1: `SiQual-Phys`**), and trust a learned multi-scan tip-wear verifier (**Solution 2: `SiQual-Jev`**) only after it proves it can abstain when measurement evidence is removed.

Within a single Challenge 1.12 submission, this repository delivers **two complementary open-source solutions**:
1. **Solution 1 — Primary Physics Core (`SiQual-Phys`):** A deployable, weight-free, 72.1 ms CPU WaveMode quality grader and tip-diagnostic engine validated on 16 held-out scans from two unseen probes (Clara and Diana) and 50 unseen simulated closed-loop tuning trials, with a drop-in `nanosurf==2.0.7` callback hook.
2. **Solution 2 — Exploratory Sequential LLM Verifier & Safety-Audit Benchmark (`SiQual-Jev`):** A fine-tuned `Qwen/Qwen3.5-0.8B` LoRA sequential wear verifier (10.8M parameters, openly archived on Hugging Face under Apache-2.0 with deterministic CPU logit replay) paired with a reusable **evidence-removal abstention audit** showing that an LLM achieving 1.000 validation AUROC and 50/50 pure-noise rejection can still exhibit persistent semantic affirmative-prior drift on unseen `"[missing]"` prompts (0/6 deployment abstention, 0.608–0.693), legitimately keeping it excluded from autonomous held-out deployment.

![Two Complementary Solutions End-to-End Workflow](submission/challenge_1_12/public_figures/fig0_workflow_two_solutions.png)

On smooth silicon wafers imaged in photothermal off-resonance atomic force microscopy (Nanosurf WaveMode), row-leveled roughness across the 24 calibration scans ($S_q$ = 170.5–181.0 pm) sits only ~2.3–3.3× above per-pass readout noise (54.7–73.9 pm across the 24 calibration scans; 66.0 and 54.7 pm on held-out Clara and Diana), with no tapping phase channel. Standard quality heuristics fail in opposite directions: raw roughness and Laplacian sharpness climb with broadband noise and drive closed-loop tuning into divergence, whereas unaligned trace–retrace RMS penalizes reversible +2 to +3 px (4–6 nm) fast-axis lag and actively rewards blunt tips. **`SiQual-Phys`** applies degree-1 QR row leveling, registers trace and retrace to sub-pixel accuracy, extracts radial cross-spectral coherence $C_{\text{FB}}(q)$ and the 1/7 Fourier ring cutoff $q_{\text{FRC}}$ (rad/nm), normalizes feedback telemetry by inverse photodetector sensitivity, and detects double-tip echoes via dual-pass 2D cepstrum peaks in 72.1 ms median (78.7 ms max) on a CPU.

![Real-time 10-channel WaveMode quality grading](docs/assets/hero_wavemode_siqual.gif)

---

## What Does the Quality Score Look Like? Concrete Scored Examples (`make replay`)

Running `make replay` (offline CPU, `< 15 s`) grades the same 256×256 silicon surface (2 nm/px) across four diagnostic conditions, producing a bounded **`[0, 1]`** quality score (`quality_score` = `opt_reward`) alongside actionable instrument diagnostics:

![Four Concrete WaveMode Silicon Scored Examples](submission/challenge_1_12/public_figures/fig_examples_replay.png)

| Replay silicon scan | SiQual-Phys `[0, 1]` | Coherent frac. | $q_{\text{FRC}}$ (rad/nm) | Echo z-score | Tip status | Action | Raw $S_q$ (pm) | Unaligned −RMS reward |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reference (10 nm tip)** | **0.769** *(baseline)* | 0.907 | 1.57 | 3.1 | `sharp` | `accept` | 198 | −0.201 |
| **Added broadband noise** | **0.497** *(−35.4%)* | 0.484 | 0.88 | 1.7 | `monitoring` | `retune_pid` | 281 *(+42% trap)* | −0.346 |
| **Blunt tip dilation** | **0.723** *(−6.0%)* | 0.886 | 1.06 | 1.8 | `degraded_blunt` | `replace_tip` | 180 | −0.170 *(+15% reward trap)* |
| **Double-tip echo** | **0.752** *(−2.2%)* | 0.868 | 1.57 | **32.2** | `degraded_double_tip` | `replace_tip` | 165 | −0.176 *(+12% reward trap)* |

*Note: `Unaligned −RMS reward` is the negated pass-to-pass RMS optimization objective (`−RMS`, higher is better); physical RMS decreases as a blunt or doubled tip smooths both passes, causing the negated RMS reward to rise (+15% / +12%).*

**Explicit operating scale & tip-degradation rules:**
- **Operational action thresholds (`src/mic_agent/siqual_1_12.py`):** Quality score (`quality_score` = `opt_reward`) lies in `[0, 1]` (higher is better). `replace_tip` fires when dual-pass cepstral `echo_z >= 6.0` (`degraded_double_tip`) or non-noisy curvature proxy `radius_nm > 50 nm` (`degraded_blunt`); `recheck_drift` when slow-axis settling `drift_nm > 30 nm` (advisory only, 0 false quality flags on sharp silicon); `retune_pid` when per-pass `noise_nm > 0.11 nm` or coherent fraction `eta_coh < 0.35`; `slow_scan` when fast-axis lag `|lag_px| > 4 px`; otherwise `accept`. In `--mode sequence`, repeated-visit comparisons attach a separate advisory `repeat` object (relative coherent bandwidth $q_{\text{FRC}}$ and slow-axis gradient retention) without overriding the single-scan `recommended_action` or `tip_status`.
- **Benchmark evaluation bands (evaluation protocol, separate from `siqual_1_12.py`):** Pure-noise null images must score `< 0.15` (observed max `0.000755` across 50 unseen nulls); multi-scan histories with quality in `(0.25, 0.80)` define the ambiguity routing band for `SiQual-Jev`.

Running `--mode replay` (or `--mode real` / `--mode sequence`) prints the aggregate JSON to stdout and writes three output files under `--out`: `results.json` (`siqual_scans/1`, per-scan scores, diagnostics, and actions), `summary.json` (`siqual_summary/1`, aggregate report), and `afm_quality_overview.png` (up to 8 scan bars and 4 FRC curves).

Representative per-scan entry from `runs/replay/results.json` (excerpt):

```json
{
  "case_id": "Double tip",
  "quality_score": 0.752082,
  "opt_reward": 0.752082,
  "tip_status": "degraded_double_tip",
  "recommended_action": "replace_tip",
  "noisy": false,
  "echo_z": 32.199844
}
```

Key fields from `runs/replay/summary.json` (excerpt; full JSON also records `synthetic`, `repeat_matches`, `filename_mismatches`, and `units`):

```json
{
  "schema": "siqual_summary/1",
  "mode": "replay",
  "method": "SiQual-Phys",
  "n_scans": 4,
  "mean_quality": 0.6853,
  "median_noise_nm": 0.0605,
  "median_lag_nm": 5.1866,
  "noisy_flags": 1,
  "tip_flags": 2,
  "advisory": "Check diagnostics before acting. Native quality and wear have no reference labels."
}
```

---

## 1. Solution 1 (`SiQual-Phys`): Held-Out Cross-Probe Transfer & Closed-Loop Control (Table 1)

Six single-scan image scores ran once without retuning on 16 held-out scans from two unseen probes (Clara and Diana; spanning a twofold detector-gain shift relative to calibration probes from 7.4 to 18.2 V Sum and 373 to 178 nm/V sensitivity) and 50 unseen simulated fixed-tip closed-loop trials (8–45 nm, 12/50 double). Only `SiQual-Phys` cleared all three image perturbations (16/16 noise, 16/16 tip blunting, and 1.000 double-tip echo AUROC via its dedicated dual-pass cepstral `echo_z` diagnostic) alongside 50/50 pure-noise rejections (max 0.000755 < 0.15) and 16/16 scan-order and past-only history invariance.

![Trace-Retrace Coherence and Held-Out Probe Transfer](submission/challenge_1_12/public_figures/fig1_wavemode_coherence_and_attribution.png)

| Method | Noise (med. ρ) | Blunting (med. ρ) | Echo AUROC | Mean NRMSE ↓ | Paired Δ vs. RMS | Divergent |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SiQual-Phys** | **16/16 (-1.000)** | **16/16 (-1.000)** | **1.000** | **0.8036** | **+0.02%** | **0** |
| Unaligned trace–retrace RMS | 16/16 (-1.000) | 0/16 (+1.000) | 0.164 | 0.8033 | +0.00% | 0 |
| Haar wavelet correlation | 16/16 (-1.000) | 0/16 (+1.000) | 1.000 | 0.8261 | +3.02% | 0 |
| High-frequency PSD slope | 0/16 (+1.000) | 0/16 (+0.600) | 0.062 | 0.8718 | +9.00% | 0 |
| Laplacian sharpness | 0/16 (+1.000) | 16/16 (-1.000) | 0.301 | 2.0329 | +157.14% | 4 |
| Raw roughness (Sq) | 0/16 (+1.000) | 16/16 (-1.000) | 0.973 | 2.2027 | +176.91% | 4 |

*Noise and blunting columns report passes (Spearman ρ <= -0.90) on 16 held-out scans (8 Clara, 8 Diana) with median ρ; echo AUROC pools 256 pairs. Closed-loop mean NRMSE, mean within-trial paired Δ vs. unaligned trace–retrace RMS (+0.03% group ratio for SiQual-Phys), and divergent runs summarize 50 unseen simulated fixed-tip loops (8–45 nm, 12/50 double).*

*Echo AUROC comparator note: `SiQual-Phys` scores double-tip separation using its dedicated dual-pass cepstral `echo_z` diagnostic (the bounded `[0, 1]` quality score itself omits cepstrum, which is why the double-tip replay score shifts only −2.2%), whereas the five baseline methods are evaluated directly via their scalar image scores.*

**Mixed-outcome decision (11 of 12 pre-specified criteria passed; no single winner selected):** `SiQual-Phys` beat raw roughness (50/50; 2.2027, 4 divergent), Laplacian sharpness (50/50; 2.0329, 4 divergent), PSD slope (49/50), and Haar correlation (47/50). Because the 50 simulated closed-loop trials held tip radius fixed during each run, unaligned trace–retrace RMS's blunt-tip flaw could not manifest there, leaving `SiQual-Phys` with comparable mean error (0.8036 vs. 0.8033, +0.02% mean within-trial; 9 wins, 20 ties, 21 losses → 9/50 strict four-baseline joint wins vs. 40/50 target), whereas unaligned RMS fails the held-out tip-perturbation checks (0/16 blunting, 0.164 echo AUROC).

![Closed-Loop Tuning Stability and SiQual-Jev Audit](submission/challenge_1_12/public_figures/fig2_tip_degradation_closed_loop_and_jev.png)

---

## 2. Solution 2 (`SiQual-Jev`): Exploratory Multi-Scan Verifier & Mechanistic Safety Audit (Tables 2A–2D)

As our complementary exploratory AI solution (**`SiQual-Jev`**, Judge-and-Evidence-Verifier), we fine-tuned `Qwen/Qwen3.5-0.8B` (10.8M LoRA parameters, cross-entropy + Brier + option-exchange-invariant vocabulary/context KL objective, option-order swapped, out-of-fold Platt calibrated) on disjoint 1,000-example training paths (900 common synthetic + 100 fold-specific trajectories; 50 `"unavailable"` blank examples overall, including 5 in the final 100) and evaluated paired progressive-wear (10→40 nm) vs. stable (10 nm) validation histories ($k$ = 2–4 visits, 30 pm independent jitter; 144 leave-one-probe-out validation real prefixes and 300 simulated prefixes) routed via a physics ambiguity gate (quality in (0.25, 0.80)). Every number below is independently recomputed from `results/per_case_metrics.json` and `results/development_metrics.json` by `make verify-stats`.

![SiQual-Jev Sequential Tip-Wear Verification and Evidence-Removal Audit](submission/challenge_1_12/public_figures/fig3_siqual_jev_evidence_audit.png)

### Table 2A. Validation Wear Histories (144 Real LOPO / 300 Simulated Prefixes)

| Wear verifier | Real LOPO Brier ↓ | Sim. Brier ↓ | AUROC (real / sim.) |
| --- | :---: | :---: | :---: |
| SiQual-Phys | 2.06e-17 | 1.96e-17 | 1.000 / 1.000 |
| Gradient-boosted trees | 0.0139 | 2.97e-18 | 1.000 / 1.000 |
| Logistic companion | 5.02e-19 | 7.25e-18 | 1.000 / 1.000 |
| SiQual-Jev (zero-shot cascade) | 0.240 | 0.250 | 0.426 / 0.303 |
| SiQual-Jev (LoRA cascade) | 2.99e-18 | 2.33e-18 | 1.000 / 1.000 |

### Table 2B. `SiQual-Jev` Evidence-Removal Audit (Validation Controls, Folds Unpooled)

| Verifier / fold | Pure noise < 0.25 (max P) | Empty in [0.45, 0.55] (range) |
| --- | :---: | :---: |
| Zero-shot | 0/50 (0.706) | 0/6 (0.608–0.622) |
| LoRA, Albert held out | 50/50 (0.080) | 0/6 (0.593–0.679) |
| LoRA, Bob held out | 50/50 (0.095) | 3/6 (0.500–0.693) |
| **LoRA, deployment** | **50/50 (0.133)** | **0/6 (0.608–0.693)** |

*Paired 10→40 nm vs. 10 nm histories (k = 2–4, 30 pm jitter) are strongly separable, so ~10⁻¹⁷–10⁻¹⁹ Brier sits at the numerical floor (not a practical ranking); boosted trees missed 2/24 Albert positives (48 prefixes, k = 2; 0.0139 pooled validation real Brier). SiQual-Jev LoRA hit ECE 5.75×10⁻¹⁰ (real) / 7.46×10⁻¹⁰ (sim.) and 0/144 real / 1/300 simulated order flips. Controls use raw order-averaged probabilities with unseen `[missing]` markers; folds share controls and are not pooled. Deployment failure (0/6) excluded both language verifiers from held-out probes and skipped the multimodal variant. Held-out wear (96 real / 300 sim., non-language models): SiQual-Phys 1.86×10⁻¹⁴ / 3.09×10⁻¹⁷, boosted trees 2.47×10⁻⁹ / 2.97×10⁻¹⁸, logistic 1.71×10⁻¹⁷ / 1.12×10⁻¹⁶ (all 1.000 AUROC).*

*Boosted-tree note: on real validation wear histories, gradient-boosted trees preserved 1.000 AUROC ranking; the 2/24 missed Albert positives at k = 2 reflect probability-threshold calibration error rather than ranking inversion.*

### Empty-Prompt Failure Diagnosis: Three Candidate Contributing Factors (Not Ablated)

Splitting the six stripped controls into the three **wear** prompts ($k$ = 2, 3, 4) and three **detail** prompts ($k$ = 2, 3, 4) identifies three candidate contributing factors behind the overconfident empty-prompt scores (no post-hoc counterfactual ablation was run; visualized in Figure 2D and Figure 3D):

1. **Base semantic affirmative prior survives option-order averaging:** Symmetric option averaging removes positional asymmetry by construction (max symmetry error `1.38e-16`), yet zero-shot `Qwen3.5-0.8B` still assigns `0.608–0.622` to the affirmative option on both stripped tasks (`wear`: `[0.608, 0.622, 0.608]`; `detail`: `[0.608, 0.608, 0.622]`) and had `0/144` raw flips simply by choosing progressive wear in both orders.
2. **Training-vs.-test placeholder encoding shift (`"unavailable"` vs. `"[missing]"`):** Training included 50 blank abstention rows (`5%` of 1,000) marked `"unavailable"`, whereas evaluation placed unseen `"[missing]"` markers across each visit. Because no matched `"unavailable"` test counterfactual was evaluated, encoding sensitivity is an observed candidate factor alongside the base affirmative prior.
3. **Final-stage training composition and fold probe split (`wear` vs. `detail`):** Each fold's final 100-row continuation contains 17 real positive `detail` rows vs. 10 noise rows and 5 blanks—and trains on fold-specific real probes (Albert-only for Bob, Bob-only for Albert, both probes for deployment; note the `0.55×` vocabulary/context KL penalty in training is invariant to exchanging the two option logits and does not directly anchor the affirmative probability). This composition aligns with stronger positive drift on `detail` (`0.651–0.693`) than `wear`: the **Bob fold** abstained on **3/3 `wear` prompts (`0.500–0.516`)** yet drifted to **`0.665–0.693` on 3/3 `detail` prompts**, whereas **Albert** (`0.593–0.637` wear, `0.651–0.679` detail) and **Deployment** (`0.608–0.637` wear, `0.665–0.693` detail) missed all six prompts—justifying exclusion from held-out probes and establishing a reusable safety audit for microscope LLM verifiers.

### Table 2C. Held-Out Cross-Probe & Simulated Wear Verification (Non-Language Models Only)

| Held-out wear verifier | Clara+Diana Brier ↓ (n = 96) | Sim. Brier ↓ (n = 300) | AUROC (real / sim.) |
| --- | :---: | :---: | :---: |
| SiQual-Phys | 1.86e-14 | 3.09e-17 | 1.000 / 1.000 |
| Gradient-boosted trees | 2.47e-09 | 2.97e-18 | 1.000 / 1.000 |
| Logistic companion | 1.71e-17 | 1.12e-16 | 1.000 / 1.000 |

### Table 2D. Full `SiQual-Jev` Cascade & Calibration Diagnostic Breakdown (Validation)

| Diagnostic metric | Real validation (n = 144) | Simulated validation (n = 300) |
| --- | :---: | :---: |
| Clear physics-gated prefixes (SiQual-Phys) | 6/144 (Brier 3.14e-17) | 0/300 (none gated) |
| Ambiguous prefixes routed to SiQual-Jev | 138/144 (Brier 1.75e-18) | 300/300 (Brier 2.33e-18) |
| Pooled calibrated cascade Brier | 2.99e-18 | 2.33e-18 |
| Standalone uncalibrated SiQual-Jev Brier | 3.69e-06 | 6.03e-04 |
| Albert LOPO fold Brier (n = 48) | 5.03e-18 | – |
| Bob LOPO fold Brier (n = 96) | 1.97e-18 | – |
| Equal-probe average Brier | 3.50e-18 | – (single cohort) |
| Expected calibration error (ECE) | 5.75e-10 | 7.46e-10 |
| Option-order prediction flips | 0/144 | 1/300 |
| Max option-swap symmetry error | 1.38e-16 | 1.38e-16 |
| Pure-noise control < 0.25 (shared deployment) | 50/50 (max 0.133) | Shared control |
| Empty-prompt control [0.45, 0.55] (shared deployment) | 0/6 (0.608–0.693; excluded) | Shared control |

---

## Visual Walkthrough of Core Mechanisms

| Cross-Spectral Coherence vs. Noise | Tip Blunting, Double-Tips & Closed-Loop Tuning | `SiQual-Jev` Audit & CPU Replay |
| :---: | :---: | :---: |
| ![Noise vs Detail Coherence](docs/assets/noise_vs_detail_coherence.gif) | ![Tip Degradation and Closed Loop](docs/assets/tip_degradation_and_closed_loop.gif) | ![SiQual-Jev Audit and Replay](docs/assets/phys_gbdt_jev_and_replay.gif) |

---

## Quick Start: Installation, Offline CPU Replay, Local `.nhf`/`.npz` Scans & Nanosurf Hook

**Supported environment:** Linux or macOS, **Python 3.10–3.13** (CI reference environment: Ubuntu, Python 3.12; Windows users should run inside **WSL2** because the isolated POSIX scorer subprocess and `scripts/fetch_artifacts.py` require POSIX primitives). Install inside a virtual environment (not `pip install --user`, which is hidden from isolated `python -I` worker processes), and pass plain non-symlinked paths to `--input` and `--out`.

```bash
git clone --branch v1.0.5 --depth 1 https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality.git
cd z2probe-mic3-afm-silicon-quality
python3.12 -m venv .venv && source .venv/bin/activate

# Install core package + pytest (choose any equivalent command; tested versions in constraints-py312.txt)
python -m pip install -e ".[test]"
# Equivalent convenience commands:
#   python -m pip install -r requirements.txt
#   python -m pip install -c constraints-py312.txt -e ".[test]"
#   make install

# 1. Offline synthetic WaveMode replay (< 15 s on CPU; no GPU or .nhf download needed)
#    Writes runs/replay/{results.json, summary.json, afm_quality_overview.png}
python scripts/evaluate_afm_quality.py --mode replay --out runs/replay   # or: make replay

# 2. Score local Nanosurf Studio .nhf (v2, square pixels) or .npz files
#    Pass --overwrite when re-running into an existing complete output directory
python scripts/evaluate_afm_quality.py --mode real --input path/to/scans/ --out runs/real_qc

# 3. Evaluate causal multi-scan sequences (pass explicit ordered files or one flat directory;
#    use --prefix K to inspect only the first K visits without opening later files)
python scripts/evaluate_afm_quality.py --mode sequence \
  --input path/to/visit01.nhf path/to/visit02.nhf path/to/visit03.nhf \
  --prefix 2 --out runs/seq_qc

# 4. Recompute all five archived benchmark tables from scalar JSON (1e-6 tolerance)
python scripts/recompute_benchmark_stats_1_12.py   # or: make verify-stats

# 5. Stage the published static reviewer dashboard to runs/replay/dashboard.html
#    (copies docs/dashboard/index.html; does not regenerate plots from local --input scans)
make dashboard

# 6. Run full unit, isolation, CLI, and cross-surface table-pinning test suite
python -m pytest -q   # or: make test

# 7. Optional: download & SHA-256 verify the 3 archived SiQual-Jev LoRA checkpoints (stdlib only;
#    not needed for SiQual-Phys; loading weights requires HF load_adapter.py + separate PyTorch env)
python scripts/fetch_artifacts.py --tier train --dry-run
```

### Local Input Formats (`.nhf` and `.npz`)

- **Nanosurf `.nhf` (v2):** Flat directory (non-recursive, no mixed `.nhf`/`.npz` files) or explicit ordered file list; square pixels, metre topography (`Topography`), volt telemetry scaled by `deflection_sensitivity_m_per_v`; hard links, symlinks, external/virtual HDF5 links, and files `> 256 MB` are rejected fail-closed.
- **NumPy `.npz` (`allow_pickle=False`):** Required keys `f` and `b` (matching 2D spatial-order trace/retrace arrays in nm, `32..2048` px/axis), positive scalars `pixel_nm` and `line_hz`; optional telemetry in nm / deflection-equivalent nm (`error`, `deflection`, `baseline`, `x`, `y`, `z`, 1D `wave`); `--mode sequence` also requires `session`, `item_name`, `scanner_offset_x_m`, and `scanner_offset_y_m`.

### Live Nanosurf Scripting Callback (`src/mic_agent/siqual_nanosurf_hook.py`)

The callback is pure Python/NumPy and does **not** import the proprietary `nanosurf` package (your Nanosurf Studio script owns the instrument connection and decides whether to act):

```python
from mic_agent.siqual_nanosurf_hook import evaluate_live_scan

# Height arrays are in metres (unlike NPZ nm); retrace is in spatial order by default.
# Pass deflection_sensitivity_nm_per_v in meta whenever optional voltage channels are supplied.
result = evaluate_live_scan(
    trace_m, retrace_m, None, None, None,
    {"pixel_nm": 2.0, "line_hz": 2.0, "retrace_in_time_order": False},
)
print(result["quality_score"], result["opt_reward"], result["tip_status"], result["recommended_action"])
```

Raw Nanosurf `.nhf` files are not redistributed in this repository. Download the official 40-scan dataset from the Google Drive archive linked in the MLM3 Challenge 1.12 instructions (`https://github.com/kaliningroup/MLM3_Challenges`) before running `--mode real`. All `make replay`, `make verify-stats`, and `make test` commands run offline on the built-in silicon WaveMode simulator (`SiQual-Sim`). Reusable base evaluation modules from our hackathon toolkit are documented in [`PORTING_NOTES.md`](PORTING_NOTES.md).

---

## Dependencies, Input Data, and Model Weights

| Component | Source / Specification | License | Notes |
| --- | --- | --- | --- |
| **Project source code** | `src/mic_agent/`, `scripts/`, `tests/` | MIT | Clean-room `.nhf` HDF5 reader, `SiQual-Sim` WaveMode simulator, `SiQual-Phys` grader, array-only `nanosurf` hook, and statistical verifiers |
| **Core Python packages** | `pyproject.toml` (`numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `h5py>=3.10`, `jsonschema>=4.0`) + `[test]` (`pytest`) | BSD / PSF / MIT | Installed via `pip install -e ".[test]"` or `pip install -r requirements.txt`; exact tested Python 3.12 versions pinned in `constraints-py312.txt` |
| **Optional instrument hook** | `src/mic_agent/siqual_nanosurf_hook.py` (targets `nanosurf==2.0.7` scripts) | MIT (hook) | Array-only Python/NumPy callback; does not import `nanosurf` |
| **Synthetic silicon simulator** | `SiQual-Sim` (`src/mic_agent/afm_1_12_twin.py`) | MIT | Deterministic self-affine silicon, tip dilation, double-tip echoes, discrete PI lag/ringing, noise, drift, and scars |
| **Pre-acquired Nanosurf `.nhf` scans** | Official MLM3 Challenge 1.12 upstream archive (40 scans, 902.5 MB) | Upstream challenge archive | Never redistributed in Git; fetched upstream for local `--mode real` runs |
| **Primary model weights** | None required | N/A | `SiQual-Phys` runs deterministically on CPU with no neural weights |
| **Archived `SiQual-Jev` weights (optional)** | [Hugging Face `W751747834/z2probe-mic3-afm-silicon-quality-weights`](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights) (pinned commit `4ba84c97c57e8093454e8438cd0bddc1c3eb5473`) | Apache-2.0 | `scripts/fetch_artifacts.py --tier train` downloads & SHA-256 verifies the 3 `.safetensors` adapters using stdlib only; loading with HF [`load_adapter.py`](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights/blob/4ba84c97c57e8093454e8438cd0bddc1c3eb5473/load_adapter.py) requires a separate Python 3.12 env matching HF [`requirements-reproduction.txt`](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights/blob/4ba84c97c57e8093454e8438cd0bddc1c3eb5473/requirements-reproduction.txt) (`torch==2.11.0`, `transformers==5.27.1`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`) plus base model `Qwen/Qwen3.5-0.8B` |
| **Hosted interactive dashboard** | `docs/dashboard/index.html` → [wong-ziyi.com/z2probe-mic3-afm-silicon-quality/](https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/) | MIT | Self-contained 5-tab static HTML portal (zero external scripts/CDNs, 5 unique inline PNGs with zero duplication or autoplay loops, interactive Fold Inspector, and analytical Sensitivity Explorer) |

---

## Scope, Prior Studies, and License

**Scope:** Native `.nhf` files carry no independent quality, tip-wear, or contamination labels, so held-out probe transfer tests calibrated responses to added noise, tip dilation, and double-tip echoes rather than certifying native wear or a distinct physical contamination class (tip contamination may present as broadening or echoes, which the diagnostics flag operationally without distinguishing chemical cause). Closed-loop runs evaluate 50 bounded simulated surfaces with fixed tips (8–45 nm, 12/50 double; where `SiQual-Phys` sits +0.02% paired / +0.03% group ratio from unaligned RMS); dynamic degrading-tip loops and live hardware remain future work. Across 38 unseen single-tip simulated surfaces (12 additional surfaces had double tips), noise estimation reached −0.94 pm bias (0.95 pm MAE), whereas blind morphological tip-radius estimation overestimated by +19.99 nm on 38/38 surfaces (MAE = 19.99 nm), so wear relies on relative coherent bandwidth and gradient proxies. On the held-out wear benchmark, all three non-language models separate the synthetic 10→40 nm wear series at 1.000 AUROC (Brier values below 10⁻⁸ sit at the numerical floor). On the separate validation wear cohort, that same perturbation protocol exposed 2/24 Albert positives missed at k = 2 by boosted trees (48 prefixes; 0.0139 pooled validation Brier) and 0/6 deployment empty-prompt abstention (0.608–0.693; note unseen `[missing]` token vs. `"unavailable"` during training) in `SiQual-Jev`.

**Comparison with Prior Studies:** Prior work established photothermal WaveMode dynamics (Gunstheimer et al. 2025), PSD reliability cutoffs (Jacobs et al. 2017), feedback error spectra (González Martínez et al. 2012), line-leveling bias (Nečas et al. 2020, 2024), blind tip reconstruction and wear limits (Villarrubia 1997; Jóźwiak et al. 2012; Vorselen et al. 2016; Wang et al. 2016), cross-spectral FRC and wavelet grading (Koho et al. 2019; Pruchnik et al. 2024; Steves & Xu 2024), autonomous AFM simulators (Liu et al. 2025; Millan-Solsona et al. 2026), and calibrated language-model verification (Li & Wagle 2026; Sifa et al. 2026). This repository integrates lag-registered WaveMode cross-spectral coherence, sensitivity-normalized telemetry attribution, smooth-silicon tip diagnostics, closed-loop stability validation, and empty-prompt verifier auditing inside one fast, open-source Python toolkit.

**License and Citation:** Source code is released under the [MIT License](LICENSE) (`Copyright (c) 2026 Okayama University`); third-party runtime packages retain their permissive BSD/PSF/MIT licenses, the archived `SiQual-Jev` (`Qwen/Qwen3.5-0.8B`) LoRA adapters on Hugging Face follow Apache-2.0, and the upstream pre-acquired Nanosurf silicon scans remain at the original challenge repository. If you build on this toolkit, please cite Team Z² Probe (MLM3 Challenge 1.12, 2026).
