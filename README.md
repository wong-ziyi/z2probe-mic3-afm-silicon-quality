# What Trace and Retrace Agree On: A Noise- and Tip-Aware Quality Score for Silicon WaveMode AFM

[![License: MIT](https://img.shields.io/badge/license-MIT-2da44e)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![Release v1.0.1](https://img.shields.io/badge/release-v1.0.1-0b2545)](pyproject.toml)
[![Ablation Weights: Hugging Face](https://img.shields.io/badge/Hugging%20Face-Archived%20LoRA%20Ablation-FFD21E)](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights)

**Team Z² Probe** · **Kun Zhao** *(Team Leader)*, **Ziyi Wang**  
*Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan*  
**Event:** Machine Learning for Microscopy Hackathon 3 (MLM3), Challenge 1.12 (*Data quality*, Nanosurf Silicon WaveMode AFM)

- **Online dashboard:** [https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/](https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/)
- **2-page report (PDF):** [`submission/challenge_1_12/summary_2page_public.pdf`](submission/challenge_1_12/summary_2page_public.pdf)
- **2-minute video walkthrough:** [GitHub Release `v1.0.1`](https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality/releases/tag/v1.0.1)
- **Archived language-verifier ablation weights (optional):** [Hugging Face `W751747834/z2probe-mic3-afm-silicon-quality-weights`](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights) *(Apache-2.0; not needed to run `SiQual-Phys`)*

---

## Core Scientific Result

On smooth silicon wafers imaged in photothermal off-resonance atomic force microscopy (Nanosurf WaveMode), row-leveled surface roughness ($S_q$ = 170.5–181.0 pm) sits only a few times above the per-pass readout noise (54.7–66.0 pm), with no tapping phase channel to fall back on. Standard quality scores therefore fail in opposite directions: raw roughness and Laplacian sharpness rise with added noise and cause closed-loop tuning divergence, whereas unaligned trace–retrace RMS penalizes reversible +2 to +3 px (4–6 nm) fast-axis lag and actively improves as the tip blunts. **SiQual-Phys** rests on a single physical rule: surface topography is what trace and retrace agree on once scan lag is removed. It applies fixed degree-1 QR row leveling, registers both passes to sub-pixel accuracy, extracts radial cross-spectral coherence $C_{\text{FB}}(q)$ and the 1/7 Fourier ring cutoff $q_{\text{FRC}}$ (rad/nm), scales feedback telemetry by inverse photodetector sensitivity, and detects double-tip echoes via dual-pass 2D cepstrum peaks in 72.1 ms median (78.7 ms maximum) on a CPU, with a drop-in `nanosurf` callback hook.

Across 16 held-out silicon scans from two unseen probes (Clara and Diana; spanning a twofold gain shift from 7.4 to 18.2 V Sum and 373 to 178 nm/V sensitivity), SiQual-Phys is the only one of six image scores passing all three checks: 16/16 7-level noise series (median $\rho = -1.000$), 16/16 5-level tip-blunting series (median $\rho = -1.000$), and 1.000 echo AUROC, plus 50/50 pure-noise rejections (maximum 0.000755 < 0.15). Across 50 unseen simulated closed-loop trials, SiQual-Phys prevents the divergent runs seen with raw roughness (2.2027 mean NRMSE, 4 diverged) and Laplacian sharpness (2.0329, 4 diverged), converging at 0.8036 mean NRMSE with zero divergent runs.

SiQual-Phys met 11 of the 12 pre-specified criteria (five calibration checks plus seven held-out checks). On sharp, fixed tips it finished within 0.04% of unaligned trace–retrace RMS (0.8036 vs. 0.8033 mean NRMSE; +0.02% mean within-trial; 9 wins, 20 ties, 21 losses; 9/50 joint wins against the 40/50 target across the four designated baselines), while separating cleanly on tip-degradation perturbations where unaligned RMS passes 0/16 blunting series and scores 0.164 echo AUROC. Finally, a fine-tuned `Qwen/Qwen3.5-0.8B` wear verifier trained on the calibration probes (Albert and Bob) matched SiQual-Phys on validation checks (1.000 AUROC, 50/50 pure-noise pass) yet predicted 0.608–0.693 across all six empty `[missing]` prompts on the full-calibration adapter (0/6 inside [0.45, 0.55]; the Bob fold landed 3/6). Under the pre-specified exclusion rule, the language model was excluded from held-out runs, and its LoRA adapters plus PyTorch verification loader are archived on Hugging Face for negative-result reproducibility.

![Real-time 10-channel WaveMode quality grading](docs/assets/hero_wavemode_siqual.gif)

---

## Quick Start: Offline CPU Replay, Local `.nhf` Scans, and Statistical Verification

### 1. Offline CPU Evaluation, Verification, and Local Dashboard

```bash
git clone https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality.git
cd z2probe-mic3-afm-silicon-quality
python -m venv .venv && source .venv/bin/activate
make install

# Run offline synthetic WaveMode replay (< 15 s on CPU; no GPU or .nhf download needed)
make replay

# Score local Nanosurf Studio .nhf or .npz files (10-channel WaveMode, 4.45e-16 parity with NSFopen v2.5.1)
python scripts/evaluate_afm_quality.py --mode real --input path/to/scans/ --out runs/real_qc

# Evaluate past-only multi-scan sequences keyed by internal HDF5 spot metadata
python scripts/evaluate_afm_quality.py --mode sequence --input path/to/scans/ --out runs/seq_qc

# Recompute archived benchmark tables from per-case scalars (1e-6 tolerance)
make verify-stats

# Stage the offline dashboard to runs/replay/dashboard.html (keeps docs/dashboard/index.html clean)
make dashboard

# Run unit, isolation, CLI, and cross-surface table-pinning tests
make test

# Optional: inspect or download the archived Hugging Face LoRA ablation checkpoints (not needed for SiQual-Phys)
python scripts/fetch_artifacts.py --tier train --dry-run
```

### 2. Optional Upstream Nanosurf Challenge Dataset (40 `.nhf` Scans)

Raw Nanosurf `.nhf` files are not redistributed in this repository. Download the official 40-scan dataset from the MLM3 Challenge 1.12 instructions (`https://github.com/kaliningroup/MLM3_Challenges`) before running `--mode real`. All `make replay`, `make verify-stats`, and `make test` commands run offline on the built-in silicon WaveMode simulator (`SiQual-Sim`). Reusable base evaluation modules from our hackathon toolkit are documented in [`PORTING_NOTES.md`](PORTING_NOTES.md).

---

## Dependencies, Input Data, and Model Weights

| Component | Source / Specification | License | Notes |
| --- | --- | --- | --- |
| **Project source code** | `src/mic_agent/`, `scripts/`, `tests/` | MIT | Clean-room `.nhf` HDF5 reader, `SiQual-Sim` WaveMode simulator, `SiQual-Phys` grader, `nanosurf` callback hook, and statistical verifiers |
| **Core Python packages** | `pyproject.toml` (`numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `h5py>=3.10`, `scikit-learn>=1.5`, `jsonschema>=4.0`) | BSD / PSF / MIT | Installed via `make install`; permissive scientific Python stack only |
| **Optional instrument hook** | `src/mic_agent/siqual_nanosurf_hook.py` (targets `nanosurf==2.0.7`) | MIT (hook) | Our pure-Python callback hook compatible with Nanosurf Studio scripting loops |
| **Synthetic silicon simulator** | `SiQual-Sim` (`src/mic_agent/afm_1_12_twin.py`) | MIT | Deterministic self-affine silicon, tip dilation, double-tip echoes, discrete PI lag/ringing, noise, drift, and scars |
| **Pre-acquired Nanosurf `.nhf` scans** | Official MLM3 Challenge 1.12 upstream archive (40 scans, 902.5 MB) | Upstream challenge archive | Never redistributed in Git; fetched upstream for local `--mode real` runs |
| **Primary model weights** | None required | N/A | `SiQual-Phys` runs deterministically on CPU with no neural weights |
| **Excluded ablation weights (optional)** | [Hugging Face `W751747834/z2probe-mic3-afm-silicon-quality-weights`](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights) (pinned commit `4ba84c97c57e8093454e8438cd0bddc1c3eb5473`) | Apache-2.0 | Three `Qwen/Qwen3.5-0.8B` LoRA folds (`Albert`, `Bob`, and full-calibration `deployment`, which is excluded rather than approved) plus PyTorch `load_adapter.py` on HF; fetched via `scripts/fetch_artifacts.py --tier train`; no binaries in Git |
| **Hosted interactive dashboard** | `docs/dashboard/index.html` → [wong-ziyi.com/z2probe-mic3-afm-silicon-quality/](https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/) | MIT | Self-contained static HTML portal (no external scripts or CDNs; archived tables and 4 mechanism walkthroughs) |

---

## Visual Walkthrough of Core Mechanisms

| Cross-Spectral Coherence vs. Noise | Tip Blunting, Double-Tips & Closed-Loop Tuning | Empty-Prompt Audit & CPU Replay |
| :---: | :---: | :---: |
| ![Noise vs Detail Coherence](docs/assets/noise_vs_detail_coherence.gif) | ![Tip Degradation and Closed Loop](docs/assets/tip_degradation_and_closed_loop.gif) | ![Empty-Prompt Audit and Replay](docs/assets/phys_gbdt_jev_and_replay.gif) |

---

## Benchmark Summary (`results/benchmark_summary.json`)

Every number below is recomputed from `results/per_case_metrics.json` and `results/development_metrics.json` at 10⁻⁶ tolerance by `make verify-stats` and checked across this README, the 2-page report, and the browser dashboard in `make test`. Six image scores were evaluated on 16 held-out scans from two unseen probes (Clara and Diana) and 50 unseen simulated closed-loop trials. Gradient-boosted trees evaluated matched wear histories (96 held-out real and 300 simulated prefixes). Both 0.8B language verifiers report validation ablations only after the empty-prompt failure, and the multimodal variant was skipped.

| Method | Noise response | Tip-blunting response | Echo AUROC | Closed-loop wins (mean NRMSE, Δ) | Wear Brier, real / sim. (AUROC) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Raw roughness (Sq) | 0/16 (1.000) | 16/16 (-1.000) | 0.973 | 0/50 (2.2027, +176.91%) | – |
| Laplacian sharpness | 0/16 (1.000) | 16/16 (-1.000) | 0.301 | 0/50 (2.0329, +157.14%) | – |
| Unaligned trace–retrace RMS | 16/16 (-1.000) | 0/16 (1.000) | 0.164 | 21/50 (0.8033, +0.00%) | – |
| High-frequency PSD slope | 0/16 (1.000) | 0/16 (0.600) | 0.062 | 1/50 (0.8718, +9.00%) | – |
| Haar wavelet correlation | 16/16 (-1.000) | 0/16 (1.000) | 1.000 | 3/50 (0.8261, +3.02%) | – |
| **SiQual-Phys** | **16/16 (-1.000)** | **16/16 (-1.000)** | **1.000** | **9/50 joint (0.8036, +0.02%)** | **1.86e-14 (1.000) / 3.09e-17 (1.000)** |
| Gradient-boosted trees | History only | History only | – | – | 2.47e-09 (1.000) / 2.97e-18 (1.000) |
| Zero-shot language verifier | Validation only | Validation only | – | – | Validation 0.24 (0.426) / 0.25 (0.303) |
| Fine-tuned language verifier | Validation only | Validation only | – | – | Validation 2.99e-18 (1.000) / 2.33e-18 (1.000) |
| Multimodal verifier | Not evaluated | Not evaluated | – | – | Skipped after empty-prompt failure |

*Noise and tip-blunting columns report passes (Spearman ρ <= -0.90) across 16 unseen scans from two held-out probes, followed by median ρ. Baseline closed-loop wins count lower NRMSE than SiQual-Phys; a joint win requires SiQual-Phys to beat all four designated baselines (raw roughness, Laplacian sharpness, unaligned trace–retrace RMS, and PSD slope) on the same trial. Percentage deltas average within-trial differences relative to unaligned trace–retrace RMS. Dashes indicate image scores with no multi-scan wear output; language-model rows report validation results only.*

**Scope:** Native `.nhf` files carry no independent quality or tip-wear labels, so held-out probe transfer tests calibrated responses to added noise, tip dilation, and double-tip echoes rather than certifying native wear. Closed-loop runs evaluate 50 simulated surfaces with sharp, fixed tips (where unaligned RMS stays within 0.04% of SiQual-Phys); coherence grading is expected to matter whenever tip state can degrade, though dynamic changing-tip controller loops remain future work. Across 38 unseen single-tip simulated surfaces (12 additional surfaces had double tips), noise estimation reached −0.94 pm bias (0.95 pm MAE), whereas blind morphological tip-radius estimation overestimated by +19.99 nm on 38/38 surfaces (MAE = 19.99 nm), so wear is tracked through relative coherent bandwidth and gradient proxies. Because all three held-out wear models (SiQual-Phys, gradient-boosted trees, and a companion logistic baseline) separate the synthetic 10→40 nm wear series at 1.000 AUROC (Brier values below 10⁻⁸ sit at the numerical floor), that benchmark serves mainly as a robustness probe that caught 2/48 early calibration-probe (Albert) boosted-tree misses (0.0139 pooled validation Brier) and 0/6 empty-prompt abstention (0.608–0.693) on the full-calibration fine-tuned 0.8B language verifier.

### Comparison with Prior Studies and Contributions

Prior work established photothermal off-resonance WaveMode dynamics (Gunstheimer et al. 2025), PSD reliability cutoffs (Jacobs et al. 2017), feedback error-channel PSD separation (González Martínez et al. 2012), line-leveling roughness bias (Nečas et al. 2020, 2024), blind tip reconstruction and wear limits (Villarrubia 1997; Jóźwiak et al. 2012; Vorselen et al. 2016; Wang et al. 2016), cross-spectral FRC and wavelet grading (Koho et al. 2019; Pruchnik et al. 2024; Steves & Xu 2024), autonomous AFM simulators (Liu et al. 2025; Millan-Solsona et al. 2026), and calibrated language-model verification (Li & Wagle 2026; Sifa et al. 2026). This repository integrates lag-registered WaveMode cross-spectral coherence, sensitivity-normalized telemetry attribution, smooth-silicon tip diagnostics, closed-loop stability validation, and empty-prompt verifier auditing inside one fast, open-source Python toolkit.

---

## License and Citation

Source code is released under the [MIT License](LICENSE) (`Copyright (c) 2026 Okayama University`); third-party runtime packages retain their permissive BSD/PSF/MIT licenses, the archived `Qwen/Qwen3.5-0.8B` ablation adapters on Hugging Face follow Apache-2.0, and the upstream pre-acquired Nanosurf silicon scans remain at the original challenge repository. If you build on this toolkit, please cite Team Z² Probe (MLM3 Challenge 1.12, 2026).
