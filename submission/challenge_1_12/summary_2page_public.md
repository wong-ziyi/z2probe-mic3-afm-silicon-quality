# What Trace and Retrace Agree On: Cross-Spectral Quality Grading and Evidence-Removal Auditing for Silicon WaveMode AFM

**Kun Zhao**¹ (Team Leader), **Ziyi Wang**² · **Team Z² Probe** · Machine Learning for Microscopy Hackathon 3 (MLM3), Challenge 1.12

¹Department of Oral Rehabilitation and Regenerative Medicine, ²Department of Advanced International and Information Dentistry, Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan

[Code (MIT)](https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality) · [Interactive Dashboard](https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/) · [2-Minute Video (v1.0.5)](https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality/releases/tag/v1.0.5) · [SiQual-Jev Weights (HF)](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights)

Standard quality scores in sub-nanometer silicon WaveMode AFM fail in opposite directions: raw roughness and Laplacian sharpness reward broadband noise and drive closed-loop tuning into divergence, whereas unaligned trace–retrace RMS rewards blunt tips. Within one Challenge 1.12 submission we pair **two complementary solutions**: **(1) SiQual-Phys**, a deployable 72.1 ms CPU grader built on one rule—surface topography is what trace and retrace agree on once fast-axis lag is removed—and **(2) SiQual-Jev** (Judge-and-Evidence-Verifier), an exploratory fine-tuned 0.8B language verifier with a reusable evidence-removal safety audit for multi-scan tip wear. Across 16 held-out scans from two unseen probes (Clara and Diana; twofold gain shift vs. calibration), SiQual-Phys passes noise (16/16), blunting (16/16), and double-tip echo separation (1.000 AUROC via cepstral `echo_z`). Across 50 unseen simulated fixed-tip loops (8–45 nm, 12/50 double), it prevents divergence (0/50 vs. 4 each for roughness and Laplacian) and meets 11 of 12 criteria, missing the 40/50 four-baseline joint-win target at 9/50 (matching 9/50 paired wins vs. unaligned RMS; 0.8036 vs. 0.8033 mean NRMSE). On validation wear histories, **SiQual-Jev** reached 1.000 AUROC and 50/50 pure-noise rejection yet scored 0.608–0.693 on 6/6 empty prompts (0/6 inside [0.45, 0.55]), exposing persistent semantic affirmative-prior bias on unseen `"[missing]"` prompts. We release SiQual-Phys as our weight-free primary grader and publish SiQual-Jev as an open AI-safety audit benchmark.

- **Solution 1 — Lag-registered physics (SiQual-Phys):** Row leveling, sub-pixel pass alignment, coherence $C_{\text{FB}}(q)$, gain-normalized telemetry, and cepstral echoes run in 72.1 ms median (78.7 ms max) on CPU with a `nanosurf==2.0.7` hook (24/24 parity), passing 16/16 noise, 16/16 blunting, 1.000 echo AUROC, and 0/50 divergent loops (9/50 joint wins).
- **Solution 2 — LLM verifier & safety audit (SiQual-Jev):** Fine-tuned `Qwen/Qwen3.5-0.8B` LoRA (10.8M params, Apache-2.0 on HF, CPU logit replay) jumps from 0.426 to 1.000 validation AUROC and rejects 50/50 noise visits yet fails empty-prompt abstention (0/6 deployment, 0.608–0.693).
- **Empty-prompt diagnostic split:** Option-order averaging removes positional asymmetry by construction yet leaves zero-shot's 0.608–0.622 affirmative prior; Bob abstained on 3/3 wear (0.500–0.516) yet drifted to 0.665–0.693 on 3/3 detail prompts (candidate factors: base prior, `"unavailable"` vs. `"[missing]"` encoding, and fold continuation mix).

## 1. Physical Problem, Dataset Pitfalls, and Three Hypotheses

On smooth silicon wafers imaged in photothermal off-resonance WaveMode (Gunstheimer et al. 2025), row-leveled roughness across the 24 calibration scans ($S_q$ = 170.5–181.0 pm) sits only ~2.3–3.3× above per-pass readout noise (54.7–73.9 pm calibration; 66.0 and 54.7 pm on held-out Clara and Diana), with no tapping phase channel. Auditing metadata across all 40 Nanosurf `.nhf` scans and pixel arrays across the 24 calibration scans (10 channels, 500 × 500 px, 2 nm/px) with our clean-room HDF5 reader (4.45×10⁻¹⁶ parity with NSFopen v2.5.1) revealed four pitfalls: (i) 16/40 filenames (12 calibration, 4 held-out) shift the spot letter one scan ahead of internal HDF5 `item_name` (calibration repeat NCC 0.304–0.875 vs. 0.021–0.030 across wrong filenames); (ii) +2 to +3 px (4–6 nm) fast-axis lag lowers zero-shift trace–retrace correlation to 0.380–0.451 before rising to 0.834–0.899 after alignment; (iii) 2.3–63.2 nm settling drift (53.1–63.2 nm on early post-engage scans) inflates plane roughness up to 1,074 pm; and (iv) Topography duplicates Z-Controller PID Out to 1.27×10⁻²¹ m.

Building on feedback spectra (González Martínez et al. 2012), line-leveling bias (Nečas et al. 2020, 2024), PSD cutoffs (Jacobs et al. 2017), blind tip reconstruction (Villarrubia 1997; Jóźwiak et al. 2012; Vorselen et al. 2016; Wang et al. 2016), cross-spectral FRC and wavelets (Koho et al. 2019; Pruchnik et al. 2024; Steves & Xu 2024), autonomous AFM loops (Liu et al. 2025; Millan-Solsona et al. 2026), and calibrated LLM verifiers (Li & Wagle 2026; Sifa et al. 2026), we test three hypotheses: **(H1)** standard heuristics and gradient-boosted trees break under noise, blunting, or probe shift; **(H2)** lag-registered cross-spectral physics (**SiQual-Phys**) resists both opposite artifact traps; and **(H3)** a fine-tuned sequential language verifier (**SiQual-Jev**) earns deployment trust only if it passes an empty-prompt abstention audit.

## 2. Methods: Grader, Closed-Loop Simulator, and Evidence-Removal Audit

1. **SiQual-Phys (Zero-Weight CPU Grader):** Applies fixed degree-1 QR row leveling (Nečas et al. 2020) and sub-pixel fast-axis registration of trace and retrace passes. From the aligned pair, it computes radial cross-spectral coherence $C_{\text{FB}}(q)$, the 1/7 Fourier ring cutoff $q_{\text{FRC}}$ (rad/nm; Koho et al. 2019), coherent signal fraction, and unbiased signal and noise power spectra. Scaling Z-Controller In and Deflection by inverse photodetector sensitivity yields gain-normalized feedback error across twofold gain shifts; slope correlation separates tracking lag from noise; robust MAD line steps isolate scars without flagging 53–63 nm settling drift; and tip diagnostics combine noise-thresholded curvature proxies, slow-axis gradient retention, dual-pass 2D cepstrum echo detection (Wang et al. 2016), and internal `item_name` spot tracking.
2. **SiQual-Sim (Closed-Loop Silicon Simulator):** Generates self-affine silicon ($S_q$ = 140–260 pm, $H$ = 0.60–0.85), 8–45 nm spherical or double tips, discrete PI lag and ringing, readout noise, settling drift, and scars inside an observation-only 16-step Nelder–Mead tuning loop comparing six single-scan scores on identical initial conditions.
3. **SiQual-Jev (Sequential Verifier & Empty-Prompt Audit):** Fine-tunes `Qwen/Qwen3.5-0.8B` (10.8M LoRA parameters, cross-entropy, Brier, and option-exchange-invariant vocabulary/context KL objective, option-order swapped, out-of-fold Platt calibrated) on disjoint 1,000-example training paths (900 common synthetic + 100 fold-specific trajectories; 50 `"unavailable"` blanks overall, including 5 in the final 100) and evaluates paired progressive-wear (10→40 nm) vs. stable (10 nm) histories ($k$ = 2–4 visits, 30 pm independent jitter; 144 leave-one-probe-out validation real prefixes and 300 simulated prefixes) routed via a physics ambiguity gate (quality in (0.25, 0.80)). Pre-specified deployment gates require 50/50 pure-noise visits < 0.25 and 6/6 stripped-evidence prompts (with unseen `"[missing]"` markers replacing all measurements) inside [0.45, 0.55].

*Figure 1 (Trace–retrace coherence and held-out probe transfer):* (A) Simulated silicon line profile showing fast-axis tracking lag (+4.76 nm, $r$ = 0.501) restored by sub-pixel registration ($r$ = 0.910); (B) radial coherence $C_{\text{FB}}(q)$ and 1/7 cutoff $q_{\text{FRC}}$ (rad/nm) dropping as added noise rises from 0 to +300 pm; (C) held-out Clara and Diana scorecard ($n$ = 16) showing that only SiQual-Phys passes noise, tip blunting, and double-tip echo separation together.

## 3. Held-Out Cross-Probe Transfer, Closed-Loop Tuning, and SiQual-Jev Audit

### 3A. Solution 1 (SiQual-Phys): Unseen Single-Scan Quality and Closed-Loop Control

Six image scores ran once without retuning on 16 held-out scans from two unseen probes (Clara: 0.75 mW CleanDrive, 28.15 mV excitation; Diana: 16.5 nm lift, 18.20 V Sum, 178.37 nm/V sensitivity) under 7-level noise (0–300 pm), 5-level blunting (0, 10–40 nm), and double-tip echo ((5, 8) px, −0.02 nm) perturbations, plus 50 unseen simulated fixed-tip loops (8–45 nm, 12/50 double). Twelve criteria were pre-specified (five calibration: settling drift, runtime, past-only history, scan order, pure-noise null; seven held-out: complete rows, scan order, past-only history, pure-noise null, noise, blunting/echo, and 40/50 joint wins). Only SiQual-Phys passed all three image checks (min |ρ| = 0.964 noise, 0.900 blunting at threshold), rejected 50/50 pure-noise images (max 0.000755 < 0.15), and held 16/16 order and past-only invariance.

| Method | Noise (med. ρ) | Blunting (med. ρ) | Echo AUROC | Mean NRMSE ↓ | Paired Δ vs. RMS | Divergent |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SiQual-Phys** | **16/16 (-1.000)** | **16/16 (-1.000)** | **1.000** | **0.8036** | **+0.02%** | **0** |
| Unaligned trace–retrace RMS | 16/16 (-1.000) | 0/16 (+1.000) | 0.164 | 0.8033 | +0.00% | 0 |
| Haar wavelet correlation | 16/16 (-1.000) | 0/16 (+1.000) | 1.000 | 0.8261 | +3.02% | 0 |
| High-frequency PSD slope | 0/16 (+1.000) | 0/16 (+0.600) | 0.062 | 0.8718 | +9.00% | 0 |
| Laplacian sharpness | 0/16 (+1.000) | 16/16 (-1.000) | 0.301 | 2.0329 | +157.14% | 4 |
| Raw roughness (Sq) | 0/16 (+1.000) | 16/16 (-1.000) | 0.973 | 2.2027 | +176.91% | 4 |

*Noise and blunting columns report passes (Spearman ρ <= -0.90) on 16 held-out scans (8 Clara, 8 Diana) with median ρ; echo AUROC pools 256 pairs. Closed-loop mean NRMSE, mean within-trial paired Δ vs. unaligned trace–retrace RMS (+0.03% group ratio for SiQual-Phys), and divergent runs summarize 50 unseen simulated fixed-tip loops (8–45 nm, 12/50 double). SiQual-Phys echo AUROC uses its dedicated cepstral `echo_z` diagnostic; the five baselines use their scalar scores.*

**Mixed-outcome decision (11 of 12 criteria passed, no single winner selected):** SiQual-Phys beat raw roughness (50/50; 2.2027, 4 divergent), Laplacian sharpness (50/50; 2.0329, 4 divergent), PSD slope (49/50), and Haar correlation (47/50), yet finished with comparable mean error to unaligned RMS across fixed-tip loops (0.8036 vs. 0.8033, +0.02% mean within-trial; 9 wins, 20 ties, 21 losses → 9/50 strict four-baseline joint wins vs. 40/50 target), whereas unaligned RMS fails the held-out tip-perturbation checks (0/16 blunting, 0.164 echo AUROC).

### 3B. Solution 2 (SiQual-Jev): Multi-Scan Tip-Wear Verification and Mechanistic Audit

### Table 2A. Validation Wear (144 Real LOPO / 300 Sim.)

| Wear verifier | Real LOPO Brier ↓ | Sim. Brier ↓ | AUROC (real / sim.) |
| --- | :---: | :---: | :---: |
| SiQual-Phys | 2.06e-17 | 1.96e-17 | 1.000 / 1.000 |
| Gradient-boosted trees | 0.0139 | 2.97e-18 | 1.000 / 1.000 |
| Logistic companion | 5.02e-19 | 7.25e-18 | 1.000 / 1.000 |
| SiQual-Jev (zero-shot cascade) | 0.240 | 0.250 | 0.426 / 0.303 |
| SiQual-Jev (LoRA cascade) | 2.99e-18 | 2.33e-18 | 1.000 / 1.000 |

### Table 2B. SiQual-Jev Evidence-Removal Audit (Validation)

| Verifier / fold | Pure noise < 0.25 (max P) | Empty in [0.45, 0.55] (range) |
| --- | :---: | :---: |
| Zero-shot | 0/50 (0.706) | 0/6 (0.608–0.622) |
| LoRA, Albert held out | 50/50 (0.080) | 0/6 (0.593–0.679) |
| LoRA, Bob held out | 50/50 (0.095) | 3/6 (0.500–0.693) |
| **LoRA, deployment** | **50/50 (0.133)** | **0/6 (0.608–0.693)** |

*Paired 10→40 nm vs. 10 nm histories (k = 2–4, 30 pm jitter) are strongly separable, so ~10⁻¹⁷–10⁻¹⁹ Brier sits at the numerical floor (not a practical ranking); boosted trees missed 2/24 Albert positives (48 prefixes, k = 2; 0.0139 pooled validation real Brier). SiQual-Jev LoRA hit ECE 5.75×10⁻¹⁰ (real) / 7.46×10⁻¹⁰ (sim.) and 0/144 real / 1/300 simulated order flips. Controls use raw order-averaged probabilities with unseen `[missing]` markers; folds share controls and are not pooled. Deployment failure (0/6) excluded both language verifiers from held-out probes and skipped the multimodal variant. Held-out wear (96 real / 300 sim., non-language models): SiQual-Phys 1.86×10⁻¹⁴ / 3.09×10⁻¹⁷, boosted trees 2.47×10⁻⁹ / 2.97×10⁻¹⁸, logistic 1.71×10⁻¹⁷ / 1.12×10⁻¹⁶ (all 1.000 AUROC).*

**Why SiQual-Jev failed empty prompts:** Splitting the six stripped prompts into wear vs. detail (k = 2–4) identifies three candidate contributing factors (not ablated): (i) order-averaging removes positional asymmetry by construction yet leaves zero-shot `Qwen3.5-0.8B`'s semantic affirmative prior (0.608–0.622, 0/144 raw flips from always picking wear); (ii) training used `"unavailable"` (50/1,000 rows) whereas evaluation used unseen `"[missing]"` across visits (no matched `"unavailable"` test counterfactual run); and (iii) each fold's 100-row final continuation mixes 17 real detail positives vs. 10 noise and 5 blanks on probe-specific data (Albert-only for Bob, both for deployment)—matching Bob's 3/3 wear (0.500–0.516) vs. 0.665–0.693 on 3/3 detail and deployment's 0/6 (0.608–0.637 wear, 0.665–0.693 detail), keeping it excluded.

*Figure 2 (Closed-loop tuning and SiQual-Jev audit):* (A) 50-surface unseen fixed-tip closed-loop NRMSE distributions, means, and divergent runs; (B) sorted paired ΔNRMSE (`SiQual-Phys − RMS`) showing the 9 wins, 20 ties, and 21 losses behind the 9/50 joint-win mixed outcome; (C) SiQual-Jev validation AUROC jump (0.426→1.000 real, 0.303→1.000 sim.) alongside saturated non-LLM models; (D) fold-by-fold evidence-removal split separating pure noise (●), empty wear (◆), and empty detail (▲) prompts—exposing Bob's 3/3 wear pass vs. 0/3 detail drift and deployment's 0/6 exclusion (0.608–0.693).

## 4. Native Diagnostics, Scope, Open Toolkit, and Conclusion

**Native Readout & Scope:** Unlabeled native Clara and Diana scans measured 66.0 and 54.7 pm per-pass noise, 1.278 and 1.571 rad/nm $q_{\text{FRC}}$ (Nyquist on Diana), 9.31 and 14.64 nm drift, 10 repeat spots (NCC 0.735), 4 filename spot mismatches, +6.00 nm injected lag and +0.0020 scar-fraction response, and 0/16 native quality flags. Because native `.nhf` files lack quality or wear labels, transfer tests measure calibrated perturbation responses on two probes, and closed-loop runs evaluate 50 bounded fixed-tip simulated surfaces (8–45 nm, 12/50 double; dynamic degrading-tip loops and live hardware remain future work). Across 38 unseen single-tip surfaces (12 additional surfaces had double tips), noise estimation achieved −0.94 pm bias (0.95 pm MAE), whereas blind morphological radius overestimated by +19.99 nm on 38/38 surfaces (MAE = 19.99 nm), so wear uses relative coherent bandwidth and gradient proxies.

**Reproducibility:** SiQual-Phys runs weight-free on CPU (`make replay` < 15 s, local `.nhf`/`.npz` scoring via `evaluate_afm_quality.py --mode real`, 10⁻⁶ verification via `make verify-stats`, offline browser portal). All three excluded SiQual-Jev LoRA adapters (Apache-2.0) and `load_adapter.py` are archived at [huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights](https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights) (`scripts/fetch_artifacts.py --tier train`), with deterministic CPU logit replay.

**Conclusion:** Two operating rules govern automated silicon WaveMode AFM: measure only what trace and retrace agree on after lag removal (SiQual-Phys, 72.1 ms CPU, 16/16 noise and blunting, 1.000 echo AUROC, 0 divergent loops), and trust a learned wear verifier (SiQual-Jev) only after it proves it can abstain when measurement evidence is removed.

**References:** Villarrubia (*J. Res. NIST* 1997); Jóźwiak et al. (*Ultramicroscopy* 2012); González Martínez et al. (*Nanoscale* 2012); Vorselen et al. (*Sci. Rep.* 2016); Wang et al. (*Ultramicroscopy* 2016); Jacobs et al. (*Surf. Topogr.* 2017); Koho et al. (*Nat. Commun.* 2019); Nečas et al. (*MST* 2020; *Ultramicroscopy* 2024); Pruchnik et al. (*Sci. Rep.* 2024); Steves & Xu (*Light Sci. Appl.* 2024); Gunstheimer et al. (*Small* 2025); Liu et al. (*ACS Nano* 2025); Millan-Solsona et al. (*Nat. Commun.* 2026); Li & Wagle (`arXiv:2610.02076`, 2026); Sifa et al. (`arXiv:2612.07552`, 2026).
