# 2-Minute Video Script and 7-Slide Storyboard: Challenge 1.12 (Nanosurf Silicon WaveMode AFM)

- **Event:** Machine Learning for Microscopy Hackathon 3 (MLM3), Challenge 1.12 (*Data quality*)
- **Team:** **Team Z² Probe** · **Kun Zhao** *(Team Leader)*, **Ziyi Wang** · *Okayama University, Japan*
- **Runtime:** `119.1 s` (`232` spoken words, `1920 x 1080 @ 30 fps`, `-16 LUFS`, `30` burned-in `<= 2`-line captions)
- **Public Links:** Code `https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality` · Dashboard `https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/` · Release `https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality/releases/tag/v1.0.3` · Archived `SiQual-Jev` Weights `https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights`

---

## Slide 1: What Trace and Retrace Agree On (`0:00-0:12`)
- **Visual:** Title slide framing Two Complementary Solutions inside one submission (`SiQual-Phys` 72 ms CPU grader + `SiQual-Jev` exploratory LLM verifier & safety audit) alongside line-leveled silicon WaveMode topography and telemetry diagnostics.
- **Narration (24 words):**
  On smooth silicon in WaveMode AFM, real roughness sits only a few times above readout noise. Inside one submission, we pair two complementary solutions.

## Slide 2: Two Ways a Quality Score Can Fool You (`0:12-0:26`)
- **Visual:** Cross-spectral coherence decay as added noise rises from 0 to +300 pm vs. rising raw roughness (0/16 noise, 4 divergent tuning runs) and unaligned trace-retrace RMS (0/16 blunting, 0.164 echo AUROC).
- **Narration (29 words):**
  Standard scores fail in opposite ways. Raw roughness and sharpness chase noise into divergence. Unaligned trace-retrace RMS does the reverse: it rewards a blunt tip that smooths both passes.

## Slide 3: Solution 1 (SiQual-Phys): Score What Both Passes Share (`0:26-0:39`)
- **Visual:** 300-DPI Figure 1 (lag registration +4.76 nm lifting correlation 0.501 to 0.910, cross-spectral coherence decay, and 6x3 held-out Clara and Diana scorecard) plus 72.1 ms CPU runtime, 4.45x10^-16 HDF5 reader parity, and 0 drift false flags.
- **Narration (24 words):**
  Our primary solution, SiQual-Phys, aligns trace and retrace to remove scan lag, reading spectral coherence and double-tip echoes in 72 milliseconds on a CPU.

## Slide 4: Two Unseen Probes Across a Twofold Gain Shift (`0:39-0:56`)
- **Visual:** Held-out Clara and Diana 6x3 scorecard (n = 16; twofold gain shift relative to calibration probes from 7.4 to 18.2 V Sum and 373 to 178 nm/V sensitivity): 16/16 noise (rho = -1.000), 16/16 tip blunting, 1.000 echo AUROC, and 50/50 pure-noise rejections (max 0.000755).
- **Narration (36 words):**
  We tested two unseen probes, Clara and Diana, across a twofold detector gain shift from calibration. Of six image scores, ours alone tracked added noise and tip blunting on all 16 scans, with 1.000 echo AUROC.

## Slide 5: Closed-Loop Tuning: Zero Divergence and Fixed-Tip Parity (`0:56-1:16`)
- **Visual:** 300-DPI Figure 2 (top: 50-surface fixed-tip NRMSE distributions [8-45 nm, 12/50 double] + sorted 9W/20T/21L paired delta vs. RMS; bottom: Solution 2 SiQual-Jev AUROC jump + wear vs. detail empty-prompt split) with 0.8036 mean NRMSE (0/50 diverged), 0.8033 fixed-tip comparison (within 0.04%; 9/50 joint wins vs. 40/50 bar; 11 of 12 pre-specified criteria met), and +19.99 nm blind tip-radius bias.
- **Narration (32 words):**
  Across 50 simulated fixed-tip loops, SiQual-Phys never diverged, reaching 0.8036 NRMSE where roughness and sharpness diverged four times each. It sits within 0.04% of unaligned RMS, clearing 11 of 12 pre-specified criteria.

## Slide 6: Solution 2 (SiQual-Jev): Why Empty Prompts Expose Prior Drift (`1:16-1:41`)
- **Visual:** Dedicated 300-DPI Figure 3 (Solution 2 SiQual-Jev cascade routing, 144 real validation prefix probabilities highlighting 2/24 Albert positives missed at k = 2 by boosted trees, 50/50 pure-noise pass, and wear vs. detail empty-prompt [missing] audit split: Bob 3/3 wear [0.500-0.516] vs. 0/3 detail [0.665-0.693], Deployment 0/6 [0.608-0.693]; adapters archived on Hugging Face).
- **Narration (48 words):**
  Our secondary solution, SiQual-Jev, fine-tunes a 0.8B language model for tip wear. It hit 1.000 validation AUROC and passed 50 noise tests. Yet empty missing-token prompts exposed an affirmative prior: Bob passed wear, but drifted on detail, and deployment scored 0.61 to 0.69 on all six, excluding it.

## Slide 7: Two Open Solutions, Zero Primary Weights, Two Operating Rules (`1:41-1:59`)
- **Visual:** Tip-blunting sweep, dual-pass echo localization, and 16-step convergence summary with under-15 s CPU replay, zero primary weights needed, 5-tab self-contained browser portal, and Hugging Face SiQual-Jev LoRA archive.
- **Narration (39 words):**
  Both solutions are open: SiQual-Phys replays weight-free on a CPU in under 15 seconds, and SiQual-Jev adapters live on Hugging Face. Keep two rules: score what trace and retrace agree on, and audit every AI verifier with empty prompts.
