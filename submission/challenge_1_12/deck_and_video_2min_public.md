# 2-Minute Video Script and 7-Slide Storyboard: Challenge 1.12 (Nanosurf Silicon WaveMode AFM)

- **Event:** Machine Learning for Microscopy Hackathon 3 (MLM3), Challenge 1.12 (*Data quality*)
- **Team:** **Team Z² Probe** · **Kun Zhao** *(Team Leader)*, **Ziyi Wang** · *Okayama University, Japan*
- **Runtime:** `113.5 s` (`253` spoken words, `1920 x 1080 @ 30 fps`, `-16 LUFS`, burned-in `<= 2`-line captions)
- **Public Links:** Code `https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality` · Dashboard `https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/` · Release `https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality/releases/tag/v1.0.1` · Archived LoRA Ablation `https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights`

---

## Slide 1: What Trace and Retrace Agree On (`0:00-0:11`)
- **Visual:** Title slide with line-leveled silicon WaveMode topography, trace-retrace alignment, and telemetry diagnostic card.
- **Narration (29 words):**
  On smooth silicon in WaveMode AFM, real roughness sits only a few times above the noise, with no phase channel. So how do you know a scan is good?

## Slide 2: Two Ways a Quality Score Can Fool You (`0:11-0:27`)
- **Visual:** Cross-spectral coherence decay as added noise rises from 0 to +300 pm vs. rising raw roughness (0/16 noise, 4 divergent tuning runs) and unaligned trace-retrace RMS (0/16 blunting, 0.164 echo AUROC).
- **Narration (37 words):**
  The usual answers fail in opposite ways. Add noise, and raw roughness and sharpness climb, so a tuning loop chases noise. The unaligned trace-retrace difference does the reverse: it prefers a blunt tip that smooths both passes.

## Slide 3: SiQual-Phys: Score What Both Passes Share (`0:27-0:43`)
- **Visual:** 300-DPI Figure 1 plus 72.1 ms CPU runtime, 4.45x10^-16 HDF5 reader parity, and 0 drift false flags across 63 nm settling Z-drift.
- **Narration (35 words):**
  SiQual-Phys follows one rule: surface is what trace and retrace agree on after lag removal. We level each line, register both passes, and read cross-spectral coherence and cepstral ghosts in 72 milliseconds on a CPU.

## Slide 4: Two Unseen Probes Spanning a Twofold Gain Shift (`0:43-1:00`)
- **Visual:** Held-out Clara and Diana transfer (n = 16, 7.4 to 18.2 V Sum, 373 to 178 nm/V sensitivity): 16/16 noise (rho = -1.000), 16/16 tip blunting, 1.000 echo AUROC, and 50/50 pure-noise rejections (max 0.000755).
- **Narration (34 words):**
  We tested two unseen probes, Clara and Diana, spanning a twofold detector gain shift. Of six image scores, ours alone tracked added noise and tip blunting on all 16 scans, with 1.000 echo AUROC.

## Slide 5: Closed-Loop Tuning: Zero Divergence and Sharp-Tip Parity (`1:00-1:21`)
- **Visual:** 300-DPI Figure 2 with 0.8036 mean NRMSE (0/50 diverged), 0.8033 sharp-tip comparison with unaligned RMS (within 0.04%; 9 wins, 20 ties, 21 losses; 11 of 12 pre-specified criteria met), and +19.99 nm blind tip-radius bias.
- **Narration (36 words):**
  Across 50 simulated tuning runs it never diverged, reaching 0.8036 NRMSE where roughness and sharpness diverged four times each. On sharp tips it sits within 0.04% of unaligned RMS, while coherence isolates blunt and double tips.

## Slide 6: An Empty Prompt Tests What Accuracy Cannot (`1:21-1:36`)
- **Visual:** Wear verification and empty-prompt audit (2/48 early Albert boosted-tree misses; 0/6 in-band abstention on the full-calibration fine-tuned Qwen 0.8B adapter answering 0.61-0.69 on stripped prompts; adapters archived on Hugging Face).
- **Narration (39 words):**
  We also fine-tuned a small language model as a wear verifier. It passed every standard check and 50 noise tests. Then we removed all evidence from six prompts, and it still answered 0.61 to 0.69, so it stays out.

## Slide 7: Open Code, No Weights Needed, Two Operating Rules (`1:36-1:53`)
- **Visual:** Tip-blunting sweep, dual-pass echo localization, and 16-step convergence summary with under-15 s CPU replay, no primary weights required, self-contained browser portal, and Hugging Face ablation archive.
- **Narration (43 words):**
  The code is open, needs no model weights, and replays on a CPU in under 15 seconds, with the excluded adapters archived on Hugging Face. Keep two rules: score what both passes agree on, and test every learned verifier on an empty prompt.
