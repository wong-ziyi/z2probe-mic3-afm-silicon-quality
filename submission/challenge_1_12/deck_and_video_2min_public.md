# 2-Minute Video Script and 7-Slide Storyboard: Challenge 1.12 (Nanosurf Silicon WaveMode AFM)

- **Event:** Machine Learning for Microscopy Hackathon 3 (MLM3), Challenge 1.12 (*Data quality*)
- **Team:** **Team Z² Probe** · **Kun Zhao** *(Team Leader)*, **Ziyi Wang** · *Okayama University, Japan*
- **English narration:** Kun Zhao narrates slides 1, 3, 5, and 7. Ziyi Wang narrates slides 2, 4, and 6.
- **Runtime:** `118.33 s` (`243` spoken words + `5.0 s` YouTube end-screen outro, `1920 x 1080 @ 30 fps`, `-16 LUFS`, `30` contiguous burned-in `<= 2`-line captions)
- **Public Links:** Video (YouTube) `https://youtu.be/UAt5W1RM3Co` · Code `https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality` · Dashboard `https://www.wong-ziyi.com/z2probe-mic3-afm-silicon-quality/` · Release `https://github.com/wong-ziyi/z2probe-mic3-afm-silicon-quality/releases/tag/v1.0.5` · Archived `SiQual-Jev` Weights `https://huggingface.co/W751747834/z2probe-mic3-afm-silicon-quality-weights`

---

## Slide 1: What Trace and Retrace Agree On (`0:00-0:10`)
- **Visual:** Clean title slide introducing two open solutions for silicon WaveMode AFM (`SiQual-Phys` 72 ms CPU grader + `SiQual-Jev` LLM wear verifier & safety audit) beside a centered silicon WaveMode scan and sub-pixel trace-retrace alignment curve (`+4.76 nm` lag removed, `r = 0.50 -> 0.91`).
- **Narration (25 words):**
  On smooth silicon in WaveMode AFM, real roughness sits just above readout noise. To grade image quality and tip wear, we built two open solutions.

## Slide 2: Background: Why Standard Quality Scores Fool You (`0:10-0:23`)
- **Visual:** Two opposite failure modes (`0/16` noise / `4` divergent tuning runs for raw roughness & Laplacian vs. `0/16` blunting / `0.164` echo AUROC for unaligned RMS) beside cross-spectral coherence decay from 0 to +300 pm added noise, with brief dataset context (170–181 pm silicon roughness beneath 53–63 nm settling drift, 4–6 nm lag, and 16/40 filename spot offsets).
- **Narration (24 words):**
  Standard scores fail in opposite ways. Raw roughness and sharpness chase noise into divergence. Unaligned trace-retrace RMS rewards blunt tips that smooth both passes.

## Slide 3: Our Workflow: Two Complementary Solutions End to End (`0:23-0:43`)
- **Visual:** Full-width unified two-solution workflow chart (`fig0_workflow_two_solutions.png`): WaveMode 10-channel `.nhf` input → Degree-1 QR row leveling + sub-pixel lag alignment → **Solution 1 (`SiQual-Phys`, primary 72.1 ms CPU grader)** producing a bounded `[0, 1]` quality score and optimization reward alongside coherence (`C_FB(q)`, `q_FRC`), gain-normalized telemetry, and dual-pass 2D cepstrum tip-degradation flags (`nanosurf` hook) + dashed branch to **Solution 2 (`SiQual-Jev`, exploratory 0.8B LoRA verifier)** gated by an empty-prompt `[missing]` audit (`0/6` → excluded & archived on HF).
- **Narration (46 words):**
  Here is our workflow. After row leveling and lag alignment, Solution 1, SiQual-Phys, computes trace-retrace coherence and cepstral echo flags in 72 milliseconds on a CPU for tuning and tip alerts. On ambiguous histories, Solution 2, SiQual-Jev, is a fine-tuned 0.8B verifier audited with empty prompts.

## Slide 4: Solution 1: Concrete Scored Examples & Unseen Probe Transfer (`0:43-1:01`)
- **Visual:** Full-width 4-state `make replay` scored examples plate (`fig_examples_replay.png`: Reference `0.769` accept, Noise `0.497` retune PID while raw roughness rises `+42%`, Blunt tip `0.723` replace tip while unaligned −RMS reward rises `+15%`, Double-tip `0.752` with cepstral echo `z = 32.2` while unaligned −RMS reward rises `+12%`) topped by held-out Clara & Diana KPIs (`16/16` noise, `16/16` blunting, `1.000` cepstral echo AUROC, `50/50` pure-noise null across a twofold detector-gain shift).
- **Narration (41 words):**
  On silicon examples, SiQual-Phys drops under noise, flags blunt tips, and catches double-tip echoes at z-score 32. Across a twofold gain shift on unseen probes Clara and Diana, it alone passed 16 noise and 16 blunting tests with 1.000 echo AUROC.

## Slide 5: Closed-Loop Tuning: Zero Divergence and Fixed-Tip Parity (`1:01-1:20`)
- **Visual:** Clean wide-layout Panels A & B (`slide5_closed_loop_ab.png`: 50-surface fixed-tip NRMSE distributions + sorted `9W/20T/21L` paired delta vs. unaligned RMS) with `0.8036` mean NRMSE (`0/50` diverged vs. `4` each for raw roughness & Laplacian), `+0.02%` fixed-tip parity (`9/50` joint wins vs. `40/50` target, `11/12` criteria), and `+19.99 nm` blind single-tip radius bias disclosure.
- **Narration (37 words):**
  Across 50 simulated fixed-tip loops, SiQual-Phys never diverged, while roughness and sharpness diverged four times each. Fixed tips explain the +0.02% paired gap with unaligned RMS. SiQual-Phys met 11 of 12 criteria, missing only the joint-win target.

## Slide 6: Solution 2 (SiQual-Jev): Why Empty Prompts Expose Prior Drift (`1:20-1:38`)
- **Visual:** Clean wide-layout Panels C & D (`slide6_jev_audit_cd.png`: 50/50 pure-noise rejection vs. fold-by-fold empty-prompt `[missing]` wear/detail split showing Bob `3/3` wear pass vs. `0/3` detail drift and deployment `0/6` at `0.608–0.693`), keeping the zero-weight CPU grader primary and archiving adapters on Hugging Face.
- **Narration (37 words):**
  Solution 2, SiQual-Jev, hit 1.000 validation AUROC and passed 50 noise controls. Yet empty prompts exposed affirmative prior drift, scoring 0.61 to 0.69 on all six, so we excluded it and archived the weights on Hugging Face.

## Slide 7: Two Open Solutions, Zero Primary Weights, Two Rules (`1:38-1:53`) + End-Screen Outro (`1:53-1:58`)
- **Visual:** Clean closing takeaway slide (`< 15 s` CPU `make replay`, `72.1 ms` weight-free grader + `nanosurf` hook, 5-tab browser portal, HF archive, and held-out Clara & Diana 6×3 green scorecard), followed by a 5.0-second YouTube end-screen outro card (`YouTube_EndScreen_Ending_1280x720.png`) displaying both operating rules and open links.
- **Narration (33 words):**
  Everything is open: SiQual-Phys replays weight-free on a CPU in under 15 seconds, and SiQual-Jev lives on Hugging Face. Score what trace and retrace agree on, and audit AI verifiers with empty prompts.
