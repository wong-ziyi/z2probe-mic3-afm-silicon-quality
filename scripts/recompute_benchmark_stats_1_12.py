# SPDX-License-Identifier: MIT
"""Recompute silicon AFM statistics directly from recorded scalar measurements.

With no arguments, check the complete study in the workbench or the portable
archive in results/. --per-case and --summary select another pair of archives.
The five development gates require development_metrics.json alongside the
observations or at an explicit --development path.
The verifier never scores pixels, fits predictors or generates new surfaces.
"""
from __future__ import annotations

import os
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
from bisect import bisect_left, bisect_right
from datetime import datetime
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
import re
from statistics import fmean, median, pstdev

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT/"bench/results"
DEV = "2026-12-17-afm-1-12-"
FINAL = "2026-12-18-afm-1-12-"
PAPER = BENCH/(FINAL+"paper")/"v1_0_0"
REAL, TWIN = "protected_real_heldout", "protected_twin_holdout"
A6, A7, LR = WEAR = ("siqual_phys", "tabular_logreg_gbdt", "logreg")
A8, A9, A10 = "siqual_jev_zeroshot", "siqual_jev_ft_seq", "siqual_jev_mm_opt"
IMAGE = ("raw_sq", "laplacian_sharpness", "naive_fb_rms", "psd_high_freq_slope", "wavelet_icc", A6)
ARMS = (*IMAGE, A7, A8, A9, A10)
LABELS_V1_0_0 = ("Raw Sq", "Laplacian Sharpness", "Unaligned Fwd–Bwd RMS", "PSD High-Freq Slope",
                 "Haar Wavelet ICC", "SiQual-Phys", "Tabular GBDT", "Zero-Shot LLM Verifier",
                 "Fine-Tuned LLM Verifier", "Multimodal LLM Verifier")
LABELS_V1_0_1 = ("Raw roughness (Sq)", "Laplacian sharpness", "Unaligned trace–retrace RMS",
                 "High-frequency PSD slope", "Haar wavelet correlation", "SiQual-Phys",
                 "Gradient-boosted trees", "Zero-shot language verifier",
                 "Fine-tuned language verifier", "Multimodal verifier")
LABELS = LABELS_V1_0_1
TABLE_COLUMNS_V1_0_0 = ("Arm", "Real Noise Ladders", "Real Blunting", "Echo AUROC",
                        "Closed-Loop Wins /50 (Mean / Δ vs A3)", "Trajectory Brier")
TABLE_COLUMNS_V1_0_1 = ("Method", "Noise response", "Tip-blunting response", "Echo AUROC",
                        "Closed-loop wins (mean NRMSE, Δ)", "Wear Brier, real / sim. (AUROC)")
TABLE_FOOTNOTE_V1_0_1 = (
    "Noise and tip-blunting columns report passes (Spearman ρ <= -0.90) across 16 unseen scans from two held-out probes, "
    "followed by median ρ. Baseline closed-loop wins count lower NRMSE than SiQual-Phys; a joint win requires SiQual-Phys "
    "to beat all four designated baselines (raw roughness, Laplacian sharpness, unaligned trace–retrace RMS, and PSD slope) "
    "on the same trial. Percentage deltas average within-trial differences relative to unaligned trace–retrace RMS. "
    "Dashes indicate image scores with no multi-scan wear output; language-model rows report validation results only."
)
IMAGE_ORDER_V1_0_2 = (
    (A6, "SiQual-Phys"),
    ("naive_fb_rms", "Unaligned trace–retrace RMS"),
    ("wavelet_icc", "Haar wavelet correlation"),
    ("psd_high_freq_slope", "High-frequency PSD slope"),
    ("laplacian_sharpness", "Laplacian sharpness"),
    ("raw_sq", "Raw roughness (Sq)"),
)
TABLE1_COLUMNS_V1_0_2 = (
    "Method", "Noise (med. ρ)", "Blunting (med. ρ)", "Echo AUROC",
    "Mean NRMSE ↓", "Paired Δ vs. RMS", "Divergent",
)
TABLE1_FOOTNOTE_V1_0_2 = (
    "Noise and blunting columns report passes (Spearman ρ <= -0.90) on 16 held-out scans (8 Clara, 8 Diana) with median ρ; "
    "echo AUROC pools 256 pairs. Closed-loop mean NRMSE, mean within-trial paired Δ vs. unaligned trace–retrace RMS "
    "(+0.03% group ratio for SiQual-Phys), and divergent runs summarize 50 unseen simulated fixed-tip loops (8–45 nm, 12/50 double)."
)
TABLE2A_COLUMNS_V1_0_2 = ("Wear verifier", "Real LOPO Brier ↓", "Sim. Brier ↓", "AUROC (real / sim.)")
TABLE2B_COLUMNS_V1_0_2 = ("Verifier / fold", "Pure noise < 0.25 (max P)", "Empty in [0.45, 0.55] (range)")
TABLE2C_COLUMNS_V1_0_2 = ("Held-out wear verifier", "Clara+Diana Brier ↓ (n = 96)", "Sim. Brier ↓ (n = 300)", "AUROC (real / sim.)")
TABLE2D_COLUMNS_V1_0_2 = ("Diagnostic metric", "Real validation (n = 144)", "Simulated validation (n = 300)")
TABLE2_FOOTNOTE_V1_0_2 = (
    "Paired 10→40 nm vs. 10 nm histories (k = 2–4, 30 pm jitter) are strongly separable, so ~10⁻¹⁷–10⁻¹⁹ Brier sits at the "
    "numerical floor (not a practical ranking); boosted trees missed 2/24 Albert positives (48 prefixes, k = 2; 0.0139 pooled validation real Brier). "
    "SiQual-Jev LoRA hit ECE 5.75×10⁻¹⁰ (real) / 7.46×10⁻¹⁰ (sim.) and 0/144 real / 1/300 simulated order flips. "
    "Controls use raw order-averaged probabilities with unseen `[missing]` markers; folds share controls and are not pooled. "
    "Deployment failure (0/6) excluded both language verifiers from held-out probes and skipped the multimodal variant. "
    "Held-out wear (96 real / 300 sim., non-language models): SiQual-Phys 1.86×10⁻¹⁴ / 3.09×10⁻¹⁷, boosted trees "
    "2.47×10⁻⁹ / 2.97×10⁻¹⁸, logistic 1.71×10⁻¹⁷ / 1.12×10⁻¹⁶ (all 1.000 AUROC)."
)
NOISE = ("native", "n50", "n100", "n150", "n200", "n250", "n300")
TIP = ("native", "r10", "r20", "r30", "r40")
STEPS = {*NOISE, *TIP, "echo", "lag", "scar"}
NATIVE = ("coherent_sq_nm", "drift_nm", "error_nm", "lag_nm", "noise_nm", "q_frc",
          "quality_score", "slow_gradient")
FEATURES = (*NATIVE, "echo_z", "scar_fraction", "noisy", "tip_status")
TWIN_FEATURES = ("noise_nm", "radius_nm", "radius_available", "quality_score", "echo_z", "q_frc")
TARGETS = ("double", "noise_nm", "radius_nm", "surface_sq_nm")
DIMS = dict(real=16, fresh=50, real_prefixes=96, fresh_prefixes=300)
ROWS_SHA = "4c1c0c46581b869ec48b9ceb467222af58c1c31510213bfe8b39faccde4daeba"
VERDICT_SHA = "a56363cb7f35a7cc648b52f8e1c058ee8eb6909754ee1f432ccbc444792ab3e3"
# Serialization-independent commitments to the two scalar projections.
CASES_SHA = {2: "0810bf7d9b5c842d1814c45764d111377d0758fcd958e7cd2bd3f45e4a01f73b",
             3: "ddc4bfc6d7a3efd1eaa56f4dd7e9dda8342381cef619c66b738cbe8aa15d48cb"}
SUPPLEMENT_SHA = "3b696b2e45414fe854bca5ea38024ce431fe19ae5f4cb656dd035ab2cf8bc6bc"
PILOT_CELLS_SHA = "9132023020ba5895f29bca91f704eb53aebfc4696c38fa934006fc09ddccbf56"
RECEIPT_SHA = "7e51b1ae53a7a556150a935b336751ddb47d44da95795f6c2ab83672fbe6f009"
TOL = 1.e-6
LOOP_HEADER = "Closed-Loop Wins /50 (Mean / Δ vs A3)"


def require(ok, context):
    if not ok:
        raise ValueError(context)


def decode(data):
    def unique(items):
        require(len(items) == len(dict(items)), "duplicate JSON key")
        return dict(items)
    value = json.loads(data, object_pairs_hook=unique)
    canonical(value)
    return value


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return decode(Path(path).read_bytes())


def check(actual, expected, path="summary"):
    """Exact structure, counts and flags. Never round before testing gates."""
    if type(expected) is dict:
        require(type(actual) is dict and actual.keys() == expected.keys(), path+" keys")
        for key, value in expected.items():
            check(actual[key], value, path+"."+key)
    elif type(expected) is list:
        require(type(actual) is list and len(actual) == len(expected), path+" length")
        for i, (x, y) in enumerate(zip(actual, expected)):
            check(x, y, f"{path}[{i}]")
    elif type(expected) is float:
        # An absolute 1e-6 test alone would accept zero for tiny Brier scores.
        tolerance = TOL
        if "brier" in path.lower() or ".ece" in path:
            tolerance = min(TOL, max(1.e-28, abs(expected)*TOL))
        require(type(actual) in (int, float) and math.isfinite(actual)
                and abs(actual-expected) <= tolerance, f"{path} numeric disagreement")
    else:
        require(type(actual) is type(expected) and actual == expected, path+" mismatch")


def take(record, fields):
    return {k: record[k] for k in fields}


def number(value, lo=-math.inf, hi=math.inf):
    require(type(value) in (float, int) and math.isfinite(value) and lo <= value <= hi,
            "invalid measurement or probability")
    return value


def flag(v):
    require(type(v) is bool, "nonboolean flag")
    return v


def auc(positive, negative):
    """Pairwise credit on the complete cross product, half credit for a tie."""
    if not positive or not negative:
        return None
    neg = sorted(negative)
    credit2 = sum(bisect_left(neg, x)+bisect_right(neg, x) for x in positive)
    return credit2/(2*len(neg)*len(positive))


def rho(values):
    """Correlation of increasing severity with midranks. Constant ladders fail."""
    ordered = sorted(values)
    ranks = [bisect_left(ordered, v)+bisect_right(ordered, v)-len(values) for v in values]
    x = [2*i+1-len(values) for i in range(len(values))]
    norm = math.sqrt(sum(z*z for z in x)*sum(z*z for z in ranks))
    return round(sum(a*b for a, b in zip(ranks, x))/norm, 12) if norm else None


def subsets(rows):
    return {g: [r for r in rows if r["probe"] == g] for g in sorted({r["probe"] for r in rows})}


def averages(groups, fields):
    return {k: fmean(r[k] for r in groups.values()) for k in fields}


def image_group(rows, arm):
    n = len(rows)
    raw = [m["scores"] for m in rows]
    stats = dict(n=n, valid_n=n, mean_reward=fmean(r["native"][arm] for r in raw))
    for label, keys, name in (("noise", NOISE, "noise_spearman_median"),
                              ("tip", TIP, "tip_blunting_spearman_median")):
        rs = [rho([number(r[k][arm]) for k in keys]) for r in raw]
        valid = [x for x in rs if x is not None]
        stats[label+"_rho"] = rs
        stats[label+"_undefined"] = n-len(valid)
        stats[label+"_pass"] = sum(v <= -.9 for v in valid)
        stats[label+"_pass_fraction"] = stats[label+"_pass"]/n
        stats[name] = median(valid) if valid else None
    for k in ("n300", "r40", "echo", "scar", "lag"):
        stats[k+"_mean_delta"] = fmean(r[k][arm]-r["native"][arm] for r in raw)

    def anomaly(step):
        if arm == A6:
            return [number(r["features"][step]["echo_z"]) for r in rows]
        return [-r[step][arm] for r in raw]
    echo = auc(anomaly("echo"), anomaly("native"))
    return dict(**stats, double_tip_auroc=echo, echo_pairs=n*n, echo_pair_credit=echo*n*n)


def image_stats(rows, arm):
    by = {g: image_group(rs, arm) for g, rs in subsets(rows).items()}
    equal = averages(by, ("noise_pass_fraction", "tip_pass_fraction", "double_tip_auroc",
                          "mean_reward", "n300_mean_delta", "r40_mean_delta", "echo_mean_delta",
                          "lag_mean_delta", "scar_mean_delta"))
    return dict(**image_group(rows, arm), by_probe=by, equal_probe=equal)


def native(rows):
    def describe(group):
        repeats = [number(r["repeat"]["ncc"], 0., 1.) for r in group if flag(r["repeat"]["matched"])]
        fs = [r["features"] for r in group]
        z = [f["native"] for f in fs]
        means = {k: fmean(number(m[k]) for m in z) for k in NATIVE}
        return dict(n=len(z), **means, repeat_n=len(repeats),
                    repeat_ncc_median=median(repeats) if repeats else None,
                    filename_mismatches=sum(flag(r["filename_mismatch"]) for r in group),
                    native_noisy_flags=sum(flag(m["noisy"]) for m in z),
                    native_degraded_flags=sum(m["tip_status"].startswith("degraded") for m in z),
                    lag_shift_nm=fmean(f["lag"]["lag_nm"]-f["native"]["lag_nm"] for f in fs),
                    scar_fraction_delta=fmean(f["scar"]["scar_fraction"]-f["native"]["scar_fraction"]
                                               for f in fs))
    by = {g: describe(rs) for g, rs in subsets(rows).items()}
    equal = averages(by, (*NATIVE, "lag_shift_nm", "scar_fraction_delta"))
    p = describe(rows)
    return dict(pooled=p, by_probe=by, equal_probe=equal,
                drift_safety_str=f"{p['native_noisy_flags']}/{p['n']} noisy, "
                                 f"{p['native_degraded_flags']}/{p['n']} tip flags, unlabeled",
                lag_scar_stress_str=f"mean lag change {p['lag_shift_nm']:+.2f} nm, "
                                    f"scar fraction {p['scar_fraction_delta']:+.4f}",
                repeat_spot_consistency_str=f"{p['repeat_n']} repeats, median NCC {p['repeat_ncc_median']:.3f}")


def optimizer(rows):
    """Compare within a seed. A tie never counts toward the four-comparator target."""
    n = len(rows)
    require(n == 50, "optimizer denominator")
    for r in rows:
        for key in ("loop_initial", "loop_blowup", "loop_nrmse"):
            require(set(r[key]) == set(IMAGE), "optimizer arm set")
        require(len({number(x, 0.) for x in r["loop_initial"].values()}) == 1, "unpaired start")
    errors = {a: [number(r["loop_nrmse"][a], 0.) for r in rows] for a in IMAGE}
    best = min(IMAGE[:4], key=lambda a: fmean(errors[a]))
    joint = sum(all(r["loop_nrmse"][A6] < r["loop_nrmse"][b] for b in IMAGE[:4]) for r in rows)
    arms = {}
    for arm, x in errors.items():
        deltas = [(value-ref, ref) for value, ref in zip(x, errors[best])]
        pct = [100*d/ref for d, ref in deltas if ref]
        wins = sum(a < b for a, b in zip(x, errors[A6]))
        ties = sum(a == b for a, b in zip(x, errors[A6]))
        arms[arm] = dict(valid_n=n, failed=0, mean_nrmse=fmean(x), median_nrmse=median(x),
                         paired_vs=best, paired_n=len(pct), paired_mean_percent=fmean(pct) if pct else None,
                         paired_mean_delta=fmean(d for d, _ in deltas),
                         paired_mean_a6_minus_arm=fmean(a-b for a, b in zip(errors[A6], x)),
                         blowups=sum(flag(r["loop_blowup"][arm]) for r in rows),
                         wins_vs_a6=wins, ties_vs_a6=ties, losses_vs_a6=n-wins-ties)
    counts = {k: {a: arms[a][field+"_vs_a6"] for a in IMAGE[:-1]}
              for k, field in (("wins", "losses"), ("ties", "ties"), ("losses", "wins"))}
    blows = arms[A6]["blowups"]
    return dict(n=n, valid_n=n, arms=arms, best_naive=best, joint_wins=joint, **counts,
                blowups=blows, unavailable_blowup_flags=0, passed=(joint >= 40 and blows == 0))


def signed_errors(rows):
    single = [r for r in rows if not flag(r["targets"]["double"])]
    result = {}
    for key in ("noise_nm", "radius_nm"):
        diffs = [number(r["features"][key], 0.)-number(r["targets"][key], 0.) for r in single
                 if key == "noise_nm" or flag(r["features"]["radius_available"])]
        result[key] = dict(n=len(diffs), abstained=len(single)-len(diffs),
                           bias=fmean(diffs) if diffs else None, mae=fmean(map(abs, diffs)) if diffs else None)
    return result


def binary(pairs, *, threshold=False):
    n = len(pairs)
    by_class = ([], [])
    residuals = [[] for _ in range(10)]
    for y, p in pairs:
        require(type(y) is int and y in (0, 1), "nonbinary wear label")
        by_class[y].append(number(p, 0., 1.))
        residuals[min(9, int(p*10))].append(p-y)
    negative, positive = by_class
    answer = {"n": n}
    if n:
        answer.update(positive=len(positive), auroc=auc(positive, negative),
                      brier=fmean((p-y)**2 for y, p in pairs),
                      ece=math.fsum(abs(math.fsum(group)) for group in residuals)/n,
                      sd=pstdev(positive+negative),
                      wrong_saturation=positive.count(0.)+negative.count(1.))
    if threshold:
        answer.update(wear_missed=sum(p < .5 for p in positive),
                      stable_flagged=sum(p >= .5 for p in negative))
    return answer


PREFIXES = list(product((0, 1), (2, 3, 4)))


def require_prefixes(rows, n):
    require(len(rows) == n*6, "wear denominator")
    for r, (y, k) in zip(rows, PREFIXES*n):
        check(r["k"], k, "visit number")
        check(r["label"], y, "progression class")


def trajectories(rows, n, *, protected=False):
    require_prefixes(rows, n)
    def describe(block):
        return {arm: {field: binary([(r["label"], r[arm][field]) for r in block])
                      for field in ("raw", "calibrated")} for arm in WEAR}
    by = {group: describe(block) for group, block in subsets(rows).items()}
    equal = {a: averages({p: panel[a]["calibrated"] for p, panel in by.items()}, ("auroc", "brier", "ece"))
             for a in WEAR}
    full = describe(rows)
    delta = full[A7]["calibrated"]["brier"]-full[A6]["calibrated"]["brier"]
    out = dict(by_probe=by, pooled=full, equal_probe=equal, paired_brier_gbdt_minus_phys=delta)
    if protected:
        counts = {a: take(binary([(r["label"], r[a]["calibrated"]) for r in rows], threshold=True),
                          ("wear_missed", "stable_flagged")) for a in WEAR}
        out.update(expected_n=6*n, valid_n=len(rows), missing=0, calibrated_at_half=counts)
    return out


def flat_history(cases):
    rows = []
    for case in cases:
        require_prefixes(case["wear"], 1)
        for r in case["wear"]:
            require(set(r) == {"k", "label", *WEAR}, "wear fields")
            for a in WEAR:
                require(set(r[a]) == {"raw", "calibrated"}, "missing probability")
            rows.append(dict(probe=case.get("probe", "twin"), **r))
    return rows


def check_trial(trial):
    trace = trial["trace"]
    require(flag(trial["failed"]) is False and type(trial["acquisitions"]) is int
            and trial["acquisitions"] == len(trace) == 16,
            "incomplete optimization")
    require(len(set(tuple(p) for p, _ in trace)) == 16 and trace[0][0] == [1., 2., 1.],
            "duplicate or unpaired settings")
    for xyz, _ in trace:
        require(len(xyz) == 3, "optimizer dimensions")
        for value, (lo, hi) in zip(xyz, ((.4, 1.65), (1., 4.), (.65, 1.4))):
            number(value, lo, hi)
    rewards = [number(x) for _, x in trace]
    idx = rewards.index(max(rewards))
    check(trial["selected"], idx, "earliest maximum")
    require(trace[idx] == [trial["settings"], trial["reward"]], "reward mismatch")
    check(trial["blowup"], number(trial["peak_rms_ratio"], 0.) > 3, "excursion")


def loop_fields(row, *, reduced=False):
    for trial in row["loop"].values():
        if reduced:
            require(not flag(trial["failed"]), "failed trial")
            check(trial["acquisitions"], 16, "acquisition count")
            i = trial["selected"]
            require(type(i) is int and 0 <= i < 16, "invalid selection")
            check(trial["blowup"], number(trial["peak_rms_ratio"], 0.) > 3., "excursion")
            number(trial["reward"])
            for x, (lo, hi) in zip(trial["settings"], ((.4, 1.65), (1., 4.), (.65, 1.4)), strict=True):
                number(x, lo, hi)
        else:
            check_trial(trial)
    return {"loop_"+k: {a: rec[k] for a, rec in row["loop"].items()}
            for k in ("initial", "nrmse", "blowup")}


def projected(raw, *, reduced=False):
    """Generate the scalar-only public projection independently of the public files."""
    cases = []
    for r in raw:
        case = take(r, ("case_id", "split", "failed"))
        m = r["metrics"]
        case["wear"] = [take(q, ("label", "k", *WEAR)) for q in m["wear"]]
        if r["split"] == REAL:
            case.update(take(m, ("session", "probe", "filename_mismatch", "scan_order_invariance",
                                 "causal_prefix", "repeat", "scores")))
            case["features"] = {k: take(f, FEATURES) for k, f in m["features"].items()}
        else:
            check(m["null_quality"], m["null_features"]["quality_score"], "null score")
            case.update(loop_fields(m, reduced=reduced))
            case.update(take(m, ("scores", "noisy", "sharp", "blunt", "targets", "null_quality")))
            case["features"] = take(m["features"], TWIN_FEATURES)
        cases.append(case)
    return cases


def trimmed(rows):
    """Schema 3 keeps every scalar except the visit vectors and optimizer trace."""
    out = []
    for case in rows:
        m = case["metrics"].copy()
        m["wear"] = [{k: v for k, v in p.items() if k != "visits"} for p in m["wear"]]
        if "loop" in m:
            m["loop"] = {a: {k: v for k, v in t.items() if k != "trace"} for a, t in m["loop"].items()}
        out.append({**case, "metrics": m})
    return out


def history_cell(blocks, arm):
    return " / ".join(f"{x['brier']:.3g} ({x['auroc']:.3f})"
                      for x in (b["pooled"][arm]["calibrated"] for b in blocks))


def display_arms(images, opt, histories, pilot_cells):
    arms = {}
    for arm, img in images.items():
        t = opt["arms"][arm]
        joint = arm == A6
        n = opt["joint_wins"] if joint else t["wins_vs_a6"]
        text = f"{n}/50 {'joint' if joint else 'vs A6'}"
        pct = f"{t['paired_mean_percent']:+.2f}%"
        count = lambda field: f"{img[field+'_pass']}/16"
        m = t["mean_nrmse"]
        arms[arm] = dict(**img, noise_ladders_pass_str=count("noise"), tip_ladders_pass_str=count("tip"),
                         noise_cell_str=f"{count('noise')} ({img['noise_spearman_median']:.3f})",
                         tip_cell_str=f"{count('tip')} ({img['tip_blunting_spearman_median']:.3f})",
                         closed_loop_mean_nrmse=m, closed_loop_paired_nrmse_delta_str=pct+" vs "+t["paired_vs"],
                         closed_loop_cell_str=f"{text} ({m:.4f}, {pct})",
                         trajectory_cell_str=history_cell(histories, A6) if joint else "No wear model")
    arms[A6]["closed_loop_joint_wins_str"] = f"{opt['joint_wins']}/50"
    arms[A7] = dict(trajectory_cell_str=history_cell(histories, A7),
                    logistic_companion=history_cell(histories, LR))
    for a in (A8, A9):
        arms[a] = dict(protected_run=False, reason="pruned" if a == A9 else "dev_ablation",
                       trajectory_cell_str=pilot_cells[a], dev_trajectory_cell_str=pilot_cells[a])
    arms[A10] = dict(protected_run=False, reason="A9_failed", dev_trajectory_cell_str="Skipped after A9")
    return arms


def protected(cases, pilot_cells):
    """Recompute the completed archive. No missing, invalid or failed case may be dropped."""
    require(len(cases) == 66 and len({r["case_id"] for r in cases}) == 66, "case count or duplicate")
    real, twin = cases[:16], cases[16:]
    for i, r in enumerate(cases):
        require(not flag(r["failed"]) and r["split"] == (REAL if i < 16 else TWIN), "invalid split or failure")
        if i < 16:
            probe = ("Clara", "Diana")[i//8]
            require(r["probe"] == probe and r["case_id"].startswith(probe+"_"), "wrong probe or order")
            require(set(r["features"]) == set(r["scores"]) == STEPS, "intervention set")
            for step in STEPS:
                score = r["scores"][step]
                require(set(score) == set(IMAGE) and score[A6] == r["features"][step]["quality_score"],
                        "image reward mismatch")
        else:
            require(r["case_id"] == str(i-16+3000), "wrong trial order")
            require(set(r["targets"]) == set(TARGETS), "twin target set")
            for key in ("scores", "noisy", "sharp", "blunt"):
                require(set(r[key]) == set(IMAGE), "twin arm set")
                for value in r[key].values():
                    number(value)
            flag(r["features"]["radius_available"])
            for key in ("noise_nm", "radius_nm"):
                number(r["features"][key], 0.)
                number(r["targets"][key], 0.)
    images = {a: image_stats(real, a) for a in IMAGE}
    loops = optimizer(twin)
    history = {k: trajectories(flat_history(rows), len(rows), protected=True)
               for k, rows in ((REAL, real), (TWIN, twin))}
    null = [number(r["null_quality"], 0., 1.) for r in twin]
    gates = dict(noise_injection_monotonicity=images[A6]["noise_pass"] == 16,
                 tip_blunting_and_echo=images[A6]["tip_pass"] == 16 and images[A6]["double_tip_auroc"] >= .9,
                 closed_loop_nrmse=loops["passed"],
                 scan_order_invariance=all(flag(r["scan_order_invariance"]) for r in real),
                 causal_prefix=all(flag(r["causal_prefix"]) for r in real),
                 gaussian_null=max(null) < .15, all_rows=True)
    arms = display_arms(images, loops, history.values(), pilot_cells)
    best = loops["best_naive"]
    return dict(arms=arms, closed_loop=loops, trajectories=history, signed_errors_nm=signed_errors(twin),
                real_heldout_summary=native(real), fresh_null=dict(n=50, maximum=max(null),
                passed=sum(x < .15 for x in null)), promotion_gates=gates, denominators=DIMS,
                best_naive_baseline=dict(name=best, closed_loop_mean_nrmse=loops["arms"][best]["mean_nrmse"]))


def decision(result, extra):
    gates = result["promotion_gates"]
    primary = ("noise_injection_monotonicity", "tip_blunting_and_echo", "closed_loop_nrmse")
    gates.update(extra)
    passed = all([flag(v) for v in gates.values()])
    hits, failed = [k for k in primary if gates[k]], [k for k in gates if not gates[k]]
    mixed = bool(hits and failed)
    branch = "PROMOTION_PASS" if passed else ("MIXED_OUTCOME" if mixed else "HONEST_NULL_IDENTIFIABILITY")
    result.update(outcome_branch=branch, promotion_passed=passed, missed_checks=failed,
                  winner_arm_name=A6 if passed else None, winner_summary=result["arms"][A6] if passed else None,
                  reported_contender=None if passed else A6, directional_evidence_arm=A6 if mixed else None,
                  directional_summary=result["arms"][A6] if mixed else None, failed_cases=[], primary=A6,
                  human_adversarial=False, jev_promoted=False, execution_status="COMPLETE",
                  mixed_missed_criterion_summary=", ".join(failed),
                  optional_controls=dict.fromkeys(("jev_null", "jev_e4", "jev_calibration"), "skipped_not_applicable"),
                  triggering_pairs=[dict(passed=p, failed=f) for p, f in product(hits, failed)] if mixed else [])
    return result


def calibration_stats(values):
    """Archive diagnostics, including median row-power fractions in five bands."""
    result = {}
    for key in values[0]["calibration"]:
        cells = [r["calibration"][key] for r in values]
        if key == "bands":
            for v in cells:
                require(len(v) == 5 and abs(math.fsum(v)-1) < 1.e-12, "power partitions")
            result[key] = list(map(median, zip(*cells)))
        else:
            result[key] = dict(minimum=min(cells), median=median(cells), maximum=max(cells))
    return result


def identity_check(twins):
    """Independent dev check for exact affine identities using orthogonal projections."""
    import numpy as np
    names = (*IMAGE[:-1], "r0", "r_peak", "per_pass_pm", "error_nm", "deflection_nm")
    x = np.array([[{**t["scores"], **t["calibration"]}[k] for k in names] for t in twins])
    y = np.array([[t["targets"][k] for k in TARGETS] for t in twins])
    scale = np.ptp(y, axis=0)
    y -= y.mean(axis=0)
    x -= x.mean(axis=0)
    require((scale > 0).all(), "constant target")
    out = {a: [] for a in TARGETS}
    for n in (1, 2):
        for cols in combinations(range(len(names)), n):
            q, r = np.linalg.qr(x[:, cols])
            if min(abs(r.diagonal())) < 1.e-12:
                continue
            residual = np.max(abs(y-q@(q.T@y)), axis=0)
            for k, val in zip(TARGETS, residual/scale):
                if val <= 1.e-9:
                    out[k].append([names[i] for i in cols])
    return out


def baselines(source, physics):
    real, twin = source["dev_real"], source["dev_twin"]
    require(len(real) == 24 and len(twin) == 50, "baseline denominator")
    for r, m in zip(real, physics["dev_real"], strict=True):
        require((r["case_id"], r["session"], r["item"]) == (m["case_id"], m["session"], m["item"]),
                "mismatched real input")
        for target, step in (("scores", "native"), ("noisy", "n300")):
            require(r[target] == take(m["scores"][step], IMAGE[:-1]), "real baseline drift")
    for r, m in zip(twin, physics["dev_twin"], strict=True):
        require(r["case_id"] == m["case_id"], "mismatched twin")
        for key in ("sharp", "blunt", "noisy", "scores", "loop"):
            require(r[key] == take(m[key], IMAGE[:-1]), "twin baseline drift")
        require(r["targets"] == m["targets"], "different truth")
    stats = {}
    for a in IMAGE[:-1]:
        trials = [m["loop"][a] for m in twin]
        stats[a] = dict(prefers_noise_real=sum(r["noisy"][a] > r["scores"][a] for r in real),
                        prefers_noise_twin=sum(m["noisy"][a] > m["scores"][a] for m in twin),
                        prefers_blunt=sum(m["blunt"][a] > m["sharp"][a] for m in twin),
                        median_nrmse=median(t["nrmse"] for t in trials),
                        improves_initial=sum(t["nrmse"] < t["initial"] for t in trials),
                        blowups=sum(flag(t["blowup"]) for t in trials))
    check(source["summary"], stats, "baseline")
    check(source["identities"], identity_check(twin), "identities")
    return dict(summary=stats, calibration_real=calibration_stats(real), calibration_twin=calibration_stats(twin),
                regimes=[sum(t["regime"] == i for t in twin) for i in range(4)])


def dev_measurements(data):
    real, twin = data["dev_real"], data["dev_twin"]
    check([r["probe"] for r in real], ["Albert"]*8+["Bob"]*16, "development probes")
    check([t["case_id"] for t in twin], [str(i) for i in range(2000, 2050)], "development twins")
    require(len({r["case_id"] for r in real}) == 24 and flag(data["baseline_parity"]), "development parity")
    loops = optimizer([loop_fields(t) for t in twin])
    names = {"noise_delta": "n300_mean_delta", "blunt_delta": "r40_mean_delta",
             "lag_delta": "lag_mean_delta", "scar_delta": "scar_mean_delta", "echo_delta": "echo_mean_delta",
             "echo_auc": "double_tip_auroc", "noise_pass_rate": "noise_pass_fraction",
             "blunt_pass_rate": "tip_pass_fraction", "mean_reward": "mean_reward"}

    def dev_names(panel):
        return {k: panel[v] for k, v in names.items()}

    out = {}
    for a in IMAGE:
        s = image_stats(real, a)
        t = loops["arms"][a]
        out[a] = dict(noise_rho=s["noise_rho"], blunt_rho=s["tip_rho"], noise_pass=s["noise_pass"],
                      blunt_pass=s["tip_pass"], echo_auc=s["double_tip_auroc"], pooled=dev_names(s),
                      by_probe={k: dev_names(v) for k, v in s["by_probe"].items()},
                      equal_probe=dev_names(s["equal_probe"]),
                      prefers_blunt=sum(m["blunt"][a] > m["sharp"][a] for m in twin),
                      prefers_noise=sum(m["noisy"][a] > m["scores"][a] for m in twin),
                      mean_tip_delta=fmean(m["blunt"][a]-m["sharp"][a] for m in twin),
                      improved=sum(m["loop"][a]["nrmse"] < m["loop"][a]["initial"] for m in twin),
                      valid_n=len(twin), paired_n=len(twin),
                      mean_nrmse_phys_minus_arm=t["paired_mean_a6_minus_arm"], median_nrmse=t["median_nrmse"])
    def echoes(double):
        return [m["features"]["echo_z"] for m in twin if m["targets"]["double"] is double]
    out.update(physical_echo_auc=auc(echoes(True), echoes(False)), **signed_errors(twin),
               closed_loop=dict(joint=loops["joint_wins"], **take(loops, ("wins", "ties", "losses",
                                                                          "passed", "blowups"))),
               null_max=max(number(m["null_quality"], 0., 1.) for m in twin))
    check(data["summary"], out, "physics")
    controls = {k: sum(flag(r[k]) for r in real) for k in ("scan_order_invariance", "causal_prefix", "hook_parity")}
    for name in ("warm_seconds", "hook_seconds"):
        times = [number(r[name], 0.) for r in real]
        suffix = name.removeprefix("warm_")
        controls["median_"+suffix] = median(times)
        controls["max_"+suffix] = max(times)
    settling = [m["features"]["native"] for m in real if m["case_id"] in ("Albert_A_1.nhf", "Bob_A_19.nhf")]
    require(len(settling) == 2, "settling controls")
    controls["settling_pass"] = all(not flag(m["noisy"]) and not m["tip_status"].startswith("degraded")
                                    for m in settling)
    check(data["engineering"], controls, "engineering")
    return dict(summary=out, engineering=controls, loops=loops, native=native(real))


def dev_gates(dev):
    ctl = dev["engineering"]
    return dict(dev_settling=ctl["settling_pass"], dev_runtime=ctl["max_seconds"] < 1.,
                dev_prefix=ctl["causal_prefix"] == 24, dev_order=ctl["scan_order_invariance"] == 24,
                dev_null=dev["summary"]["null_max"] < .15)


def sigmoid(logit):
    if logit < 0:
        x = math.exp(logit)
        return x/(1.+x)
    return 1./(1.+math.exp(-logit))


def transform(p, params):
    z = min(1.-1.e-6, max(1.e-6, number(p, 0., 1.)))
    a, b = params
    require(number(a) > 0., "reversed probability")
    return sigmoid(a*math.log(z/(1.-z))+number(b))


def calibrated(prediction, parameters):
    """Apply the archived map without refitting, including at saturation."""
    value = transform(prediction["raw"], parameters)
    recorded = number(prediction["calibrated"], 0., 1.)
    require(math.isclose(value, recorded, rel_tol=1.e-12, abs_tol=1.e-28), "Platt probability mismatch")
    return value


def deployment_checks(cases, table, summary):
    """Use only the pre-run deployment fold on the two protected cohorts."""
    params = table["folds"]["deployment"]["calibration"]
    checked = {}
    for split, group in ((REAL, cases[:16]), (TWIN, cases[16:])):
        verified = []
        for row in flat_history(group):
            new = {a: dict(raw=row[a]["raw"], calibrated=calibrated(row[a], params[a])) for a in WEAR}
            verified.append({**row, **new})
        check(trajectories(verified, len(group), protected=True), summary[split], split+".Platt")
        checked[split] = len(verified)*len(WEAR)
    return checked


def validate_predictions(rows, reference, parameters):
    require_prefixes(rows, len(reference))
    for i, z in enumerate(rows):
        m = reference[i//6]
        require(z["id"] == m["case_id"] and z["probe"] == m.get("probe", "twin"), "misaligned trajectory")
        fold = parameters[z["probe"] if z["probe"] != "twin" else "deployment"]
        for name in WEAR:
            calibrated(z[name], fold["calibration"][name])


def tabular(table, physics, zero):
    require(table["jitter_offset"] == 212000 and table["jitter_nm"] == .03, "wrong visit stream")
    specs = {"Albert": (["Bob"], ["Albert"], 816, 8),
             "Bob": (["Albert"], ["Bob"], 808, 16), "deployment": (["Albert", "Bob"], [], 824, 50)}
    require(table["folds"].keys() == specs.keys(), "wrong folds")
    for f, (train, test, n, m) in specs.items():
        fold = table["folds"][f]
        check(take(fold, ("real_train", "real_test", "training_sources", "calibration_sources", "testing_sources")),
              dict(real_train=train, real_test=test, training_sources=n, calibration_sources=200, testing_sources=m))
        number(fold["max_export_error"], 0., 1.e-12)
    result = {}
    for source, name in ((table, "summary"), (zero, "zero_jitter_sensitivity")):
        stats = {}
        for split, n in (("dev_real", 24), ("dev_twin", 50)):
            rows = source[split]
            validate_predictions(rows, physics[split], table["folds"])
            stats[split] = trajectories(rows, n)
        check(table[name], stats, "tabular."+name)
        result[name] = stats
    return result


DEV_SPLITS = ("dev_real", "dev_twin")
FOLDS = ("Albert", "Bob", "deployment")


def paired_logits(pair):
    require(len(pair) == 2, "expected both presentation orders")
    return sigmoid(fmean(map(number, pair)))


def null_checks(raw):
    result = {}
    for k, n in (("noise", 50), ("stripped", 6)):
        result[k] = [paired_logits(pair) for pair in raw[k]]
        require(len(result[k]) == n, "evidence control denominator")
    result["noise_pass"] = sum(p < .25 for p in result["noise"])
    result["stripped_pass"] = sum(.45 <= p <= .55 for p in result["stripped"])
    return result


def verify_platt(logits, params):
    """Check first-order stationarity on the separate calibration cohort."""
    require(len(logits) == 1200, "calibration count")
    slope, intercept = params
    require(slope >= 1.e-6, "invalid calibration slope")
    gradient, errors = [], []
    for i, pair in enumerate(logits):
        x = min(1.-1.e-6, max(1.e-6, paired_logits(pair)))
        z = math.log(x/(1.-x))
        e = sigmoid(z*slope+intercept) - int(i % 6 >= 3)
        gradient.append(e*z)
        errors.append(e)
    g = fmean(gradient)
    # At the lower slope bound only rightward movement is feasible.
    require(abs(fmean(errors)) <= TOL and (abs(g) <= TOL or (slope == 1.e-6 and g >= 0.)),
            "inconsistent calibration coefficients")


def verifier_group(rows):
    routed = [r for r in rows if .25 < r["quality_score"] < .80]
    clear = [r for r in rows if not .25 < r["quality_score"] < .80]
    def subset_metric(key, subset):
        return binary([(r["label"], r[key]) for r in subset], threshold=True)

    full = {a: subset_metric(a, rows) for a in (*WEAR, "raw", "verifier", "cascade")}
    flips = sum(flag(r["flip"]) for r in rows)
    paired = {a: fmean((r["label"]-r["cascade"])**2-(r["label"]-r[a])**2 for r in rows)
              for a in WEAR}
    return dict(n=len(rows), ambiguous_n=len(routed), coverage=len(routed)/len(rows),
                clear_phys=subset_metric(A6, clear), ambiguous_verifier=subset_metric("verifier", routed),
                matched=full, flips=flips, e4=flips/len(rows),
                max_symmetry_error=max(r["symmetry_error"] for r in rows), paired_brier_delta=paired)


def verifier_stats(rows):
    full = verifier_group(rows)
    by = {k: verifier_group(v) for k, v in subsets(rows).items()}
    equal = {a: averages({k: x["matched"][a] for k, x in by.items()}, ("brier", "auroc", "ece"))
             for a in full["matched"]}
    matched = full["matched"]
    cascade = matched["cascade"]
    gates = dict(nonempty=full["ambiguous_n"] > 0, ece=cascade["ece"] <= .08,
                 sd=cascade["sd"] >= .15, saturation=cascade["wrong_saturation"] == 0,
                 e4=full["e4"] < .05, symmetry=full["max_symmetry_error"] <= 1.e-12,
                 beats_a6=cascade["brier"] < matched[A6]["brier"],
                 beats_a7=cascade["brier"] < matched[A7]["brier"])
    return dict(pooled=full, by_probe=by, equal_probe=equal, gates=gates)


def dev_verifier(pilot, raw, arm, table):
    record = pilot["arms"][arm]
    inputs = raw["predictions"]
    check(raw["input_sha256"], pilot["input_pins"]["eval.json"])
    require(raw["revision"] == "2fc06364715b967f1860aea9cf38778875588b17", "wrong base revision")
    if arm == A9:
        check(raw["training_sha256"], pilot["input_pins"]["train.json"])
        for key in ("common", *FOLDS):
            require(sum(t["n"] for t in raw["trace"][key]) == (1800 if key == "common" else 200),
                    "incomplete paired training")
    check(sorted(record["folds"]), sorted(FOLDS))
    controls, reconstructed = {}, {k: [] for k in DEV_SPLITS}
    for fold in FOLDS:
        scores = inputs[fold] if arm == A9 else inputs
        params = record["folds"][fold]["parameters"]
        verify_platt(scores["calibration"], params)
        controls[fold] = null_checks(scores)
        check(record["folds"][fold]["null"], controls[fold], arm+"."+fold+".null")
        probe = "twin" if fold == "deployment" else fold
        split = "dev_twin" if probe == "twin" else "dev_real"
        matched = [z for z in table[split] if z["probe"] == probe]
        for logits, base in zip(scores[fold], matched, strict=True):
            sem = paired_logits(logits)
            flip = (logits[0] >= 0.) != (logits[1] >= 0.)
            reverse = 1.-sigmoid(-fmean(logits))
            q = base["visits"][-1]["quality_score"]
            active = .25 < q < .80
            p = transform(sem, params)
            prior = {a: base[a]["calibrated"] for a in WEAR}
            reconstructed[split].append(dict(**take(base, ("id", "probe", "label", "k")), **prior,
                quality_score=q, ambiguous=active, semantic_logits=logits, flip=flip, raw=sem, verifier=p,
                cascade=p if active else prior[A6], symmetry_error=abs(reverse-sem)))
    summary = {}
    for split, derived in reconstructed.items():
        check(record[split], derived, arm+"."+split)
        # Check the actual recorded probabilities as well. A one-ulp change
        # can break an exact rank tie even if the probability error is tiny.
        for r in record[split]:
            require(r["cascade"] == (r["verifier"] if r["ambiguous"] else r[A6]), "incorrect routing")
        summary[split] = verifier_stats(record[split])
        check(record["summary"][split], summary[split], arm+"."+split+".metrics")
    null = all(q["noise_pass"] == 50 and q["stripped_pass"] == 6 for q in controls.values())
    passed = null and all(all(d["gates"].values()) for d in summary.values())
    check(record["null_pass"], null, arm+".evidence")
    check(record["passed"], passed, arm+".pilot")
    return dict(summary=summary, passed=passed, null_pass=null, controls=controls)


def pilot_metrics(pilot, raw, table, dev):
    models = {a: dev_verifier(pilot, raw[a], a, table) for a in (A8, A9)}
    elapsed = (datetime.fromisoformat(pilot["finished_utc"])-datetime.fromisoformat(pilot["start_utc"])).total_seconds()
    cap = 0 <= elapsed <= 5400
    loop = dev["summary"]["closed_loop"]
    check(pilot["dev_loop"], loop, "pilot.closed_loop")
    safe = loop["blowups"] == 0
    go = cap and safe and models[A9]["passed"]
    status = dict(elapsed_seconds=elapsed, within_cap=cap, reward_safety=safe, loop_unchanged=True,
                  jev_promoted=go, a10_eligible=go, primary=A9 if go else A6)
    check(take(pilot, status), status, "pilot.decision")
    require(not go, "unexpected pilot branch")
    return dict(arms=models, **status)


SETTLING = ("Albert_A_1.nhf", "Bob_A_19.nhf")


def engineering_records(physics):
    """Export the individual observations behind the five development gates."""
    scans = physics["dev_real"]
    prior = physics["engineering"]
    settling = {r["case_id"]: take(r["features"]["native"], ("noisy", "tip_status"))
                for r in scans if r["case_id"] in SETTLING}
    nulls = [r["null_quality"] for r in physics["dev_twin"]]
    return dict(dev_settling=dict(scans=settling, passed=prior["settling_pass"]),
                dev_runtime=dict(max_seconds=prior["max_seconds"]),
                dev_prefix=dict(values=[r["causal_prefix"] for r in scans], passed=prior["causal_prefix"]),
                dev_order=dict(values=[r["scan_order_invariance"] for r in scans], passed=prior["scan_order_invariance"]),
                dev_null=dict(values=nulls, passed=sum(x < .15 for x in nulls), maximum=physics["summary"]["null_max"]))


def engineering_gates(dev):
    """Derive flags from measured inputs. A stale aggregate is a verification error."""
    e = dev.get("engineering")
    require(type(e) is dict and set(e) == {"dev_settling", "dev_runtime", "dev_prefix", "dev_order", "dev_null"},
            "five development engineering records required")
    settling = e["dev_settling"]
    require(set(settling["scans"]) == set(SETTLING), "missing settling controls")
    alarms = []
    for row in settling["scans"].values():
        require(type(row["tip_status"]) is str, "invalid settling status")
        alarms.append(flag(row["noisy"]) or row["tip_status"].startswith("degraded"))
    check(settling["passed"], not any(alarms), "dev_settling")
    times = dev["warm_seconds"]
    require(len(times) == 24, "runtime denominator")
    worst = max(number(x, 0.) for x in times)
    check(e["dev_runtime"]["max_seconds"], worst, "dev_runtime")
    gates = dict(dev_settling=not any(alarms), dev_runtime=worst < 1.)
    for key in ("dev_prefix", "dev_order"):
        values = e[key]["values"]
        require(len(values) == 24, key+" denominator")
        passed = sum(flag(x) for x in values)
        check(e[key]["passed"], passed, key)
        gates[key] = passed == 24
    nulls = [number(x, 0., 1.) for x in e["dev_null"]["values"]]
    require(len(nulls) == 50, "dev_null denominator")
    hits = sum(x < .15 for x in nulls)
    check(e["dev_null"]["passed"], hits, "dev_null count")
    check(e["dev_null"]["maximum"], max(nulls), "dev_null maximum")
    gates["dev_null"] = hits == 50
    return gates


def development_supplement(table, pilot, physics):
    """Minimal dev scalars for the development-only cells in the public report."""
    panels = {}
    for split in DEV_SPLITS:
        panels[split] = []
        for i, r in enumerate(table[split]):
            d = dict(probe=r["probe"], label=r["label"], k=r["k"],
                     quality_score=r["visits"][-1]["quality_score"],
                     **{a: r[a]["calibrated"] for a in WEAR})
            for arm in (A8, A9):
                v = pilot["arms"][arm][split][i]
                d[arm] = take(v, ("verifier", "semantic_logits"))
            panels[split].append(d)
    return dict(schema_version=1, **panels, engineering=engineering_records(physics),
                warm_seconds=[r["warm_seconds"] for r in physics["dev_real"]],
                controls={a: {f: take(r["null"], ("noise", "stripped"))
                              for f, r in pilot["arms"][a]["folds"].items()} for a in (A8, A9)})


def verify_supplement(dev):
    """Reconstruct conditional and matched panels without a model or raw data."""
    require(dev["schema_version"] == 1 and len(dev["warm_seconds"]) == 24, "development schema")
    for t in dev["warm_seconds"]:
        number(t, 0.)
    cells, summaries, controls = {}, {}, {}
    for a in (A8, A9):
        summaries[a] = {}
        controls[a] = {}
        for fold in FOLDS:
            c = dev["controls"][a][fold]
            require(len(c["noise"]) == 50 and len(c["stripped"]) == 6, "dev controls")
            controls[a][fold] = dict(noise_pass=sum(number(x, 0., 1.) < .25 for x in c["noise"]),
                stripped_pass=sum(.45 <= number(x, 0., 1.) <= .55 for x in c["stripped"]))
        parts = []
        for key, n in zip(DEV_SPLITS, (24, 50)):
            rows = dev[key]
            require_prefixes(rows, n)
            check([v["probe"] for v in rows], ["twin"]*300 if n == 50 else ["Albert"]*48+["Bob"]*96)
            predicted = []
            for r in rows:
                x, y = r[a]["semantic_logits"]
                p = r[a]["verifier"]
                quality = number(r["quality_score"], 0., 1.)
                sem = paired_logits((x, y))
                predicted.append(dict(**take(r, ("probe", "label", "quality_score", *WEAR)),
                    raw=sem, symmetry_error=abs(1.-sigmoid(-.5*(x+y))-sem), verifier=p,
                    flip=(x >= 0) != (y >= 0), cascade=p if .25 < quality < .8 else r[A6]))
            summaries[a][key] = verifier_stats(predicted)
            m = summaries[a][key]["pooled"]["matched"]["cascade"]
            parts.append(f"{m['brier']:.3g} ({m['auroc']:.3f})")
        cells[a] = "Dev "+" / ".join(parts)
    return cells, summaries, controls


# The third archive independently reconstructs these development displays.
PILOT_KPI = ["0", "6", "0.608", "0.693", "72.1"]


def pilot_kpi(dev):
    missing = dev["controls"][A9]["deployment"]["stripped"]
    return [str(sum(.45 <= p <= .55 for p in missing)), str(len(missing)),
            f"{min(missing):.3f}", f"{max(missing):.3f}", f"{1000*median(dev['warm_seconds']):.1f}"]


def finding_digits(findings, result, dev, *, legacy):
    """Audit the numerical claims in the three release highlights."""
    a = result["arms"][A6]
    loop = result["closed_loop"]
    row = loop["arms"][A6]
    n = str(a["n"])
    total = str(loop["n"])
    scores = [(r["label"], r[A7]) for r in dev["dev_real"]]
    brier = f"{binary(scores)['brier']:.4f}"
    max_time = f"{1000*max(dev['warm_seconds']):.1f}"
    controls = pilot_kpi(dev)
    passed, count, low, high, mid_time = controls
    failures = [] if legacy else [str(int(count)-int(passed)), count]
    expected = [[str(a["noise_pass"]), n, f"{a['noise_spearman_median']:.3f}",
                 str(a["tip_pass"]), n, f"{a['tip_blunting_spearman_median']:.3f}", f"{a['double_tip_auroc']:.3f}"],
                [total, f"{row['mean_nrmse']:.4f}", str(row["blowups"]), str(loop["joint_wins"]), total,
                 f"{row['paired_mean_percent']:+.2f}"],
                [brier, "0.8", passed, count, *failures, low, high, "0.45", "0.55", mid_time, max_time]]
    for i, (text, digits) in enumerate(zip(findings, expected, strict=True)):
        check(re.findall(r"(?<!\d)[+-]?\d+(?:\.\d+)?", text), digits, f"key_findings[{i}]")


def _fmt_brier(value: float) -> str:
    if value >= 0.1:
        return f"{value:.3f}"
    if value >= 1.e-3:
        return f"{value:.4f}"
    return f"{value:.2e}"


def public_tables_v1_0_2(result, dev_supplement):
    """Build all five zero-filler v1.0.2 tables directly from scalar archives."""
    _cells, summaries, _ctrls = verify_supplement(dev_supplement)
    arms = result["arms"]
    loop_arms = result["closed_loop"]["arms"]
    image_feedback = {}
    for key, label in IMAGE_ORDER_V1_0_2:
        a = arms[key]
        t = loop_arms[key]
        image_feedback[label] = [
            f"{a['noise_pass']}/16 ({a['noise_spearman_median']:+.3f})",
            f"{a['tip_pass']}/16 ({a['tip_blunting_spearman_median']:+.3f})",
            f"{a['double_tip_auroc']:.3f}",
            f"{t['mean_nrmse']:.4f}",
            f"{t['paired_mean_percent']:+.2f}%",
            str(t["blowups"]),
        ]

    m_r9 = summaries[A9]["dev_real"]["pooled"]["matched"]
    m_t9 = summaries[A9]["dev_twin"]["pooled"]["matched"]
    m_r8 = summaries[A8]["dev_real"]["pooled"]["matched"]
    m_t8 = summaries[A8]["dev_twin"]["pooled"]["matched"]

    def _wear_row(dr, dt):
        return [_fmt_brier(dr["brier"]), _fmt_brier(dt["brier"]), f"{dr['auroc']:.3f} / {dt['auroc']:.3f}"]

    wear_validation = {
        "SiQual-Phys": _wear_row(m_r9[A6], m_t9[A6]),
        "Gradient-boosted trees": _wear_row(m_r9[A7], m_t9[A7]),
        "Logistic companion": _wear_row(m_r9[LR], m_t9[LR]),
        "SiQual-Jev (zero-shot cascade)": _wear_row(m_r8["cascade"], m_t8["cascade"]),
        "SiQual-Jev (LoRA cascade)": _wear_row(m_r9["cascade"], m_t9["cascade"]),
    }

    def _ctrl_row(cdict):
        n_ok = sum(x < .25 for x in cdict["noise"])
        s_ok = sum(.45 <= x <= .55 for x in cdict["stripped"])
        return [
            f"{n_ok}/50 ({max(cdict['noise']):.3f})",
            f"{s_ok}/6 ({min(cdict['stripped']):.3f}–{max(cdict['stripped']):.3f})",
        ]

    jev_controls = {
        "Zero-shot": _ctrl_row(dev_supplement["controls"][A8]["deployment"]),
        "LoRA, Albert held out": _ctrl_row(dev_supplement["controls"][A9]["Albert"]),
        "LoRA, Bob held out": _ctrl_row(dev_supplement["controls"][A9]["Bob"]),
        "LoRA, deployment": _ctrl_row(dev_supplement["controls"][A9]["deployment"]),
    }

    tr_r = result["trajectories"][REAL]["pooled"]
    tr_t = result["trajectories"][TWIN]["pooled"]
    wear_protected = {
        "SiQual-Phys": _wear_row(tr_r[A6]["calibrated"], tr_t[A6]["calibrated"]),
        "Gradient-boosted trees": _wear_row(tr_r[A7]["calibrated"], tr_t[A7]["calibrated"]),
        "Logistic companion": _wear_row(tr_r[LR]["calibrated"], tr_t[LR]["calibrated"]),
    }

    p_r = summaries[A9]["dev_real"]["pooled"]
    p_t = summaries[A9]["dev_twin"]["pooled"]
    alb = summaries[A9]["dev_real"]["by_probe"]["Albert"]["matched"]["cascade"]
    bob = summaries[A9]["dev_real"]["by_probe"]["Bob"]["matched"]["cascade"]
    eq_r = summaries[A9]["dev_real"]["equal_probe"]["cascade"]
    dep = dev_supplement["controls"][A9]["deployment"]
    dep_n = f"{sum(x < .25 for x in dep['noise'])}/50 (max {max(dep['noise']):.3f})"
    dep_e = f"{sum(.45 <= x <= .55 for x in dep['stripped'])}/6 ({min(dep['stripped']):.3f}–{max(dep['stripped']):.3f}; excluded)"
    jev_diagnostics = {
        "Clear physics-gated prefixes (SiQual-Phys)": [
            f"{p_r['clear_phys']['n']}/{p_r['n']} (Brier {p_r['clear_phys']['brier']:.2e})",
            f"{p_t['clear_phys']['n']}/{p_t['n']} (none gated)",
        ],
        "Ambiguous prefixes routed to SiQual-Jev": [
            f"{p_r['ambiguous_n']}/{p_r['n']} (Brier {p_r['ambiguous_verifier']['brier']:.2e})",
            f"{p_t['ambiguous_n']}/{p_t['n']} (Brier {p_t['ambiguous_verifier']['brier']:.2e})",
        ],
        "Pooled calibrated cascade Brier": [_fmt_brier(m_r9["cascade"]["brier"]), _fmt_brier(m_t9["cascade"]["brier"])],
        "Standalone uncalibrated SiQual-Jev Brier": [_fmt_brier(m_r9["raw"]["brier"]), _fmt_brier(m_t9["raw"]["brier"])],
        "Albert LOPO fold Brier (n = 48)": [_fmt_brier(alb["brier"]), "–"],
        "Bob LOPO fold Brier (n = 96)": [_fmt_brier(bob["brier"]), "–"],
        "Equal-probe average Brier": [_fmt_brier(eq_r["brier"]), "– (single cohort)"],
        "Expected calibration error (ECE)": [f"{m_r9['cascade']['ece']:.2e}", f"{m_t9['cascade']['ece']:.2e}"],
        "Option-order prediction flips": [f"{p_r['flips']}/{p_r['n']}", f"{p_t['flips']}/{p_t['n']}"],
        "Max option-swap symmetry error": [f"{p_r['max_symmetry_error']:.2e}", f"{p_t['max_symmetry_error']:.2e}"],
        "Pure-noise control < 0.25 (shared deployment)": [dep_n, "Shared control"],
        "Empty-prompt control [0.45, 0.55] (shared deployment)": [dep_e, "Shared control"],
    }

    return dict(
        image_feedback=dict(columns=list(TABLE1_COLUMNS_V1_0_2), rows=image_feedback, footnote=TABLE1_FOOTNOTE_V1_0_2),
        wear_validation=dict(columns=list(TABLE2A_COLUMNS_V1_0_2), rows=wear_validation),
        jev_controls=dict(columns=list(TABLE2B_COLUMNS_V1_0_2), rows=jev_controls, footnote=TABLE2_FOOTNOTE_V1_0_2),
        wear_protected=dict(columns=list(TABLE2C_COLUMNS_V1_0_2), rows=wear_protected),
        jev_diagnostics=dict(columns=list(TABLE2D_COLUMNS_V1_0_2), rows=jev_diagnostics),
    )


def public_table(arms, *, version="1.0.0"):
    if version == "1.0.1":
        table = {}
        for key, label in zip(ARMS, LABELS_V1_0_1, strict=True):
            a = arms[key]
            if key in IMAGE:
                loop_cell = a["closed_loop_cell_str"].replace(" vs A6", "")
                wear_cell = a["trajectory_cell_str"] if key == A6 else "–"
                row = [a["noise_cell_str"], a["tip_cell_str"], f"{a['double_tip_auroc']:.3f}",
                       loop_cell, wear_cell]
            elif key == A7:
                row = ["History only", "History only", "–", "–", a["trajectory_cell_str"]]
            elif key == A10:
                row = ["Not evaluated", "Not evaluated", "–", "–", "Skipped after empty-prompt failure"]
            else:
                cell = a["dev_trajectory_cell_str"].replace("Dev ", "Validation ")
                row = ["Validation only", "Validation only", "–", "–", cell]
            table[label] = row
        return table
    table = {}
    for key, label in zip(ARMS, LABELS_V1_0_0, strict=True):
        a = arms[key]
        if key in IMAGE:
            row = [a["noise_cell_str"], a["tip_cell_str"], f"{a['double_tip_auroc']:.3f}",
                   a["closed_loop_cell_str"], a["trajectory_cell_str"]]
        else:
            if key == A7:
                status, cell = "n/a (history)", a["trajectory_cell_str"]
            elif key == A10:
                status, cell = "Skipped (A9 pruned)", a["dev_trajectory_cell_str"]
            else:
                status = "Not run (unseen)"
                cell = a["dev_trajectory_cell_str"].replace("Dev ", "Val. ")
            row = [status, status, "n/a", "n/a", cell]
        table[label] = row
    return table


def check_highlights(highlights, result, dev_kpi, *, version="1.0.0"):
    """Compare display digits separately from the unrounded measurements."""
    a = result["arms"][A6]
    loop = result["closed_loop"]
    row = loop["arms"][A6]
    expected = [[str(a["noise_pass"]), str(a["n"]), f"{a['noise_spearman_median']:.3f}"],
                [str(a["tip_pass"]), str(a["n"]), f"{a['double_tip_auroc']:.3f}",
                 f"{a['tip_blunting_spearman_median']:.3f}"],
                [str(loop["joint_wins"]), str(loop["n"]), str(loop["blowups"]),
                 f"{row['mean_nrmse']:.4f}", f"{row['paired_mean_percent']:+.2f}"], dev_kpi]
    for i, (item, digits) in enumerate(zip(highlights, expected, strict=True)):
        text = item["value"]+" "+item["sub"]
        check(re.findall(r"(?<!\d)[+-]?\d+(?:\.\d+)?", text), digits, f"kpis[{i}]")
    best = loop["best_naive"]
    labels = LABELS_V1_0_1 if version == "1.0.1" else LABELS_V1_0_0
    sub_lower = highlights[2]["sub"].lower()
    require(any(b.lower() in sub_lower for b in (best, labels[ARMS.index(best)])), "wrong tuning reference")


def check_public(per_case, summary, supplement=None):
    """Validate a portable release from only the public scalar archives."""
    version = per_case["schema_version"]
    require(type(version) is int and version in CASES_SHA, "unsupported scalar archive")
    header = dict(schema_version=version, count=66, challenge_id="1.12", rows_sha256=ROWS_SHA,
                  verdict_sha256=VERDICT_SHA)
    check({k: v for k, v in per_case.items() if k != "cases"}, header, "archive")
    rows = per_case["cases"]
    require(type(supplement) is dict, "development_metrics.json required for all twelve gates")
    gates = engineering_gates(supplement)
    cells, _, _ = verify_supplement(supplement)
    dev_kpi = pilot_kpi(supplement)
    check(dev_kpi, PILOT_KPI, "development controls")
    check(digest(canonical(cells)), PILOT_CELLS_SHA, "development displays")
    cases = projected(rows, reduced=True) if version == 3 else rows
    result = decision(protected(cases, cells), gates)
    require(len(result["promotion_gates"]) == 12, "promotion gate denominator")
    release_tag = summary.get("release_tag")
    require(release_tag in ("v1.0.0", "v1.0.1", "v1.0.2", "v1.0.3", "v1.0.4", "v1.0.5"), "unsupported release_tag")
    rel_ver = release_tag.lstrip("v")
    values = take(result, ("denominators", "outcome_branch", "promotion_passed", "jev_promoted",
                           "promotion_gates", "winner_arm_name",
                           "trajectories", "real_heldout_summary", "fresh_null", "signed_errors_nm"))
    fields = ("noise_pass", "tip_pass", "double_tip_auroc", "closed_loop_mean_nrmse", "trajectory_cell_str")
    details = {a: {k: arm.get(k) for k in fields} for a, arm in result["arms"].items()}
    table_ver = "1.0.1" if rel_ver in ("1.0.1", "1.0.2", "1.0.3", "1.0.4", "1.0.5") else "1.0.0"
    values.update(schema_version=1, challenge_id="1.12", release_tag=release_tag, primary_arm=A6,
                  verdict_sha256=VERDICT_SHA, arms_detail=details,
                  public_table_rows=public_table(result["arms"], version=table_ver))
    if rel_ver in ("1.0.2", "1.0.3", "1.0.4", "1.0.5"):
        values["public_tables"] = public_tables_v1_0_2(result, supplement)
    for k in ("closed_loop", "best_naive_baseline"):
        if k in summary:
            values[k] = result[k]
    require(values.keys() <= summary.keys(), "missing public fields "+str(sorted(values.keys()-summary.keys())))
    check(take(summary, values), values, "public")
    if rel_ver in ("1.0.2", "1.0.3", "1.0.4", "1.0.5"):
        check(summary.get("table_columns"), list(TABLE1_COLUMNS_V1_0_2), "public.table_columns")
        check(summary.get("table_footnote"), TABLE1_FOOTNOTE_V1_0_2, "public.table_footnote")
    else:
        columns = summary.get("table_columns")
        require(type(columns) is list and len(columns) == 6, "public.table_columns length")
        if rel_ver == "1.0.1":
            check(columns, list(TABLE_COLUMNS_V1_0_1), "public.table_columns")
            check(summary.get("table_footnote"), TABLE_FOOTNOTE_V1_0_1, "public.table_footnote")
        else:
            check(columns[4], LOOP_HEADER, "public.table_columns[4]")
    check_highlights(summary["kpis"], result, dev_kpi, version=table_ver)
    finding_digits(summary["key_findings"], result, supplement, legacy=version == 2)
    # Detect even compensating edits and arbitrary changes to nonsummarized
    # fields such as case order. The original full-row digest differs because
    # the original acquisition traces are intentionally omitted here.
    check(digest(canonical(rows)), CASES_SHA[version], "scalar case digest")
    check(digest(canonical(supplement)), SUPPLEMENT_SHA, "development scalar digest")
    return result


DEVELOPMENT = {name: BENCH/(DEV+path)/"results.json" for name, path in (
    ("baselines", "baselines"), ("physics", "physics"),
    ("trajectories", "trajectories-independent"), ("pilot", "jev"))}
DEVELOPMENT.update({a: BENCH/(DEV+"jev")/(name+".json") for a, name in ((A8, "a8"), (A9, "a9"))})
COUNCIL = BENCH/(FINAL+"council")
PINS = dict(c0=COUNCIL/"c0.json", c2=COUNCIL/"c2.json", freeze=BENCH/(FINAL+"freeze")/"freeze_manifest.json")
RECEIPT = COUNCIL/"c3.json"
OBSERVED = BENCH/(FINAL+"protected")/"results.json"
VERDICT = BENCH/(FINAL+"verdict")/"verdict.json"
ZERO = PAPER/"zero_jitter.json"
SUPPLEMENT = PAPER/"development_metrics.json"


def read_pinned(path, pin):
    data = path.read_bytes()
    check(digest(data), pin, path.name+" sha256")
    return decode(data)


def workbench():
    """Recalculate the original four studies, independently of presentation files."""
    receipt = read_pinned(RECEIPT, RECEIPT_SHA)
    refs = {key: read_pinned(path, receipt["pins"][key]) for key, path in PINS.items()}
    freeze = refs["freeze"]
    observed = read_pinned(OBSERVED, receipt["results_sha256"])
    verdict = read_pinned(VERDICT, VERDICT_SHA)
    check(receipt["verdict_sha256"], VERDICT_SHA)
    check(observed["schema"], "mic112_observations/1")
    check(verdict["schema"], "mic112_verdict/1")
    check(observed["human_adversarial"], False)
    check(digest(canonical(observed["rows"])), ROWS_SHA, "row commitment")
    evidence = take(receipt, ("finish_sha256", "rows_sha256", "pins"))
    check(evidence["rows_sha256"], ROWS_SHA)
    check(take(observed, evidence), evidence, "observation evidence")
    check(verdict["evidence"], evidence, "verdict evidence")
    src = {key: read_pinned(path, freeze["files"][path.relative_to(ROOT).as_posix()])
           for key, path in DEVELOPMENT.items()}
    zero = read_pinned(ZERO, "a116c77af1a0e6c52501fb6fa7b6073d14f498040c156e1ce61bb26fe7da52ad")
    physics, table, pilot = (src[k] for k in ("physics", "trajectories", "pilot"))
    base = baselines(src["baselines"], physics)
    dev = dev_measurements(physics)
    tab = tabular(table, physics, zero)
    models = pilot_metrics(pilot, take(src, (A8, A9)), table, physics)
    supplement = development_supplement(table, pilot, physics)
    check(engineering_gates(supplement), dev_gates(dev), "development engineering")
    cells, panels, control = verify_supplement(supplement)
    for a in (A8, A9):
        model = models["arms"][a]
        check(panels[a], model["summary"], a+".matched")
        for fold, result in control[a].items():
            check(result, take(model["controls"][fold], result), a+".controls."+fold)
    check(digest(canonical(supplement)), SUPPLEMENT_SHA, "development projection")
    check(pilot_kpi(supplement), PILOT_KPI)
    check(digest(canonical(cells)), PILOT_CELLS_SHA)
    cases = projected(observed["rows"])
    check(digest(canonical(cases)), CASES_SHA[2])
    check(digest(canonical(trimmed(observed["rows"]))), CASES_SHA[3])
    result = decision(protected(cases, cells), dev_gates(dev))
    deployment_checks(cases, table, result["trajectories"])
    check(take(verdict, result), result, "verdict")
    check(verdict["null_summary"], {"summary_str": None}, "null summary")
    check(take(receipt, result.keys() & receipt.keys()), take(result, result.keys() & receipt.keys()), "receipt")
    return dict(baselines=base, physics=dev, trajectories=tab, pilot=models, protected=result), supplement


def brief(result):
    loop = result["closed_loop"]
    best = loop["best_naive"]
    counts = "/".join(str(loop[k][best]) for k in ("wins", "ties", "losses"))
    a = result["arms"][A6]
    noise, tip = (result["signed_errors_nm"][k] for k in ("noise_nm", "radius_nm"))
    print(f"{result['outcome_branch']}  66/66 cases  96+300 wear prefixes  tolerance {TOL:g}")
    gates = result["promotion_gates"]
    print(f"{sum(gates.values())}/{len(gates)} gates passed  "
          f"missed={','.join(result['missed_checks'])}  winner_arm_name={json.dumps(result['winner_arm_name'])}")
    print(f"SiQual-Phys noise {a['noise_pass']}/16, blunting {a['tip_pass']}/16, "
          f"echo AUROC {a['double_tip_auroc']:.6f} ({a['echo_pairs']} pairs)")
    print(f"Joint wins {loop['joint_wins']}/50 (required 40), W/T/L vs {best} {counts}, "
          f"nulls {result['fresh_null']['passed']}/50")
    print(f"Single tips (n={tip['n']}) noise bias {noise['bias']*1000:+.3f} pm, "
          f"MAE {noise['mae']*1000:.3f} pm, radius bias {tip['bias']:+.3f} nm, MAE {tip['mae']:.3f} nm")


def archive_paths():
    """Use the release layout or a pristine export before the files are moved."""
    release = ROOT/"results"
    if release.is_dir() and not RECEIPT.exists():
        return (release/"per_case_metrics.json", release/"benchmark_summary.json",
                release/"development_metrics.json")
    report = ROOT/"submission/challenge_1_12"
    return (report/"per_case_metrics_public.json", report/"benchmark_summary_public.json", SUPPLEMENT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--workbench", action="store_true", help="verify the full study alone")
    scope.add_argument("--public", action="store_true", help="verify the portable archives alone")
    parser.add_argument("--per-case", "--cases", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--verify", action="store_true", help="verify the selected archives (default)")
    parser.add_argument("--emit-development", type=Path, help="write the validated scalar supplement once")
    args = parser.parse_args(argv)
    if bool(args.per_case) != bool(args.summary):
        parser.error("supply --per-case and --summary together")
    if args.workbench and (args.per_case or args.development):
        parser.error("portable archives require public mode")
    study = args.workbench or (not (args.public or args.per_case) and RECEIPT.is_file())
    if args.emit_development and not study:
        parser.error("only the full study can generate a development archive")
    try:
        if study:
            data, generated = workbench()
            result = data["protected"]
            if args.emit_development:
                with args.emit_development.open("xb") as f:
                    f.write(canonical(generated)+b"\n")
            else:
                check(canonical(read(SUPPLEMENT)), canonical(generated), "development release")
            print("Verified development baselines, physics, trajectories, verifier and recorded verdict.")
        if not args.workbench:
            if args.per_case:
                cases, summary = args.per_case, args.summary
                dev_path = cases.with_name("development_metrics.json")
            else:
                cases, summary, dev_path = archive_paths()
            public = check_public(read(cases), read(summary), read(args.development or dev_path))
            if study:
                check(public, result, "cross-archive parity")
            else:
                result = public
            print("Verified portable scalar archive. Development displays recomputed.")
        brief(result)
    except (ValueError, TypeError, IndexError, AttributeError, OSError, ArithmeticError, KeyError) as exc:
        parser.exit(1, f"Scalar verification FAILED ({type(exc).__name__}) {exc}\n")


if __name__ == "__main__":
    main()
