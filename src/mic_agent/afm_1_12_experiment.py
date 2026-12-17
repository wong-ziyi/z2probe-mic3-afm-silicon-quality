# SPDX-License-Identifier: MIT
"""Shared paired interventions and endpoints for development and the frozen runner."""
from time import perf_counter

import numpy as np
from scipy import ndimage
from scipy.stats import rankdata, spearmanr

from . import afm_1_12_eval as ev
from . import afm_1_12_loop as loop
from . import afm_1_12_twin as sim
from .nhf_1_12_io import line_level_poly

SIMPLE, PHYS = ev.SCORERS
ARMS = (*loop.REFERENCES, "siqual_phys")
NOISE_PM = (0, 50, 100, 150, 200, 250, 300)
RADII = (0, 10, 20, 30, 40)


def compact(features):
    if features is None:
        return None
    return {k: v for k, v in features.items() if k not in ("rings_q", "frc", "noise_nm2", "signal_nm2")}


def read_scores(raw):
    return {**(raw[SIMPLE] if raw[SIMPLE] is not None else dict.fromkeys(loop.REFERENCES)),
            ARMS[-1]: raw[PHYS]["opt_reward"] if raw[PHYS] is not None else None}


def transformed(d, fn):
    """Change topography on leveled residuals, retaining the original row trends."""
    result = dict(d)
    for k in ("f", "b"):
        a = line_level_poly(d[k])
        result[k] = fn(a) + (d[k] - a)
    return result


def perturbations(d, seed):
    rng = np.random.default_rng(seed)
    fields = {k: rng.standard_normal(d[k].shape) for k in ("f", "b")}
    for pm in NOISE_PM[1:]:
        yield f"n{pm}", {**d, **{k: d[k] + pm*.001*v for k, v in fields.items()}}
    for r in RADII[1:]:
        yield f"r{r}", transformed(d, lambda x: sim.dilate(x, r, d["pixel_nm"]))
    yield "echo", transformed(d, sim.ghost)
    yield "lag", {**d, "b": ndimage.shift(d["b"], (0, -3), order=0, mode="reflect")}
    f = d["f"].copy()
    f[len(f)//2] += 1.
    yield "scar", {**d, "f": f}


def ordinal(name):
    names = sorted(r["filename"] for split in ("dev", "sealed_heldout") for r in ev.catalog(split))
    return names.index(name)


def real_trial(scorer, row, scan):
    d = ev.observation(scan)
    start = perf_counter()
    raw = scorer(d)
    elapsed = perf_counter()-start
    scores = {"native": read_scores(raw)}
    features = {"native": compact(raw[PHYS])}
    for key, altered in perturbations(d, 112000 + ordinal(row["filename"])):
        raw = scorer(altered)
        scores[key] = read_scores(raw)
        features[key] = compact(raw[PHYS])
    repeat = scorer(d)
    order_pass = scores["native"] == read_scores(repeat) and features["native"] == compact(repeat[PHYS])
    return dict(case_id=row["filename"], session=row["session"], probe=row["probe_label"],
                item=scan.metadata.true_item_name, filename_mismatch=scan.metadata.filename_spot_mismatch,
                native_seconds=elapsed, scan_order_invariance=order_pass,
                scores=scores, features=features)


def twin_trial(scorer, scene, rng, index):
    d = sim.observe(scene)
    raw = scorer(d)
    field = {k: rng.standard_normal(d[k].shape) for k in ("f", "b")}
    null = dict(f=.175*field["f"], b=.175*field["b"], pixel_nm=d["pixel_nm"], line_hz=d["line_hz"])
    null_features = compact(scorer(null)[PHYS])
    noisy = {**d, **{k: d[k] + .3*field[k] for k in ("f", "b")}}
    sharp = read_scores(scorer(sim.observe(scene.retip(10.))))
    blunt = read_scores(scorer(sim.observe(scene.retip(40.))))
    injected = read_scores(scorer(noisy))
    traces = loop.paired(scene, ARMS, lambda obs: read_scores(scorer(obs)))
    return dict(case_id=str(index), scores=read_scores(raw), features=compact(raw[PHYS]),
                sharp=sharp, blunt=blunt, noisy=injected,
                null_quality=null_features["quality_score"] if null_features else None,
                null_features=null_features, loop=traces,
                targets=dict(radius_nm=scene.radius, double=scene.double,
                             noise_nm=sim.operating_point(scene)[2], surface_sq_nm=float(scene.surface.std())))


def auc(labels, scores):
    y = np.asarray(labels, dtype=bool)
    x = np.asarray(scores, float)
    n = int(y.sum())
    if n == 0 or n == y.size or x.shape != y.shape or not np.isfinite(x).all():
        raise ValueError("AUROC requires finite scores and both classes")
    return float((rankdata(x)[y].sum() - n*(n+1)/2)/(n*(len(y)-n)))


def ladder(row, arm, prefix, levels):
    scores = row["scores"]
    values = [scores["native"][arm]] + [scores[prefix+str(i)][arm] for i in levels[1:]]
    if None in values or np.ptp(values) == 0:
        return None
    return round(float(spearmanr(levels, values).statistic), 12)


def _echo(rows, arm):
    # A1 to A5 have no dedicated detector. Predeclare low reward as anomaly.
    scores = [r["features"][k]["echo_z"] if arm == ARMS[-1] else -r["scores"][k][arm]
              for k in ("native", "echo") for r in rows]
    return auc([0]*len(rows)+[1]*len(rows), scores)


def _mean(values):
    return float(np.mean(values)) if values else None


def _group(rows, arm):
    def average(key):
        return _mean([r["scores"][key][arm]-r["scores"]["native"][arm] for r in rows])

    noise = [ladder(r, arm, "n", NOISE_PM) for r in rows]
    blunt = [ladder(r, arm, "r", RADII) for r in rows]
    return dict(noise_delta=average("n300"), blunt_delta=average("r40"),
                lag_delta=average("lag"), scar_delta=average("scar"), echo_delta=average("echo"),
                echo_auc=_echo(rows, arm), noise_pass_rate=_mean([v is not None and v <= -.9 for v in noise]),
                blunt_pass_rate=_mean([v is not None and v <= -.9 for v in blunt]),
                mean_reward=_mean([r["scores"]["native"][arm] for r in rows]))


def endpoints(real, twins):
    result = {}
    for arm in ARMS:
        noise = [ladder(r, arm, "n", NOISE_PM) for r in real]
        blunt = [ladder(r, arm, "r", RADII) for r in real]

        def passes(values):
            return sum(v is not None and v <= -.90 for v in values)

        pooled = _group(real, arm)
        groups = {p: _group([r for r in real if r["probe"] == p], arm)
                  for p in sorted({r["probe"] for r in real})}
        equal = {k: _mean([g[k] for g in groups.values()]) for k in pooled}
        valid = [t["loop"][arm] for t in twins if not t["loop"][arm]["failed"]]
        paired = [t["loop"][ARMS[-1]]["nrmse"]-t["loop"][arm]["nrmse"] for t in twins
                  if not t["loop"][ARMS[-1]]["failed"] and not t["loop"][arm]["failed"]]
        result[arm] = dict(noise_rho=noise, blunt_rho=blunt, noise_pass=passes(noise),
                           blunt_pass=passes(blunt), echo_auc=pooled["echo_auc"], pooled=pooled,
                           by_probe=groups, equal_probe=equal,
                           prefers_blunt=sum(t["blunt"][arm] > t["sharp"][arm] for t in twins),
                           prefers_noise=sum(t["noisy"][arm] > t["scores"][arm] for t in twins),
                           mean_tip_delta=_mean([t["blunt"][arm]-t["sharp"][arm] for t in twins]),
                           improved=sum(t["nrmse"] < t["initial"] for t in valid), valid_n=len(valid),
                           paired_n=len(paired), mean_nrmse_phys_minus_arm=_mean(paired),
                           median_nrmse=float(np.median([v["nrmse"] for v in valid])) if valid else None)
    result["closed_loop"] = loop.comparison([r["loop"] for r in twins], ARMS[-1])
    result["null_max"] = max(r["null_quality"] for r in twins)
    labels = [r["targets"]["double"] for r in twins]
    result["physical_echo_auc"] = (auc(labels, [r["features"]["echo_z"] for r in twins])
                                   if len(set(labels)) == 2 else None)
    for name in ("noise_nm", "radius_nm"):
        single = [r for r in twins if not r["targets"]["double"]]
        residual = [r["features"][name]-r["targets"][name] for r in single
                    if name == "noise_nm" or r["features"]["radius_available"]]
        result[name] = dict(n=len(residual), abstained=len(single)-len(residual),
                            bias=float(np.mean(residual)) if residual else None,
                            mae=float(np.mean(np.abs(residual))) if residual else None)
    return result
