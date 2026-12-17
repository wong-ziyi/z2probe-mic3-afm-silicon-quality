# SPDX-License-Identifier: MIT
"""Shared calibration, feature-only child process and trajectory evaluation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy import optimize, special
from scipy.stats import rankdata

from . import afm_1_12_eval as ev
from . import afm_1_12_tabular as tab


def fit_platt(probabilities, labels):
    """Same constrained binary cross entropy optimization for every arm."""
    p, y = np.asarray(probabilities, float), np.asarray(labels, float)
    if (p.ndim != 1 or p.shape != y.shape or set(y) != {0., 1.}
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("need predictions and both binary outcomes")
    x = special.logit(np.clip(p, 1.e-6, 1.-1.e-6))

    def objective(ab):
        u = ab[0]*x + ab[1]
        residual = special.expit(u) - y
        return float(np.mean(np.logaddexp(0., u)-y*u)), np.array(
            [(residual @ x)/len(y), residual.mean()])

    # Finite stopping rule matters on separable calibration data.
    fit = optimize.minimize(objective, [1., 0.], method="L-BFGS-B", jac=True,
                            bounds=((1.e-6, None), (None, None)),
                            options=dict(ftol=1.e-12, gtol=1.e-8, maxiter=500))
    if not fit.success or not np.isfinite(fit.x).all():
        raise ArithmeticError("calibration did not converge")
    return fit.x.tolist()


def metrics(labels, predictions):
    p, y = np.asarray(predictions, float), np.asarray(labels, int)
    if (p.ndim != 1 or p.shape != y.shape or not set(labels) <= {0, 1}
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("invalid probability vector")
    if not p.size:
        return {"n": 0}
    positive = int(y.sum())
    auc = None
    if 0 < positive < len(p):
        auc = float((rankdata(p)[y == 1].sum()-positive*(positive+1)/2)/(positive*(len(p)-positive)))
    bins = np.minimum(9, np.floor(10*p).astype(int))
    gap = np.bincount(bins, weights=p-y, minlength=10)
    return dict(n=int(p.size), positive=positive, auroc=auc, brier=float(np.mean((p-y)**2)),
                ece=float(abs(gap).sum()/len(y)), sd=float(p.std()),
                wrong_saturation=int(np.sum(((y == 0) & (p == 1)) | ((y == 1) & (p == 0)))))


def public(scored):
    """Project exactly these fields, independent of source, probe and label."""
    return {name: scored[name] for name in tab.FIELDS}


def examples(cases):
    """Yield eligible prefixes without handing a model a future observation."""
    for case in cases:
        pair = case["sequences"]
        if len(pair) != 2 or any(len(seq) != 4 for seq in pair) or pair[0][0] != pair[1][0]:
            raise ValueError("unmatched trajectory")
        for label, sequence in enumerate(pair):
            for k in (2, 3, 4):
                prefix = ev.score_prefix(sequence, k, tuple)
                yield prefix, label


def validate_model(model):
    """Admit only the numeric model schema. Never forward arbitrary metadata."""
    def number(v):
        return type(v) in (int, float) and np.isfinite(v)

    def vector(v, n):
        return type(v) is list and len(v) == n and all(number(x) for x in v)

    if (type(model) is not dict or set(model) != {"fields", "logreg", "gbdt", "calibration"}
            or model["fields"] != list(tab.FIELDS)):
        raise ValueError("model fields")
    lr, gb, cal = model["logreg"], model["gbdt"], model["calibration"]
    n = 1+5*len(tab.FIELDS)
    if (set(lr) != {"scale", "mean", "coef", "intercept"} or not number(lr["intercept"])
            or not all(vector(lr[k], n) for k in ("scale", "mean", "coef")) or min(lr["scale"]) <= 0):
        raise ValueError("logistic coefficients")
    if (set(cal) != set(tab.ARMS) or any(not vector(ab, 2) or ab[0] <= 0 for ab in cal.values())):
        raise ValueError("model calibration")
    if (set(gb) != {"trees", "step", "initial"} or not number(gb["initial"])
            or not number(gb["step"]) or not 0 < gb["step"] <= 1
            or type(gb["trees"]) is not list or not 1 <= len(gb["trees"]) <= 256):
        raise ValueError("boosted trees")
    for tree in gb["trees"]:
        if type(tree) is not list or not 1 <= len(tree) <= 255:
            raise ValueError("tree shape")
        for i, row in enumerate(tree):
            if not vector(row, 5) or any(type(x) is not int for x in row[:3]):
                raise ValueError("tree node")
            left, right, feature = row[:3]
            if ((left, right, feature) != (-1, -1, -2)
                    and not (i < left < right < len(tree) and 0 <= feature < n)):
                raise ValueError("tree split")


_CHILD = """import sys, json, types
import numpy
from scipy import special
source = json.loads(sys.stdin.readline())
def guard(event, args):
    if event == "open" or event.startswith(("os.", "subprocess.", "socket.", "ctypes.dlopen")):
        raise PermissionError("no access to evaluator files")
sys.addaudithook(guard)
module = types.ModuleType("tabular")
exec(compile(source, "tabular", "exec"), module.__dict__)
for line in sys.stdin:
    item = json.loads(line)
    results = [module.infer(p, len(p), item["model"]) for p in item["prefixes"]]
    print(json.dumps(results, allow_nan=False), flush=True)
"""


def predict(model, prefixes):
    """Stateless numerical inference. No source names, outcomes, files or RNGs."""
    validate_model(model)
    prefixes = list(prefixes)
    for p in prefixes:
        tab.history(p, len(p))
    source = Path(tab.__file__).read_text()
    ev.audit_policy(source)
    wire = json.dumps(source) + "\n" + json.dumps(
        dict(model=model, prefixes=prefixes), allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory() as cwd:
        output = subprocess.run([sys.executable, "-I", "-B", "-c", _CHILD], input=wire,
                                capture_output=True, text=True, check=True, timeout=30, cwd=cwd,
                                env={v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                      "MKL_NUM_THREADS")})
    data = json.loads(output.stdout)
    if (len(data) != len(prefixes) or any(set(row) != set(tab.ARMS)
            or any(set(pred) != {"raw", "calibrated"}
                   or any(type(p) is not float or not 0 <= p <= 1 for p in pred.values())
                   for pred in row.values()) for row in data)):
        raise ValueError("bad verifier frame")
    return data


def summarize(rows):
    """Return matched scores and paired effects, keeping the two Bob sessions together."""
    def group(group_rows):
        y = [r["label"] for r in group_rows]
        return {arm: {key: metrics(y, [r[arm][key] for r in group_rows])
                      for key in ("raw", "calibrated")} for arm in tab.ARMS}

    probes = sorted(set(r["probe"] for r in rows))
    grouped = {name: group([r for r in rows if r["probe"] == name]) for name in probes}
    pooled = group(rows)
    equal = {arm: {key: float(np.mean([g[arm]["calibrated"][key] for g in grouped.values()]))
                   for key in ("brier", "auroc", "ece")} for arm in tab.ARMS}
    return dict(pooled=pooled, by_probe=grouped, equal_probe=equal,
                paired_brier_gbdt_minus_phys=pooled[tab.ARMS[1]]["calibrated"]["brier"]
                - pooled[tab.ARMS[0]]["calibrated"]["brier"])
