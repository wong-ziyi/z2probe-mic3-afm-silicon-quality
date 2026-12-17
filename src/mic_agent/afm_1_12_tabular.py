# SPDX-License-Identifier: MIT
"""Numeric-only operation on public histories for SiQual-Phys and A7.

Only public descriptors enter the verifier. Each sequence keeps its initial
auxiliary channels fixed, so their changes cannot reveal a simulated retip.
"""
import numpy as np
from scipy import special

FIELDS = ("quality_score", "coherent_sq_nm", "noise_nm", "lag_nm", "eta_coh",
          "q_frc", "gradient", "slow_gradient", "radius_nm", "echo_z", "local_frc_p10")
ARMS = ("siqual_phys", "tabular_logreg_gbdt", "logreg")


def history(scans, k):
    """Produce a causal state with explicit visit order and within-spot changes."""
    if type(k) is not int or not 2 <= k <= min(4, len(scans)):
        raise ValueError("expected prefix length 2 through 4")
    prefix = scans[:k]
    if any(set(s) != set(FIELDS) or any(type(s[key]) not in (float, int) for key in FIELDS)
           for s in prefix):
        raise ValueError("only measured descriptors allowed")
    visits = np.array([[s[key] for key in FIELDS] for s in prefix], dtype=float)
    if not np.isfinite(visits).all():
        raise ValueError("nonfinite public descriptor")
    time = np.arange(k, dtype=float)
    time -= time.mean()
    delta = visits[-1] - visits[0]
    slope = time @ visits / (time @ time)
    return visits, delta, slope


def vector(scans, k):
    """Identical feature vector for logistic regression and boosted trees."""
    visits, delta, slope = history(scans, k)
    return np.r_[float(k), visits[0], visits[-1], visits.mean(0), delta, slope]


def physics_risk(scans, k):
    """Loss of coherent fine detail since first visit, before calibration.

    Positive evidence is a relative decline above 5% in the slow-axis
    gradient. A flat, uninformative pair returns 1/2. This sigmoid is a
    raw monotone score, with a separate fit on calibration histories.
    """
    visits, _, _ = history(scans, k)
    column = visits[:, FIELDS.index("slow_gradient")]
    if min(column[0], column[-1]) <= 1.e-8:
        return .5
    return float(special.expit((np.log(column[0]/column[-1])-.05)/.03))


def platt(p, parameters):
    a, b = parameters
    p = np.asarray(p, dtype=float)
    if (a <= 0 or not np.isfinite([a, b]).all() or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))):
        raise ValueError("invalid calibration")
    return special.expit(a*special.logit(np.clip(p, 1.e-6, 1.-1.e-6)) + b)


def _tree(tree, x):
    node = 0
    for _ in range(16):
        left, right, feature, threshold, value = tree[node]
        if left == right == -1:
            return value
        node = left if float(x[feature]) <= threshold else right
    raise ValueError("unexpected tree depth")


def infer(scans, k, model):
    if model["fields"] != list(FIELDS):
        raise ValueError("descriptor mismatch")
    x = vector(scans, k)
    lr = model["logreg"]
    z = (x-np.asarray(lr["mean"]))/np.asarray(lr["scale"])
    linear = float(z @ np.asarray(lr["coef"])) + lr["intercept"]
    # sklearn's trees branch on float32 input. Preserve their split semantics.
    tree_input = x.astype(np.float32)
    gb = model["gbdt"]
    trees = gb["initial"]
    for tree in gb["trees"]:
        trees += gb["step"]*_tree(tree, tree_input)
    raw = dict(zip(ARMS, [physics_risk(scans, k), float(special.expit(trees)),
                          float(special.expit(linear))]))
    return {name: dict(raw=p, calibrated=float(platt(p, model["calibration"][name])))
            for name, p in raw.items()}
