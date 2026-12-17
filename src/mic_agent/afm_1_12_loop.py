# SPDX-License-Identifier: MIT
"""Equal-budget closed-loop test. Optimizer receives one scalar per request."""
import numpy as np

from .afm_1_12_eval import NonfiniteObservation
from .afm_1_12_twin import BOUNDS, NOMINAL, observe
from .nhf_1_12_io import line_level_poly

REFERENCES = ("raw_sq", "laplacian_sharpness", "naive_fb_rms",
              "psd_high_freq_slope", "wavelet_icc")


def nelder_mead(reward):
    """Maximize on a bounded simplex. Charge all 16 distinct acquisition requests."""
    bounds = np.array(BOUNDS)
    start = np.array(NOMINAL)
    simplex = [start, *(start + np.diag([.33, .7, .18]))]
    history = {}
    span = bounds[:, 1] - bounds[:, 0]

    class Done(Exception):
        pass

    def ask(point):
        point = np.clip(point, *bounds.T)
        key = tuple(float(x) for x in point)
        if key not in history:
            if len(history) == 16:
                raise Done
            value = reward(key)
            value = float(value) if value is not None else -np.inf
            history[key] = (value if np.isfinite(value) else -np.inf, -len(history), point)
        return history[key]

    def rank(item):
        return item[:2]

    vertices = list(map(ask, simplex))
    try:
        while len(history) < 16:
            before = len(history)
            vertices.sort(key=rank, reverse=True)
            center = np.mean([p[2] for p in vertices[:-1]], axis=0)
            worst = vertices[-1][2]
            reflected = ask(2*center-worst)
            if reflected[0] > vertices[0][0]:
                expanded = ask(center + 2*(reflected[2]-center))
                vertices[-1] = max(reflected, expanded, key=rank)
            elif reflected[0] > vertices[-2][0]:
                vertices[-1] = reflected
            else:
                outside = reflected[0] > vertices[-1][0]
                target = reflected if outside else vertices[-1]
                contracted = ask((center + target[2])/2)
                if contracted[0] > target[0] or (outside and contracted[0] == target[0]):
                    vertices[-1] = contracted
                else:
                    for i in range(1, 4):
                        vertices[i] = ask((vertices[0][2] + vertices[i][2])/2)
            if len(history) == before:
                # A clipped simplex may revisit only cached points. Restart its
                # worst vertex inside the same box without any oracle input.
                for i in range(1, 18):
                    trial = ask(bounds[:, 0] + span * (np.array([3, 5, 7])*i % 19)/19)
                    if len(history) > before:
                        vertices[-1] = trial
                        break
    except Done:
        pass
    return [(key, value) for key, (value, _, _) in history.items()]


def paired(scene, arms, score):
    """Score the common observed windows once per setting, budget per arm.

    All optimization finishes before the evaluator computes any truth metric.
    """
    scene = scene.center()
    arms = tuple(arms)
    cache = {}

    def acquire(settings):
        if settings not in cache:
            d = observe(scene, settings)
            # Image-only reward comparison. Normalize the rate metadata here
            # so a scorer cannot read an optimized control from the header.
            try:
                rewards = score({**d, "line_hz": NOMINAL[1]})
            except NonfiniteObservation:
                rewards = None
            if rewards is None:
                rewards = dict.fromkeys(arms)
            cache[settings] = (rewards, d["f"], d["b"])
        return cache[settings][0]

    histories = {arm: nelder_mead(lambda point: acquire(point)[arm]) for arm in arms}
    truth = line_level_poly(scene.surface)
    rms = float(np.sqrt(np.mean(truth**2)))
    results = {}
    for arm, log in histories.items():
        i = max(range(len(log)), key=lambda j: log[j][1])
        key, best = log[i]
        frames = [line_level_poly(a) if np.isfinite(a).all() else np.nan
                  for point, _ in log for a in cache[point][1:]]
        with np.errstate(over="ignore", invalid="ignore"):
            levels = [float(np.sqrt(np.mean(a*a))) for a in frames]
            excursion = max(levels) / rms if np.isfinite(levels).all() else np.nan
            nrmse = float(np.sqrt(np.mean((frames[2*i]-truth)**2))) / rms
            initial = float(np.sqrt(np.mean((frames[0]-truth)**2))) / rms
        bad = any(not np.isfinite(v) for _, v in log) or not np.isfinite(excursion)
        def finite(x):
            return x if np.isfinite(x) else None

        bad = bool(bad or not np.isfinite(nrmse) or not np.isfinite(initial))
        results[arm] = dict(settings=key, selected=i, reward=finite(best),
                            nrmse=None if bad else nrmse, initial=finite(initial), failed=bad,
                            peak_rms_ratio=finite(excursion), blowup=bool(bad or excursion > 3.),
                            acquisitions=len(log), trace=[(k, finite(v)) for k, v in log])
    return results


def comparison(episodes, candidate):
    """Frozen joint criterion. Keep every invalid episode in the denominator."""
    if len(episodes) != 50:
        raise ValueError("need 50 paired episodes")
    wins = dict.fromkeys(REFERENCES, 0)
    ties = dict.fromkeys(REFERENCES, 0)
    joint = blowups = 0
    for episode in episodes:
        trial = episode[candidate]
        blowups += int(trial["blowup"] is not False)
        better = []
        for name in REFERENCES:
            ref = episode[name]
            valid = trial["failed"] is False and ref["failed"] is False
            win = valid and trial["nrmse"] < ref["nrmse"]
            wins[name] += int(win)
            ties[name] += int(valid and trial["nrmse"] == ref["nrmse"])
            better.append(win)
        joint += int(all(better[:4]))
    return dict(wins=wins, ties=ties, losses={k: 50-wins[k]-ties[k] for k in REFERENCES},
                joint=joint, blowups=blowups, passed=joint >= 40 and blowups == 0)
