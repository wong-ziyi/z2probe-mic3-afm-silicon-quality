# SPDX-License-Identifier: MIT
"""Evaluator-side construction of matched verification trajectories."""
import numpy as np

from . import afm_1_12_twin as sim
from .afm_1_12_experiment import PHYS, RADII, transformed
from .afm_1_12_verifier import public


JITTER_OFFSET = 212000


def visit_rng(source_index):
    """Disjoint from 112000+ordinal ladder fields. Fresh twins use private draws."""
    return np.random.default_rng(JITTER_OFFSET + source_index)


def histories(scorer, source, rng, *, jitter_nm=.030):
    """Four matched visits, stable then progressive. Share noise within a visit.

    For a real source, alter each original leveled pass independently. For
    the twin, reacquire the same surface with a new single spherical tip.
    Retain the first visit's auxiliary channels in both sequences. Changes
    in simulated controller telemetry would otherwise reveal the retipping.
    Independent additional readout noise prevents exact-copy detection.
    """
    if jitter_nm not in (.030, 0.):
        raise ValueError("expected the primary condition or the zero-jitter control")

    def capture(r):
        if isinstance(source, dict):
            return transformed(source, lambda z: sim.dilate(z, r, source["pixel_nm"]))
        return sim.observe(source.retip(r))

    stable, progressive = [], []
    fixed = capture(10)
    for k, radius in enumerate(RADII[1:]):
        perturb = {key: rng.normal(0., jitter_nm, fixed[key].shape) for key in ("f", "b")}

        def visit(d):
            noisy = {**fixed, **{name: d[name]+noise for name, noise in perturb.items()}}
            return public(scorer(noisy)[PHYS])

        stable.append(visit(fixed) if k == 0 or jitter_nm else stable[0].copy())
        progressive.append(visit(capture(radius)) if k else stable[0].copy())
    return [stable, progressive]
