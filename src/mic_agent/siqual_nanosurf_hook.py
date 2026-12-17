# SPDX-License-Identifier: MIT
"""Array callback for a nanosurf 2.0.7 acquisition loop.

Call evaluate_live_scan once a complete trace/retrace pair has arrived.
The caller owns the Studio connection, scan settings and all decisions
about whether to act. No GUI, instrument connection or control writes here.
"""
from collections.abc import Mapping
import json

import numpy as np

from .siqual_1_12 import score


def _positive(meta, key):
    value = meta[key]
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (float, int, np.floating, np.integer))
            or not 0 < value < np.inf):
        raise ValueError("invalid positive scalar " + key)
    return float(value)


def _channel(raw, shape, factor):
    a = np.asarray(raw)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("invalid shape, type or nonfinite measurement")
    with np.errstate(over="raise", invalid="raise"):
        return a.astype(np.float64, copy=False)*factor


def evaluate_live_scan(fwd_topo, bwd_topo, z_err, defl, baseline, meta):
    """Return advisory JSON-compatible quality, reward, diagnostics and action.

    Heights are in metres, forward auxiliary channels in volts or None.
    meta supplies pixel_nm (square pixels), line_hz and, when passing any
    voltage data, deflection_sensitivity_nm_per_v. Optionally pass free_wave_v
    (1D), position_x_m, position_y_m and position_z_m. Retrace is in *spatial*
    order by default. Set retrace_in_time_order=True only for unreversed rows.
    No scan identity, filename or other metadata enters the scoring function.

    Example for a script with two calibrated image buffers and no telemetry:

        result = evaluate_live_scan(trace_m, retrace_m, None, None, None,
                                    {"pixel_nm": 2., "line_hz": 2.})
        reward = result["opt_reward"]
    """
    if not isinstance(meta, Mapping):
        raise TypeError("metadata must be a mapping")
    shape = np.shape(fwd_topo)
    if len(shape) != 2 or min(shape) < 32 or max(shape) > 2048:
        raise ValueError("expected rasters with 32 through 2048 samples per axis")
    reverse = meta.get("retrace_in_time_order", False)
    if type(reverse) is not bool:
        raise ValueError("explicit boolean required for retrace direction")
    obs = dict(f=_channel(fwd_topo, shape, 1e9), b=_channel(bwd_topo, shape, 1e9),
               pixel_nm=_positive(meta, "pixel_nm"), line_hz=_positive(meta, "line_hz"))
    if reverse:
        obs["b"] = obs["b"][:, ::-1].copy()
    for key, raw in (("error", z_err), ("deflection", defl), ("baseline", baseline),
                     ("wave", meta.get("free_wave_v"))):
        if raw is None:
            continue
        target = shape
        if key == "wave":
            target = np.shape(raw)
            if len(target) != 1 or not 8 <= target[0] <= 65536:
                raise ValueError("expected a one-dimensional reference wave")
        obs[key] = _channel(raw, target, _positive(meta, "deflection_sensitivity_nm_per_v"))
    for axis in "xyz":
        name = "position_" + axis + "_m"
        if name in meta:
            obs[axis] = _channel(meta[name], shape, 1e9)
            if axis != "z":
                obs[axis] -= obs[axis].mean()
    with np.errstate(invalid="raise", over="raise", divide="raise"):
        result = score(obs)
    json.dumps(result, allow_nan=False)
    return result
