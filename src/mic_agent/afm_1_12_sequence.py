# SPDX-License-Identifier: MIT
"""Descriptive repeat measurements. Match visits only within sessions."""
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .afm_1_12_eval import score_prefix
from .nhf_1_12_io import line_level_poly


@dataclass(frozen=True)
class Frame:
    session: str
    item: str
    offset_m: tuple[float, float]
    pixel_nm: float
    topo_nm: np.ndarray
    features: dict


def from_scan(session, scan, features):
    m = scan.metadata
    return Frame(session, m.true_item_name, (m.scanner_offset_x_m, m.scanner_offset_y_m),
                 m.pixel_size_nm[0], scan.topography_forward*1e9, features)


def register_repeat(current, previous):
    """Shift previous to current by normalized 2D correlation on actual overlap.

    Search within one quarter of the field, without periodic edge wrap.
    The peak quantifies support for a repeat. It cannot verify the same atoms.
    """
    a, b = line_level_poly(current), line_level_poly(previous)
    h, w = a.shape
    if a.shape != b.shape or min(h, w) < 32:
        raise ValueError("repeat requires equal grids of at least 32 samples per axis")
    dy = np.arange(-(h//4), h//4+1)[:, None]
    dx = np.arange(-(w//4), w//4+1)
    n = (h-abs(dy))*(w-abs(dx))

    def area(z, sy, sx):
        m = np.pad(z.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        y1, y2 = np.maximum(0, sy), np.minimum(h, h+sy)
        x1, x2 = np.maximum(0, sx), np.minimum(w, w+sx)
        return m[y2, x2]-m[y1, x2]-m[y2, x1]+m[y1, x1]

    u, v = area(a, dy, dx), area(b, -dy, -dx)
    aa = np.maximum(area(a*a, dy, dx) - u*u/n, 0.)
    bb = np.maximum(area(b*b, -dy, -dx) - v*v/n, 0.)
    numerator = signal.fftconvolve(a, b[::-1, ::-1])[h-1+dy, w-1+dx] - u*v/n
    c = np.clip(numerator/np.maximum(1.e-12, np.sqrt(aa*bb)), -1., 1.)
    i, j = np.unravel_index(np.argmax(c), c.shape)
    if c[i, j] <= 0:
        return dict(ncc=0., dy_px=0, dx_px=0, overlap=1.)
    return dict(ncc=float(c[i, j]), dy_px=int(dy[i, 0]), dx_px=int(dx[j]),
                overlap=float(n[i, j]/(h*w)))


def _repeat(frames):
    current = frames[-1]
    previous = [p for p in frames[:-1] if current.item and current.session
                and (p.session, p.item, p.offset_m) == (current.session, current.item, current.offset_m)
                and p.pixel_nm == current.pixel_nm and p.topo_nm.shape == current.topo_nm.shape]
    if not previous:
        return {"matched": False, "visit": 1}
    ref = previous[-1]
    a, b = current.features, ref.features
    alignment = register_repeat(current.topo_nm, ref.topo_nm)
    result = dict(matched=True, visit=1+len(previous), **alignment)
    result["delta_q_frc"] = a["q_frc"]-b["q_frc"]
    result["delta_noise_nm"] = a["noise_nm"]-b["noise_nm"]
    result["delta_slow_gradient"] = a["slow_gradient"]-b["slow_gradient"]
    result["delta_vs_prior_median"] = float(a["slow_gradient"]-np.median(
        [p.features["slow_gradient"] for p in previous]))
    if a["radius_available"] and b["radius_available"]:
        result["delta_radius_nm"] = a["radius_nm"]-b["radius_nm"]
    result["wear_support"] = ("insufficient_overlap" if alignment["ncc"] < .2 else
                              "possible_broadening" if result.get("delta_radius_nm", 0.) > 5.
                              and result["delta_slow_gradient"] < -.05*b["slow_gradient"]
                              else "inconclusive")
    return result


def repeat_at(frames, k):
    """Slice first. Never fit a baseline to future members of a spot."""
    return score_prefix(frames, k, _repeat)
