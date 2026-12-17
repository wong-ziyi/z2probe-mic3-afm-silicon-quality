# SPDX-License-Identifier: MIT
"""Unregistered reference rewards. Input and spatial output lengths are nm."""
import numpy as np
from scipy import ndimage


def level(a):
    x = np.linspace(-1., 1., a.shape[1])
    q, _ = np.linalg.qr(np.column_stack((np.ones_like(x), x)))
    return a - (a @ q) @ q.T


def high_slope(a):
    """Raw 1D row PSD, OLS in log space from half Nyquist through Nyquist."""
    f = np.fft.rfftfreq(a.shape[1])
    use = f >= 0.25
    x = np.log(f[use])
    x -= x.mean()
    p = np.mean(abs(np.fft.rfft(a, axis=1)) ** 2, axis=0)
    return float(x @ np.log(np.maximum(p[use], 1e-24)) / (x @ x))


def wavelet_icc(a):
    """Haar subband Shannon capacity proxy (bits/pixel).

    Inspired by Pruchnik et al. doi:10.1038/s41598-024-53846-y.
    One white noise floor from finest diagonal MAD. No reference image.
    Count each orthonormal detail coefficient once, omit residual DC band.
    """
    n = a.size
    capacity = 0.
    noise = None
    for _ in range(5):
        h, w = (s - s % 2 for s in a.shape)
        if min(h, w) < 4:
            break
        v = a[:h, :w]
        even, odd = v[:, ::2], v[:, 1::2]
        lo, hi = even + odd, even - odd
        hh = (hi[::2] - hi[1::2]) / 2
        if noise is None:
            noise = max((np.median(abs(hh - np.median(hh))) / 0.67448975)**2, 1e-16)
        for d in (hh, (lo[::2] - lo[1::2]) / 2, (hi[::2] + hi[1::2]) / 2):
            capacity += 0.5 * d.size * np.log2(max(1., np.mean(d*d) / noise))
        a = (lo[::2] + lo[1::2]) / 2
    return float(capacity / n)


def score(d):
    """Larger is preferred throughout. A3 has its sign inverted for maximization."""
    a, b = level(d["f"]), level(d["b"])
    functions = {
        "raw_sq": lambda: float(np.sqrt(np.mean(a*a))),
        "laplacian_sharpness": lambda: float(np.var(ndimage.laplace(a, mode="reflect"))),
        "naive_fb_rms": lambda: -float(np.sqrt(np.mean((a - b)**2))),
        "psd_high_freq_slope": lambda: high_slope(a),
        "wavelet_icc": lambda: wavelet_icc(a),
    }
    result = {}
    for name, fn in functions.items():
        try:
            result[name] = fn()
        except ArithmeticError:
            result[name] = None
    return result
