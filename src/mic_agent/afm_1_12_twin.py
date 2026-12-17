# SPDX-License-Identifier: MIT
"""SiQual-Sim. Evaluator only, lengths in nm and pixel pitch fixed at 2 nm.

A controlled surrogate, not Nanosurf firmware. Regime centroids from header
metadata. The same realized disturbances are reused across competing settings.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import lfilter

from .afm_1_12_eval import public_seed

# deflection sensitivity (nm/V), Sum (V), CleanDrive (mW), lift (nm), excitation (mV)
REGIMES = ((373.47, 8.47, .55, 12., 20.65), (288.21, 7.41, .55, 13.5, 20.65),
           (201.92, 10.63, .75, 14., 28.15), (178.37, 18.20, .55, 16.5, 20.65))
NOMINAL = (1., 2., 1.)  # relative integrator gain, line rate (Hz), relative setpoint
BOUNDS = ((.4, 1.65), (1., 4.), (.65, 1.4))


def _standard(a):
    return (a - a.mean()) / a.std()


@lru_cache(8)
def _frequency(n):
    return np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n))


def self_affine(rng, n, hurst, rms, knee):
    """Isotropic PSD proportional to (q^2 + q0^2)^(-1-H), q in cycles/pixel."""
    amplitude = (_frequency(n)**2 + knee**2)**(-.5*(1 + hurst))
    field = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * amplitude, s=(n, n))
    return rms * _standard(field)


def dilate(a, radius, pitch=2.):
    """Exact sampled spherical cap with reflected boundaries.

    No point with cap drop greater than the entire vertical range can win.
    Use this geometric bound to trim the footprint without approximating it.
    """
    if not np.isfinite(radius) or radius < 0 or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("invalid tip geometry")
    if radius == 0:
        return a.copy()
    drop = min(float(np.ptp(a)), radius)
    r = int(np.ceil(np.sqrt(drop*(2*radius - drop)) / pitch))
    y, x = np.ogrid[-r:r+1, -r:r+1]
    d2 = (x*x + y*y)*pitch**2
    inside = d2 <= radius**2
    cap = np.sqrt(np.maximum(0, radius**2 - d2)) - radius
    return ndi.grey_dilation(a, footprint=inside & (cap >= -drop), structure=cap, mode="reflect")


def ghost(a, dy=5, dx=8, dz=.02):
    """Second apex at a fixed lateral displacement and a positive height deficit."""
    return np.maximum(a, ndi.shift(a, (dy, dx), order=0, mode="reflect") - dz)


def _disturbance(rng, n):
    """White and 1/f row power, band-limited by the readout."""
    f = np.maximum(np.fft.rfftfreq(n), 1/n)
    pink = np.fft.irfft(np.fft.rfft(rng.standard_normal((n, n))) / np.sqrt(f), n=n)
    white = rng.standard_normal((n, n))
    return _standard(ndi.gaussian_filter1d(white + .45*_standard(pink), .78, axis=1))


@dataclass(frozen=True)
class Scene:
    surface: np.ndarray
    contact: np.ndarray
    disturbances: tuple[np.ndarray, np.ndarray]
    sensors: tuple[np.ndarray, ...]
    drift: np.ndarray
    scars: np.ndarray
    regime: int
    hurst: float
    radius: float
    noise: float
    double: bool
    bandwidth: float
    offset: tuple[int, int, float]

    def retip(self, radius, double=False):
        contact = dilate(self.surface, radius)
        if double:
            contact = ghost(contact, *self.offset)
        return replace(self, contact=contact, radius=radius, double=double)

    def center(self, width=128):
        n = len(self.surface)
        if not 8 <= width <= n:
            raise ValueError("window width")
        start = (n-width)//2
        sl = slice(start, start+width)
        return replace(self, surface=self.surface[sl, sl], contact=self.contact[sl, sl],
                       drift=self.drift[sl], scars=self.scars[sl, sl],
                       sensors=tuple(a[sl, sl] for a in self.sensors),
                       disturbances=tuple(a[sl, sl] for a in self.disturbances))


def from_stream(rng, n=500):
    """For the evaluator's existing random stream. No public numeric seed here."""
    if not isinstance(rng, np.random.Generator) or type(n) is not int or n < 32:
        raise TypeError("expected Generator and square width >= 32")
    h = rng.uniform(.6, .85)
    surface = self_affine(rng, n, h, .14 + .12*rng.random()**.37, rng.uniform(.101, .143))
    regime = int(rng.integers(len(REGIMES)))
    radius = rng.uniform(8., 45.)
    double = bool(rng.random() < .25)
    offset = (int(rng.integers(3, 10)), int(rng.integers(6, 16)), rng.uniform(.005, .055))
    t = np.linspace(0., 1., n)[:, None]
    drift = rng.choice([-1, 1])*70.*rng.random()**2*np.exp(-t/rng.uniform(.12, .48))
    scars = np.zeros_like(surface)
    for _ in range(rng.poisson(1.2)):
        i, j = rng.integers(n, size=2)
        scars[i, j:] = rng.uniform(-.7, .7)
    errors = (_disturbance(rng, n), _disturbance(rng, n))
    sensors = tuple(_disturbance(rng, n) for _ in range(3))
    scene = Scene(surface, surface, errors, sensors, drift, scars, regime, h, radius,
                  rng.uniform(.043, .072), double, rng.uniform(.90, 1.17), offset)
    return scene.retip(radius, double)


def development(index, n=500):
    return from_stream(np.random.default_rng(public_seed(index)), n)


def feedback(z, ki, kp, backward=False):
    """Causal row PI. u[t+1] = u[t] + ki*e[t] + kp*(e[t]-e[t-1]).

    e[t] = z[t]-u[t]. Warm up on reflected overscan. Return both passes
    in the same spatial order. No wrap-around between lines.
    """
    if not (ki > 0 and kp >= 0 and ki + 2*kp < 2):
        raise ValueError("unstable PI setting")
    if backward:
        z = z[:, ::-1]
    pad = max(16, round(.10*z.shape[1]))
    extended = np.pad(z, ((0, 0), (pad, 0)), mode="reflect")
    base = extended[:, :1]
    out = lfilter([0., ki+kp, -kp], [1., ki+kp-1., -kp], extended-base, axis=1)[:, pad:] + base
    return out[:, ::-1] if backward else out


def operating_point(scene, settings=NOMINAL):
    """Effective per-sample gains and realized single-pass disturbance scale."""
    if len(settings) != 3 or not all(lo <= v <= hi for v, (lo, hi) in zip(settings, BOUNDS)):
        raise ValueError("outside operating range")
    gain, rate, setpoint = settings
    _, total, power, _, _ = REGIMES[scene.regime]
    drive = scene.bandwidth*gain*(2./rate)*(1 + .24*(setpoint-1))
    ki = min(.68*drive, 1.65)
    kp = .03*min(2., drive)
    # The image path is bandwidth limited. Detector noise rises near the
    # gain limit and at a non-optimal operating point.
    optical = (8.4/total)**.20 * (power/.55)**.18
    sigma = scene.noise*optical*(.68 + .32*rate/2 + 2*(setpoint-1)**2
                                  + 1.25*max(0., drive-1.18)**2)
    return ki, kp, sigma


def observe(scene, settings=NOMINAL):
    """Return a fresh observation dictionary only. Never expose the Scene to a scorer."""
    ki, kp, sigma = operating_point(scene, settings)
    sens, _, _, lift, excitation = REGIMES[scene.regime]
    h = ndi.gaussian_filter1d(scene.contact, .78, axis=1)
    u = feedback(h, ki, kp)
    v = feedback(h, ki, kp, True)
    a, b = scene.disturbances
    f = u + sigma*a + scene.drift + scene.scars
    retrace = v + sigma*b + scene.drift
    # Generate native voltages first, then apply the same length conversion
    # as for real headers. No telemetry equals the undilated height or noise.
    e, d, base = scene.sensors
    error_v = (1.94*(h-u) + .095*e + .025*a) / sens
    defl_v = (.42*(h-u) + .048*d + .032*e + .08*scene.scars) / sens
    baseline_v = (.023*base + .016*d + .001*scene.drift) / sens
    t = np.arange(300)*2*np.pi/300
    wave_v = excitation*1e-3*(np.sin(t) + (.012 + .01*(lift-12))*np.sin(2*t))
    return dict(f=f, b=retrace, error=error_v*sens, deflection=defl_v*sens,
                baseline=baseline_v*sens, wave=wave_v*sens, line_hz=float(settings[1]), pixel_nm=2.)
