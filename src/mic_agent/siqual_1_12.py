# SPDX-License-Identifier: MIT
"""SiQual-Phys. Inputs: spatially oriented trace and retrace in nm, and optional
deflection-equivalent telemetry. Wavevectors are angular frequencies in rad/nm.
No probe identity, acquisition order, source path, or simulator state.
"""
import numpy as np
from scipy import fft, ndimage

EPS = 1e-15


def level(image):
    x = np.linspace(-1., 1., image.shape[1])
    q, _ = np.linalg.qr(np.column_stack((np.ones_like(x), x)))
    return image - (image @ q) @ q.T


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def correlation(a, b):
    return float(np.clip(np.mean(a*b) / max(EPS, rms(a)*rms(b)), -1., 1.))


def register(a, b):
    """Positive lag shifts the retrace right. Fit a parabola on the NCC peak."""
    n = a.shape[1]
    margin = min(10, n//5)
    sl = slice(margin, -margin)
    fixed = a[:, sl]
    # Cross-power row sum gives circular correlation. A common interior mask
    # removes wrapping from the fit and allows exact energy normalization.
    masked = np.zeros_like(a)
    masked[:, sl] = fixed
    fb = fft.rfft(b, axis=1)
    corr = fft.irfft(np.sum(fft.rfft(masked, axis=1)*fb.conj(), axis=0), n=n)
    shifts = np.arange(-margin, margin+1)
    energy = np.r_[0., np.cumsum((b*b).sum(axis=0))]
    denom = np.maximum(0., energy[n-margin-shifts] - energy[margin-shifts])
    c = corr[shifts] / np.maximum(EPS, np.sqrt(np.sum(fixed*fixed)*denom))
    i = int(np.argmax(c))
    lag = float(shifts[i]) if c[i] > 0 else 0.
    if 0 < i < len(c)-1 and 0 < c[i] < 1.-1.e-12:
        curvature = 2*c[i] - c[i-1] - c[i+1]
        lag += float(np.clip(.5*(c[i+1]-c[i-1])/max(EPS, curvature), -.5, .5))
    phase = np.exp(-2j*np.pi*fft.rfftfreq(n)*lag)
    aligned = fft.irfft(fb*phase, axis=1, n=n)[:, sl]
    return fixed, aligned, lag, float(np.clip(c[margin], -1., 1.)), correlation(fixed, aligned), sl


def rings(a, b, pitch):
    """Hann energy normalization, real signed cross spectrum, half-difference power."""
    h, w = a.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    norm = np.sqrt(np.sum(window**2)*h*w)
    f, g = fft.fft2(a*window)/norm, fft.fft2(b*window)/norm
    radial = np.hypot(fft.fftfreq(h)[:, None], fft.fftfreq(w))
    count = max(8, min(h, w)//4)
    ids = np.floor(radial*2*count).astype(np.int32)
    def bins(power):
        return np.bincount(ids.ravel(), weights=power.ravel(), minlength=count)[:count]
    pf, pb = bins(abs(f)**2), bins(abs(g)**2)
    signal = bins((f*g.conj()).real)
    noise = bins(.5*abs(f-g)**2)
    frc = np.clip(signal / np.maximum(EPS, np.sqrt(pf*pb)), -1., 1.)
    smooth = ndimage.uniform_filter1d(frc, 3, mode="nearest")
    # Row leveling removes DC and part of the innermost shell. Require
    # two consecutive failures outside those sparsely occupied bins.
    stop = np.flatnonzero((np.arange(count-1) >= 2) & (smooth[:-1] < 1/7) & (smooth[1:] < 1/7))
    end = int(stop[0]) if stop.size else count
    eta = float(np.clip(np.maximum(signal[:end], 0).sum()/max(EPS, .5*(pf+pb).sum()), 0., 1.))
    # A smooth taper keeps random threshold crossings out of the reward.
    # Integrate signed cross power before truncating to zero.
    q = (np.arange(count)+.5)*np.pi/(count*pitch)
    slope = float(np.sqrt(max(0., np.sum(signal*q**2/(1+(q*pitch/(.75*np.pi))**8)))))
    # Slow-axis detail restricted to small fast-axis frequencies limits
    # sensitivity to feedback gain. Filter before taking a profile difference.
    ky = 2*np.sin(np.pi*fft.fftfreq(h))[:, None]/pitch
    wx = np.exp(-(fft.fftfreq(w)/.05)**2)
    slow = np.sum((f*g.conj()).real*ky**2*wx) / wx.mean()
    cutoff = end*np.pi/(pitch*count)
    return dict(q_frc=float(cutoff), eta_coh=eta, gradient=slope,
                slow_gradient=float(np.sqrt(max(0., slow))), rings_q=q.tolist(),
                frc=frc.tolist(), signal_nm2=signal.tolist(), noise_nm2=noise.tolist()), radial


def local_frc(a, b):
    """Median and lower decile of 64 px tile FRC over the midband, stride 32."""
    n = min(64, *a.shape)
    stride = n//2
    win = np.outer(np.hanning(n), np.hanning(n))
    def tiles(z):
        v = np.lib.stride_tricks.sliding_window_view(z, (n, n))[::stride, ::stride]
        return fft.fft2(v*win).reshape(-1, n*n)
    x, y = tiles(a), tiles(b)
    freq = np.hypot(fft.fftfreq(n)[:, None], fft.fftfreq(n)).ravel()
    values = []
    for lo in (.06, .12, .18):
        use = (freq >= lo) & (freq < lo+.06)
        u, v = x[:, use], y[:, use]
        den = np.sqrt(np.sum(abs(u)**2, axis=1)*np.sum(abs(v)**2, axis=1))
        values.append(np.real((u*v.conj()).sum(axis=1))/np.maximum(EPS, den))
    tile = np.mean(values, axis=0)
    return float(np.median(tile)), float(np.percentile(tile, 10))


def cepstrum(a, b):
    """Strongest off-center echo supported by both passes, with radial subtraction."""
    h, w = a.shape
    r = min(24, h//3, w//3)
    ys, xs = np.mgrid[0:r+1, -r:r+1]
    distance = np.rint(np.hypot(ys, xs)).astype(int)
    win = np.outer(np.hanning(h), np.hanning(w))
    def evidence(z):
        power = abs(fft.rfft2(z*win))**2
        c = fft.irfft2(np.log(power + max(EPS, 1e-5*power.mean())), s=z.shape)
        values = c[ys, xs]
        background = (np.bincount(distance.ravel(), values.ravel()) /
                      np.maximum(1, np.bincount(distance.ravel())))
        residual = values-background[distance]
        use = (distance >= 5) & (distance <= r) & (ys > 0) & (xs != 0)
        scale = 1.4826*np.median(abs(residual[use]))
        return np.where(use, residual/max(EPS, scale), 0.)
    common = np.minimum(evidence(a), evidence(b))
    idx = np.unravel_index(np.argmax(common), common.shape)
    dy, dx = int(ys[idx]), int(xs[idx])
    # Separate corroboration at the selected displacement. A single pass
    # with a scar can have a strong cepstral peak without repeat support.
    mean = .5*(a+b)*win
    autocorr = fft.irfft2(abs(fft.rfft2(mean))**2, s=mean.shape)
    support = autocorr[dy, dx]/max(EPS, autocorr[0, 0])
    return float(common[idx]), [dy, dx], float(support)


def curvature(mean, radial, pitch, cutoff, noise):
    """Noise-regularized spherical-cap consistency proxy, not an identified tip.

    At a sampled near-apex contact of height z, either flank at distance d
    must lie above z - (R - sqrt(R²-d²)). Allow a two-sigma height margin.
    Use the lower envelope of inferred radii at several separations.
    """
    filtered = fft.ifft2(fft.fft2(mean)*(radial <= pitch*cutoff/(2*np.pi))).real
    bounds = []
    for axis in (0, 1):
        image = filtered if axis == 1 else filtered.T
        radii = []
        for gap in (1, 2, 3, 5):
            center = image[:, gap:-gap]
            drop = center - np.maximum(image[:, :-2*gap], image[:, 2*gap:])
            excess = np.percentile(drop, 99.9) - 2*noise
            if excess > 0:
                radii.append(((pitch*gap)**2+excess**2)/(2*excess))
        bounds.append(float(min(radii)) if radii else 0.)
    usable = [x for x in bounds if x > 0]
    bound = min(usable) if usable else 0.
    asymmetry = max(bounds)/bound if min(bounds) > 0 else 0.
    return bound, asymmetry


def spectral_tip(a, b, pitch, bound, q_frc):
    """1D coherent PSD and cumulative rms curvature. q^-4 is a diagnostic only."""
    n = a.shape[1]
    q = fft.rfftfreq(n)*2*np.pi/pitch
    power = np.mean((fft.rfft(a)*fft.rfft(b).conj()).real, axis=0)/n**2
    power[1:(n+1)//2] *= 2
    cumulative = np.sqrt(np.maximum(0., np.cumsum(power*q**4)))
    cross = np.flatnonzero((q <= q_frc) & (cumulative*bound >= 1.))
    qc = float(q[cross[0]]) if cross.size else 0.
    fit = (power > 0) & (q > .5*q_frc) & (q <= q_frc)
    slope = 0.
    if fit.sum() >= 4:
        x = np.log(q[fit])
        x -= x.mean()
        slope = float(x @ np.log(power[fit])/(x @ x))
    return qc, slope, bool(fit.sum() >= 4 and abs(slope+4.) <= 1.), bool(fit.sum() >= 4)


def harmonics(wave):
    if wave is None:
        return 0., False
    power = abs(fft.rfft(wave - wave.mean()))**2
    peak = int(np.argmax(power[1:])) + 1
    if power[peak] <= EPS or peak*2 >= len(power):
        return 0., False
    return float(np.sqrt(power[2*peak::peak].sum()/power[peak])), True


def positions(d):
    """Position readback only. Remove the affine raster before estimating jitter."""
    present = "x" in d and "y" in d
    jitter = 0.
    if present:
        for k in ("x", "y"):
            jitter += rms(level(d[k]))**2
    return dict(has_xy=present, jitter_xy_nm=float(np.sqrt(jitter)), has_z="z" in d,
                position_z_nm=rms(level(d["z"])) if "z" in d else 0.)


def reward(spec, pitch, profile_noise, lag, scars, r1, error_nm):
    """Coherent slow-axis height change versus unrepeatable profile variance.

    Delay loss saturates for displacements beyond one pixel per pass.
    The 40 pm regularizer discourages high ratios from near-flat scans.
    Weakly registered pairs receive a proportional confidence discount.
    """
    detail = (pitch*spec["slow_gradient"])**2
    delay = .2*detail*(-np.expm1(-(.5*lag)**4))
    # Only a small fraction uses controller input because it is a
    # deflection-equivalent distance with uncertain height conversion.
    motion = .95*delay+.05*(.6*error_nm)**2 if error_nm is not None else delay
    quality = detail/(detail + profile_noise + motion + .04**2) * np.exp(-5*scars)
    return float(quality*min(1., max(0., r1)/.35))


def profile_risk(a, b):
    """Estimate unrepeatable power separately from dispersive tracking.

    Across rows, subtract the finite-sample independent-pair floor from
    squared cross power. Taking the square root and clipping cause bias.
    The signed registered ring split is reported independently.
    """
    h, w = a.shape
    win = np.hanning(w)
    x, y = fft.rfft(a*win), fft.rfft(b*win)
    pf, pb = abs(x)**2, abs(y)**2
    cross = np.mean(x*y.conj(), axis=0)
    magnitude = np.sqrt(np.maximum(0., abs(cross)**2 - pf.mean(0)*pb.mean(0)/h))
    residual = .5*(pf.mean(0) + pb.mean(0)) - magnitude
    # Midpoint with wrapped phase. Downweight low-frequency DC removed by QR.
    displacement = 2*magnitude*(1.-np.cos(.5*np.angle(cross)))
    weights = np.full_like(magnitude, 2.)/(np.sum(win**2)*w)
    weights[0] = 0.
    if w%2 == 0:
        weights[-1] *= .5
    return float(residual @ weights), float(displacement @ weights)


def score(d):
    if min(d["f"].shape) < 32:
        raise ValueError("at least 32 by 32 samples required")
    pitch = d["pixel_nm"]
    f, g = level(d["f"]), level(d["b"])
    a, b, lag, r0, r1, sl = register(f, g)
    diff = a-b
    noise = rms(diff)/np.sqrt(2.)
    sq = np.sqrt(max(0., float(np.mean(a*b))))
    spec, radial = rings(a, b, pitch)
    median, lower = local_frc(a, b)
    echo, offset, support = cepstrum(a, b)
    bound, asym = curvature(.5*(a+b), radial, pitch, spec["q_frc"], noise)
    qc, alpha, rolloff, fitted = spectral_tip(a, b, pitch, bound, spec["q_frc"])
    trace = np.mean(d["f"], axis=1)
    drift = float(np.ptp(trace))
    t = np.arange(len(trace))/d["line_hz"]
    t -= t.mean()
    drift_slope = float((trace-trace.mean()) @ t/(t @ t))
    lines = np.sqrt(np.mean(diff**2, axis=1))
    typical = np.median(lines)
    tolerance = max(6*1.4826*np.median(abs(lines-typical)), .4*typical, 1.e-9)
    # Row leveling erases whole-line jumps. Test the two directions'
    # line offsets before leveling as well as the residual after it.
    offsets = trace - np.mean(d["b"], axis=1)
    spur = offsets - ndimage.median_filter(offsets, size=5, mode="nearest")
    jump = abs(spur) > max(.3, 8*1.4826*np.median(abs(spur)))
    scars = float(np.mean((lines > typical + tolerance) | jump))
    thd, has_wave = harmonics(d.get("wave"))
    telemetry = {key: level(d[key])[:, sl] for key in ("error", "deflection", "baseline") if key in d}
    err = telemetry.get("error", np.zeros_like(a))
    rho = rms(err)/max(.01, sq)
    slope = np.gradient(a, axis=1)
    tracking = [correlation(slope[:, 4:-4], err[:, 4+i:err.shape[1]-4+i]) for i in range(-4, 5)]
    shift = int(np.argmax(np.abs(tracking))) if "error" in d else 4
    profile_noise, displacement = profile_risk(f, g)
    quality = reward(spec, pitch, profile_noise, lag, scars, r1, rms(err) if "error" in d else None)
    double = echo >= 6.
    noisy = noise > .11 or spec["eta_coh"] < .35
    blunt = bound > 50. and not noisy
    tip = "degraded_double_tip" if double else "degraded_blunt" if blunt else (
        "monitoring" if noisy or not bound else "sharp")
    action = ("replace_tip" if double or blunt else "recheck_drift" if drift > 30 else
              "retune_pid" if noisy else "slow_scan" if abs(lag) > 4 else "accept")
    return dict(quality_score=quality, opt_reward=quality, tip_status=tip,
                recommended_action=action, noisy=bool(noisy), lag_px=lag, lag_nm=lag*pitch,
                r_before=r0, r_after=r1, noise_nm=float(noise), coherent_sq_nm=float(sq),
                dispersion_nm2=displacement, profile_noise_nm2=profile_noise,
                local_frc_median=median, local_frc_p10=lower, scar_fraction=scars,
                drift_nm=drift, drift_nm_s=drift*d["line_hz"]/len(trace),
                signed_slope_nm_s=drift_slope, max_line_step_nm=float(np.max(abs(spur))),
                overlap=float(a.shape[1]/f.shape[1]), error_nm=rms(err), rho_pid=float(rho),
                tracking_corr=tracking[shift], tracking_shift_nm=(shift-4)*pitch,
                deflection_nm=rms(telemetry["deflection"]) if "deflection" in telemetry else 0.,
                baseline_nm=rms(telemetry["baseline"]) if "baseline" in telemetry else 0.,
                has_deflection="deflection" in d, has_baseline="baseline" in d,
                thd=thd, has_wave=has_wave, has_error="error" in d, radius_nm=bound,
                radius_available=bound > 0., curvature_asymmetry=asym, q_c=qc,
                qc_observed=qc > 0., high_slope=alpha, slope_available=fitted, q4_rolloff=rolloff,
                echo_z=echo, echo_yx=offset, echo_ncc=support, **positions(d), **spec)
