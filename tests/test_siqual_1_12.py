# SPDX-License-Identifier: MIT
"""Physics, advisory hook and history checks on synthetic arrays only."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from mic_agent import afm_1_12_eval as ev
from mic_agent import afm_1_12_experiment as ex
from mic_agent import afm_1_12_sequence as seq
from mic_agent import afm_1_12_twin as twin
from mic_agent import siqual_1_12 as phys
from mic_agent import siqual_nanosurf_hook as hook
from mic_agent.nhf_1_12_io import line_level_poly


def observation(n=128):
    return twin.observe(twin.development(2002, n))


@pytest.mark.parametrize("width", [127, 128, 500])
def test_qr_consistency(width):
    z = np.random.default_rng(7).normal(size=(32, width))
    np.testing.assert_allclose(phys.level(z), line_level_poly(z), atol=1.e-14)
    np.testing.assert_allclose(phys.level(z+7+np.arange(width)), phys.level(z), atol=1.e-12)


@pytest.mark.parametrize("shift", [-3.3, -1., 0., 2.8, 6.])
def test_subpixel_and_registration_sign(shift):
    image = ndimage.gaussian_filter(np.random.default_rng(4).normal(size=(120, 160)), 1.2)
    other = ndimage.shift(image, (0, -shift), mode="reflect")
    a, b, lag, before, after, _ = phys.register(phys.level(image), phys.level(other))
    assert abs(lag-shift) < .055
    assert a.shape == b.shape == (120, 140)
    assert -1. <= before <= 1. and after > .98 and after >= before-1.e-12


def test_spectral_power_conservation_including_signed_terms():
    rng = np.random.default_rng(51)
    a, b = rng.normal(size=(2, 72, 84))
    x = phys.rings(a, b, 2.)[0]
    y = phys.rings(a, a, 2.)[0]
    z = phys.rings(b, b, 2.)[0]
    np.testing.assert_allclose(np.add(x["noise_nm2"], x["signal_nm2"]),
                               .5*np.add(y["signal_nm2"], z["signal_nm2"]), atol=1.e-14)
    assert min(x["signal_nm2"]) < 0 and min(x["frc"]) < 0
    assert np.allclose(y["frc"], 1.) and not any(y["noise_nm2"])
    assert y["q_frc"] == pytest.approx(np.pi/2)
    assert y["eta_coh"] == pytest.approx(1.)


def test_curvature_upper_proxy_sphere_and_censoring():
    x = np.arange(-10, 11)
    r = 20.
    image = np.tile(np.sqrt(r**2-x**2)-r, (100, 1))
    bound, _ = phys.curvature(image, np.zeros_like(image), 1., 1., 0.)
    assert bound == pytest.approx(r)
    assert phys.curvature(image, np.zeros_like(image), 1., 1., 2.)[0] == 0.
    flat = np.zeros((64, 64))
    assert phys.spectral_tip(flat, flat, 2., 1., 1.) == (0., 0., False, False)


def test_harmonics():
    t = np.arange(300)*2*np.pi/300
    h, ok = phys.harmonics(4*np.sin(t)+.8*np.sin(3*t)+5.)
    assert ok and h == pytest.approx(.2)
    assert phys.harmonics(np.ones(300)) == (0., False)
    assert phys.harmonics(None) == (0., False)


def test_nulls_and_step_before_leveling():
    flat = np.zeros((64, 64))
    q = phys.score({"f": flat, "b": flat, "pixel_nm": 2., "line_hz": 2.})
    assert q["quality_score"] == 0. and q["noisy"] and q["tip_status"] == "monitoring"
    assert not q["radius_available"] and not q["qc_observed"]
    d = observation()
    v = phys.score(d)
    pert = dict(ex.perturbations(d, 4))
    step = phys.score(pert["scar"])
    assert step["max_line_step_nm"] > .85
    assert step["scar_fraction"] > v["scar_fraction"]
    assert step["quality_score"] < v["quality_score"]
    assert abs(phys.score(pert["lag"])["lag_px"]-v["lag_px"]-3.) < .1


def test_echo_uses_both_passes():
    d = observation(256)
    orig = phys.score(d)
    altered = dict(ex.perturbations(d, 12))["echo"]
    score = phys.score(altered)
    assert score["echo_z"] > orig["echo_z"]+5 and score["echo_yx"] == [5, 8]
    assert score["echo_ncc"] > .05
    assert score["tip_status"] == "degraded_double_tip"
    assert phys.score({**d, "f": altered["f"]})["echo_z"] < score["echo_z"]


def test_eligibility_order_and_header_independence():
    ev.audit_policy(Path(phys.__file__).read_text())
    a, b = observation(), observation(112)
    with ev.Scorer(ex.PHYS) as s:
        first = s(a)
        middle = s(b)
        assert [middle, first] == [s(b), s(a)]
        changed = s({**a, "line_hz": 3.})
    for key in ("quality_score", "opt_reward", "tip_status", "lag_px", "noise_nm"):
        assert first[ex.PHYS][key] == changed[ex.PHYS][key]
    assert first[ex.PHYS]["quality_score"] == pytest.approx(phys.score(a)["quality_score"], abs=1.e-12)


def test_hook_reads_si_units_and_handles_time_order():
    d = observation()
    a = phys.score(d)
    for scale in (178., 373.):
        result = hook.evaluate_live_scan(d["f"]*1.e-9, d["b"][:, ::-1]*1.e-9,
                                        d["error"]/scale, d["deflection"]/scale, d["baseline"]/scale,
                                        dict(deflection_sensitivity_nm_per_v=scale, pixel_nm=2.,
                                             line_hz=2., retrace_in_time_order=True, free_wave_v=d["wave"]/scale))
        for name in ("lag_px", "error_nm", "deflection_nm", "baseline_nm", "thd", "opt_reward"):
            assert a[name] == pytest.approx(result[name], abs=1.e-12)
        assert json.loads(json.dumps(result, allow_nan=False))["tip_status"] == a["tip_status"]


@pytest.mark.parametrize("key, value", [("pixel_nm", 0.), ("pixel_nm", True), ("line_hz", np.nan),
                                      ("retrace_in_time_order", "false"), ("free_wave_v", [1.])])
def test_hook_fails_closed(key, value):
    d = observation(64)
    with pytest.raises(ValueError):
        hook.evaluate_live_scan(d["f"], d["b"], None, None, None,
                                {"line_hz": 2., "pixel_nm": 2., key: value})


def test_repeat_ncc_and_prefix_quarantine():
    rng = np.random.default_rng(9)
    a = rng.normal(size=(90, 100))
    b = ndimage.shift(a, (4, -7), order=0, mode="nearest")
    f = seq.Frame("s", "A", (0., 0.), 2., a,
                  dict(q_frc=1., slow_gradient=.2, radius_nm=20., radius_available=True, noise_nm=.05))
    g = replace(f, topo_nm=b, features={**f.features, "radius_nm": 28., "slow_gradient": .16})
    frames = [f, replace(f, item="B"), replace(f, session="t"), replace(f, offset_m=(0., 1.e-7)), g]
    assert all(seq.repeat_at(frames, i) == {"matched": False, "visit": 1} for i in range(1, 5))
    measured = seq.repeat_at(frames, 5)
    assert measured == seq.repeat_at([*frames, object()], 5)
    assert (measured["dy_px"], measured["dx_px"]) == (4, -7) and measured["ncc"] > .99
    assert measured["visit"] == 2 and measured["delta_radius_nm"] == 8.
    assert measured["wear_support"] == "possible_broadening"
