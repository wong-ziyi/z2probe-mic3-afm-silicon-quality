# SPDX-License-Identifier: MIT
"""Public replay and real-mode checks, using generated buffers only."""
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import h5py
import numpy as np
import pytest

from test_nhf_1_12_io import _write_synthetic_nhf

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT/"scripts/evaluate_afm_quality.py"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.syspath_prepend(str(CLI.parent))
    import evaluate_afm_quality
    return evaluate_afm_quality


def sample():
    rng = np.random.default_rng(112)
    f = rng.normal(0., .15, (64, 64))
    return dict(f=f, b=f+rng.normal(0., .01, f.shape), line_hz=2., pixel_nm=2.,
                session="morning", item_name="spot", scanner_offset_x_m=0., scanner_offset_y_m=1.e-6)


def invoke(out, *args):
    subprocess.run([sys.executable, str(CLI), "--out", str(out), *args],
                   cwd=out.parent, check=True, timeout=60, capture_output=True)
    return json.loads((out/"results.json").read_bytes())["scans"]


def test_plain_replay_and_parallel_agree(tmp_path):
    out = tmp_path/"replay"
    rows = invoke(out)
    assert (out/"afm_quality_overview.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    summary = json.loads((out/"summary.json").read_bytes())
    assert summary["n_scans"] == len(rows) == 4 and summary["synthetic"] is True
    ref, noisy, blunt, echo = rows
    assert ref["quality_score"] > max(noisy["quality_score"], blunt["quality_score"])
    assert noisy["noise_nm"] > ref["noise_nm"]
    assert echo["echo_z"] > ref["echo_z"]
    assert noisy["baselines"]["raw_sq"] > ref["baselines"]["raw_sq"]
    assert all(r["quality_score"] == r["opt_reward"] and len(r["baselines"]) == 5 for r in rows)
    assert rows == invoke(out, "--mode", "replay", "--workers", "2")


def test_spawn_fallback(app, monkeypatch):
    monkeypatch.setattr(app.mp, "get_all_start_methods", lambda: ["spawn"])
    assert app.process_context().get_start_method() == "spawn"


def test_sequence_is_bit_invariant_to_corrupting_future_files(tmp_path, app):
    paths = [tmp_path/f"scan{i}.npz" for i in range(1, 4)]
    for p in paths:
        np.savez_compressed(p, **sample())
    full = invoke(tmp_path/"full", "--mode", "sequence", "--input", *paths)
    assert full[1]["repeat"]["matched"] and full[1]["repeat"]["visit"] == 2
    assert full[1]["repeat"]["delta_vs_prior_median"] == 0.
    data = sample()
    data["f"] += np.random.default_rng(43).normal(size=(64, 64))
    np.savez(paths[-1], **data)
    changed = app.evaluate("sequence", paths)
    assert changed[2] != full[2]
    paths[-1].write_bytes(b"incomplete archive")
    cut = invoke(tmp_path/"cut", "--mode", "sequence", "--input", *paths, "--prefix", "2")
    serialized = lambda x: json.dumps(x, sort_keys=True, allow_nan=False).encode()
    assert serialized(full[:2]) == serialized(changed[:2]) == serialized(cut)
    for bad in (0, 4, True):
        with pytest.raises(ValueError):
            app.input_files(paths, bad)


def test_sequence_matches_hdf5_item_and_offsets_only_within_session(app, tmp_path):
    paths = [tmp_path/f"sample_{spot}_{i}.nhf" for i, spot in enumerate("ABBBB", 1)]
    for i, p in enumerate(paths):
        _write_synthetic_nhf(p, ny=64, nx=64, item_name="B" if i == 2 else "A")
    with h5py.File(paths[3], "r+") as h:
        h["group_0000"].attrs["scanner_offset_x"] = 99.e-6
    with h5py.File(paths[4], "r+") as h:
        h["group_0000"].attrs["created"] = "2025-11-08T15:18:23Z"
    rows = app.evaluate("sequence", [tmp_path])
    assert [r["repeat"]["matched"] for r in rows] == [False, True, False, False, False]
    assert rows[1]["item_name"] == "A" and rows[1]["filename_mismatch"] is True
    assert rows[1]["has_error"] and not rows[1]["has_baseline"]
    assert all("repeat" not in row for row in app.evaluate("real", paths[:2]))


@pytest.mark.parametrize("entry,value", [
    ("f", np.ones((31, 64))), ("b", np.ones((64, 63))), ("f", np.ones((64, 64), complex)),
    ("f", np.full((64, 64), np.inf)), ("pixel_nm", np.nan), ("pixel_nm", -1.),
    ("line_hz", True), ("line_hz", [1.]), ("wave", np.ones((10, 2))),
    ("error", np.full((64, 64), np.nan)), ("item_name", np.array({}, dtype=object)),
    ("forward_nm", np.zeros((64, 64))), ("extra", "invalid"),
])
def test_bad_npz(app, tmp_path, entry, value):
    p = tmp_path/"input.npz"
    np.savez(p, **{**sample(), entry: value})
    with pytest.raises(ValueError):
        app.load_scan(p)


def test_missing_scale_and_implicit_spot_metadata(app, tmp_path):
    p = tmp_path/"input.npz"
    data = sample()
    del data["pixel_nm"]
    np.savez(p, **data)
    with pytest.raises(ValueError):
        app.load_scan(p)
    np.savez(p, forward_nm=data["f"], backward_nm=data["b"], pixel_nm=2., line_hz=2.)
    assert app.evaluate("real", [p])[0]["has_error"] is False
    with pytest.raises(ValueError, match="sequence mode"):
        app.evaluate("sequence", [p])


def test_zip_header_limits_before_array_allocation(app, tmp_path, monkeypatch):
    p = tmp_path/"fake.npz"
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(buffer, dict(descr="<f8", fortran_order=False, shape=(64, 64)))
    with ZipFile(p, "w") as archive:
        archive.writestr("f.npy", buffer.getvalue())
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("allocation before length check"))
    with pytest.raises(ValueError, match="length"):
        app.load_scan(p)


@pytest.mark.parametrize("kind", ["soft", "external", "units", "shape", "missing", "hard"])
def test_bad_nhf_is_rejected_before_scoring(app, tmp_path, kind):
    p = tmp_path/"sample.nhf"
    _write_synthetic_nhf(p, ny=64, nx=64)
    with h5py.File(p, "r+") as h:
        front = h["group_0000/subgroup_0000"]
        if kind == "soft":
            h["alias"] = h5py.SoftLink("/group_0000")
        elif kind == "external":
            h["alias"] = h5py.ExternalLink("absent.nhf", "/")
        elif kind == "hard":
            h["alias"] = h["group_0000"]
        elif kind == "units":
            front["dataset_0018"].attrs["signal_calibration_unit"] = "V"
        elif kind == "shape":
            front.attrs["rect_axis_size"] = [64, 65]
        else:
            del front["dataset_0018"]
    with pytest.raises(ValueError):
        app.load_scan(p)


def test_quarantine_and_indirect_paths_rejected_before_loader(app, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "_nhf", lambda p: pytest.fail("unexpected loader call"))
    protected = tmp_path/"sealed_heldout"/"file.nhf"
    indirect = tmp_path/"alias.nhf"
    indirect.symlink_to(protected)
    for p in (protected, indirect):
        with pytest.raises(PermissionError):
            app.load_scan(p)


def test_output_never_replaces_an_unrelated_result(app, tmp_path):
    entry = tmp_path/"results.json"
    entry.write_bytes(b"old")
    row = dict(quality_score=.5, noise_nm=0., lag_nm=0., noisy=False, tip_status="sharp",
               filename_mismatch=False)
    with pytest.raises(ValueError):
        app.write(tmp_path, "real", [row])
    with pytest.raises(ValueError):
        app.write(tmp_path, "real", [row], overwrite=True)
    assert entry.read_bytes() == b"old"


def test_real_mode_overwrite_guard_and_flag(tmp_path):
    p = tmp_path/"single.npz"
    np.savez(p, **sample())
    out = tmp_path/"real_out"
    first = invoke(out, "--mode", "real", "--input", str(p))
    assert len(first) == 1 and first[0]["scan_index"] == 1
    res = subprocess.run([sys.executable, str(CLI), "--mode", "real", "--input", str(p), "--out", str(out)],
                         cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode != 0 and "--overwrite" in res.stderr
    second = invoke(out, "--mode", "real", "--input", str(p), "--overwrite")
    assert second == first


def test_directory_rejects_empty_mixed_and_duplicate_nhf_index(app, tmp_path):
    empty = tmp_path/"empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no .nhf or .npz"):
        app.input_files([empty])

    mixed = tmp_path/"mixed"
    mixed.mkdir()
    np.savez(mixed/"a.npz", **sample())
    _write_synthetic_nhf(mixed/"probe_A_1.nhf", ny=64, nx=64)
    with pytest.raises(ValueError, match="mixes .nhf and .npz"):
        app.input_files([mixed])

    dup = tmp_path/"dup"
    dup.mkdir()
    _write_synthetic_nhf(dup/"probe_A_1.nhf", ny=64, nx=64)
    _write_synthetic_nhf(dup/"probe_B_1.nhf", ny=64, nx=64)
    with pytest.raises(ValueError, match="duplicate scan index"):
        app.input_files([dup])


def test_sequence_rejects_backward_date_transition_and_mixed_tz(app, tmp_path):
    p1 = tmp_path/"probe_A_1.nhf"
    p2 = tmp_path/"probe_A_2.nhf"
    _write_synthetic_nhf(p1, ny=64, nx=64, item_name="A")
    _write_synthetic_nhf(p2, ny=64, nx=64, item_name="A")
    with h5py.File(p1, "r+") as h:
        h["group_0000"].attrs["created"] = "2025-11-08T15:18:23Z"
    with h5py.File(p2, "r+") as h:
        h["group_0000"].attrs["created"] = "2025-11-07T15:18:23Z"
    with pytest.raises(ValueError, match="chronological order"):
        app.evaluate("sequence", [p1, p2])

    with h5py.File(p2, "r+") as h:
        h["group_0000"].attrs["created"] = "2025-11-08T16:18:23"
    with pytest.raises(ValueError, match="timezone"):
        app.evaluate("sequence", [p1, p2])


def test_sequence_allows_distinct_probes_with_reversed_dates_in_directory(app, tmp_path):
    """Multi-probe directory with shared probe UUID and earlier date on later alphabetical probe (Clara 11-14, Diana 11-12)."""
    p_c1 = tmp_path/"Clara_A_1.nhf"
    p_c2 = tmp_path/"Clara_A_2.nhf"
    p_d1 = tmp_path/"Diana_A_1.nhf"
    for p, ts in ((p_c1, "2025-11-14T10:00:00Z"), (p_c2, "2025-11-14T10:05:00Z"), (p_d1, "2025-11-12T09:00:00Z")):
        _write_synthetic_nhf(p, ny=64, nx=64, item_name="A")
        with h5py.File(p, "r+") as h:
            h["group_0000"].attrs["created"] = ts
    rows = app.evaluate("sequence", [tmp_path])
    assert [r["case_id"] for r in rows] == ["Clara_A_1.nhf", "Clara_A_2.nhf", "Diana_A_1.nhf"]
    assert [r["repeat"]["matched"] for r in rows] == [False, True, False]

    # Non-pattern filenames (e.g. visit01.nhf, visit02.nhf) must still enforce chronological order
    v1, v2 = tmp_path/"visit01.nhf", tmp_path/"visit02.nhf"
    for p, ts in ((v1, "2025-11-14T10:00:00Z"), (v2, "2025-11-12T09:00:00Z")):
        _write_synthetic_nhf(p, ny=64, nx=64, item_name="A")
        with h5py.File(p, "r+") as h:
            h["group_0000"].attrs["created"] = ts
    with pytest.raises(ValueError, match="chronological order"):
        app.evaluate("sequence", [v1, v2])


def test_odd_rectangular_grid_and_duplicate_basenames_in_explicit_list(app, tmp_path):
    rng = np.random.default_rng(77)
    f = rng.normal(0., .15, (63, 65))
    d1, d2 = tmp_path/"run1", tmp_path/"run2"
    d1.mkdir()
    d2.mkdir()
    p1, p2 = d1/"scan.npz", d2/"scan.npz"
    for p in (p1, p2):
        np.savez(p, f=f, b=f+rng.normal(0., .01, f.shape), pixel_nm=2., line_hz=2.)
    rows = app.evaluate("real", [p1, p2])
    assert [r["scan_index"] for r in rows] == [1, 2]
    assert rows[0]["shape"] == [63, 65] and np.isfinite(rows[0]["quality_score"])
