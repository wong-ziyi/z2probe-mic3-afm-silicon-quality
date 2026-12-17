# SPDX-License-Identifier: MIT
"""Unit and parity tests for the clean-room Nanosurf `.nhf` reader (`nhf_1_12_io`)."""

from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mic_agent.nhf_1_12_io import (  # noqa: E402
    calibrate_nhf_array,
    is_sealed_heldout_path,
    line_level_poly,
    load_nhf_scan,
    parse_filename_fields,
    read_nhf_metadata,
)

_DEV_SAMPLE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "challenges_2026"
    / "1.12"
    / "raw"
    / "dev"
    / "Albert_A_1.nhf"
)


def _write_synthetic_nhf(
    path: Path,
    *,
    ny: int = 8,
    nx: int = 8,
    item_name: str = "A",
    inject_nan_topo: bool = False,
    inject_fillvalue_pid: bool = False,
) -> dict[str, np.ndarray]:
    """Create a minimal Nanosurf Studio v2.6 `.nhf` HDF5 file for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    z_max_m = 5.0e-6
    z_min_m = -5.0e-6
    raw_max = float(np.iinfo(np.int32).max)
    # Exact integer counts inside valid [-raw_max, +raw_max] range
    pid_counts_fwd = rng.integers(-500_000, 500_000, size=(ny, nx), dtype=np.int32)
    pid_counts_bwd = rng.integers(-500_000, 500_000, size=(ny, nx), dtype=np.int32)
    if inject_fillvalue_pid:
        pid_counts_fwd[0, 0] = np.iinfo(np.int32).min

    topo_fwd = pid_counts_fwd.astype(np.float64) * (z_max_m / raw_max)
    topo_bwd = pid_counts_bwd.astype(np.float64) * (z_max_m / raw_max)
    if inject_nan_topo:
        topo_fwd[1, 1] = np.nan

    err_counts = rng.integers(-10_000, 10_000, size=(ny, nx), dtype=np.int32)
    defl_counts = rng.integers(-20_000, 20_000, size=(ny, nx), dtype=np.int32)
    pos_x = np.broadcast_to(
        np.linspace(-100_000, 100_000, nx, dtype=np.int32), (ny, nx)
    ).copy()
    pos_y = np.broadcast_to(
        np.linspace(-100_000, 100_000, ny, dtype=np.int32)[:, None], (ny, nx)
    ).copy()
    pos_z = pid_counts_fwd.copy()
    free_wave_counts = rng.integers(-5_000, 5_000, size=(16,), dtype=np.int16)

    with h5py.File(path, "w") as handle:
        handle.attrs["created"] = "2025-11-07T15:18:23.115Z"
        handle.attrs["modified"] = "2025-11-07T15:18:23.115Z"
        handle.attrs["nsf_file_version_major"] = np.uint32(2)
        handle.attrs["nsf_file_version_minor"] = np.uint32(6)

        g0 = handle.create_group("group_0000")
        g0.attrs["created"] = "2025-11-07T15:18:23.113Z"
        g0.attrs["group_type"] = "image_line_based"
        g0.attrs["group_uuid"] = "11111111-1111-1111-1111-111111111111"
        g0.attrs["item_name"] = item_name
        g0.attrs["item_uuid"] = "22222222-2222-2222-2222-222222222222"
        g0.attrs["measurement_name"] = "Image 1"
        g0.attrs["measurement_mode"] = "wavemode"
        g0.attrs["rect_axis_range"] = np.array([1.0e-6, 1.0e-6], dtype=np.float64)
        g0.attrs["rect_rotation"] = np.float64(45.0)
        g0.attrs["scanner_offset_x"] = np.float64(2.0e-6)
        g0.attrs["scanner_offset_y"] = np.float64(3.0e-6)
        g0.attrs["scan_line_rate"] = np.float64(2.0)
        g0.attrs["scan_direction"] = "up"
        g0.attrs["spm_probe_uuid"] = "33333333-3333-3333-3333-333333333333"
        g0.attrs["spm_probe_model_name"] = "WM0.3PTD"
        g0.attrs["spm_probe_calibration_spring_constant"] = np.float64(0.35)
        g0.attrs["spm_probe_calibration_deflection_sensitivity"] = np.float64(3.7e-7)
        g0.attrs["spm_probe_calibration_q_factor"] = np.float64(60.0)
        g0.attrs["spm_probe_calibration_resonance_frequency"] = np.float64(350000.0)
        g0.attrs["wavemode_frequency"] = np.float64(10000.0)
        g0.attrs["wavemode_amplitude_value"] = np.float64(0.03)
        g0.attrs["wavemode_excitation_amplitude_value"] = np.float64(0.02)
        g0.attrs["wavemode_lift_height"] = np.float64(1.2e-8)
        g0.attrs["laser_cleandrive_power"] = np.float64(5.5e-4)
        g0.attrs["photo_detector_sum_signal"] = np.float64(8.5)
        g0.attrs["z_ctrl_setpoint_value"] = np.float64(0.004)
        g0.attrs["z_ctrl_pid_gains"] = np.array([0.0, 21000.0, 0.0], dtype=np.float64)
        g0.attrs["software_name"] = "Nanosurf Studio"
        g0.attrs["software_version"] = "15.13"

        fw_ds = g0.create_dataset(
            "dataset_0000", data=free_wave_counts, fillvalue=np.iinfo(np.int16).min
        )
        fw_ds.attrs["signal_name"] = "WaveMode Free Wave"
        fw_ds.attrs["signal_calibration_min"] = np.float64(-1.0e-6)
        fw_ds.attrs["signal_calibration_max"] = np.float64(1.0e-6)
        fw_ds.attrs["dataset_element_type"] = "int16"

        fwb_ds = g0.create_dataset(
            "dataset_0002", data=np.array([800], dtype=np.int16), fillvalue=np.iinfo(np.int16).min
        )
        fwb_ds.attrs["signal_name"] = "WaveMode Free Wave Baseline"
        fwb_ds.attrs["signal_calibration_min"] = np.float64(-5.0)
        fwb_ds.attrs["signal_calibration_max"] = np.float64(5.0)
        fwb_ds.attrs["dataset_element_type"] = "int16"

        def _populate_segment(seg_key: str, seg_name: str, seg_id: str, pid: np.ndarray, topo: np.ndarray) -> None:
            sg = g0.create_group(seg_key)
            sg.attrs["rect_axis_size"] = np.array([ny, nx], dtype=np.uint64)
            sg.attrs["segment_name"] = seg_name
            sg.attrs["segment_id"] = seg_id

            specs = [
                ("dataset_0000", "Deflection", "in_deflection", "volt (V)", -5.0, 5.0, "int32", defl_counts),
                ("dataset_0002", "Position X", "in_position_x", "meter (m)", -1.0e-4, 1.0e-4, "int32", pos_x),
                ("dataset_0004", "Position Y", "in_position_y", "meter (m)", -1.0e-4, 1.0e-4, "int32", pos_y),
                ("dataset_0006", "Position Z", "in_position_z", "meter (m)", -2.0e-5, 2.0e-5, "int32", pos_z),
                ("dataset_0012", "Z-Controller In", "ctrl_z_in", "volt (V)", -5.0, 5.0, "int32", err_counts),
                ("dataset_0014", "Z-Controller PID Out", "ctrl_z_pid_command", "meter (m)", z_min_m, z_max_m, "int32", pid),
                ("dataset_0018", "Topography", "Topography", "meter (m)", None, None, "double", topo),
            ]
            for dsk, sname, sid, unit, cmin, cmax, etype, arr in specs:
                fv = np.nan if etype == "double" else np.iinfo(np.int32).min
                ds = sg.create_dataset(dsk, data=arr.ravel(), fillvalue=fv)
                ds.attrs["signal_name"] = sname
                ds.attrs["signal_id"] = sid
                ds.attrs["signal_calibration_unit"] = unit
                ds.attrs["dataset_element_type"] = etype
                if cmin is not None and cmax is not None:
                    ds.attrs["signal_calibration_min"] = np.float64(cmin)
                    ds.attrs["signal_calibration_max"] = np.float64(cmax)

        _populate_segment("subgroup_0000", "Forward", "scan_forward", pid_counts_fwd, topo_fwd)
        _populate_segment("subgroup_0001", "Backward", "scan_backward", pid_counts_bwd, topo_bwd)

        g1 = handle.create_group("group_0001")
        cal_ds = g1.create_dataset("dataset_0000", shape=(0,), dtype=np.float64)
        cal_ds.attrs["signal_calibration_id"] = "00000000-0000-0000-0000-000000000000"
        cal_ds.attrs["signal_mapping_type"] = "linear"

    return {"topo_fwd": topo_fwd, "topo_bwd": topo_bwd}


def test_parse_filename_fields() -> None:
    assert parse_filename_fields("Albert_A_1.nhf") == ("Albert", "A", 1)
    assert parse_filename_fields("Bob_C_26.nhf") == ("Bob", "C", 26)
    assert parse_filename_fields("custom_scan.nhf") == ("custom", "scan", None)
    assert parse_filename_fields("single.nhf") == ("single", None, None)


def test_calibrate_nhf_array_scaling_and_fillvalue() -> None:
    raw_i32 = np.array([-(2**31 - 1), 0, 2**31 - 1], dtype=np.int32)
    scaled = calibrate_nhf_array(raw_i32, -5.0, 5.0, dtype_name="int32")
    assert np.allclose(scaled, np.array([-5.0, 0.0, 5.0]), atol=1e-12)

    raw_fv = np.array([-2**31, 0], dtype=np.int32)
    scaled_fv = calibrate_nhf_array(
        raw_fv, -5.0, 5.0, dtype_name="int32", fill_value=np.iinfo(np.int32).min
    )
    assert np.isnan(scaled_fv[0])
    assert scaled_fv[1] == pytest.approx(0.0, abs=1e-12)

    raw_f64 = np.array([1.25, -0.5], dtype=np.float64)
    out_f64 = calibrate_nhf_array(raw_f64, -5.0, 5.0)
    assert np.allclose(out_f64, raw_f64)


def test_load_nhf_scan_and_spot_mismatch(tmp_path: Path) -> None:
    # Filename spot is 'B', but internal item_name is 'A' (the 16/40 off-by-one bug)
    scan_path = tmp_path / "dev" / "Probe_B_3.nhf"
    expected = _write_synthetic_nhf(scan_path, item_name="A")

    meta = read_nhf_metadata(scan_path)
    assert meta.probe_label == "Probe"
    assert meta.filename_spot_label == "B"
    assert meta.scan_index == 3
    assert meta.true_item_name == "A"
    assert meta.filename_spot_mismatch is True
    assert meta.shape == (8, 8)
    assert meta.pixel_size_nm == pytest.approx((125.0, 125.0))

    scan = load_nhf_scan(scan_path)
    assert np.allclose(scan.topography_forward, expected["topo_fwd"], atol=1e-15)
    assert np.allclose(scan.topography_backward, expected["topo_bwd"], atol=1e-15)
    assert np.allclose(
        scan.topography_forward, scan.forward["Z-Controller PID Out"].data, atol=1e-15
    )
    assert scan.free_wave is not None and scan.free_wave.shape == (16,)
    assert scan.free_wave_baseline is not None


def test_load_nhf_scan_rejects_nan_and_fillvalue(tmp_path: Path) -> None:
    nan_path = tmp_path / "dev" / "Probe_A_1.nhf"
    _write_synthetic_nhf(nan_path, inject_nan_topo=True)
    with pytest.raises(ValueError, match="non-finite"):
        load_nhf_scan(nan_path)

    fv_path = tmp_path / "dev" / "Probe_A_2.nhf"
    _write_synthetic_nhf(fv_path, inject_fillvalue_pid=True)
    with pytest.raises(ValueError, match="non-finite"):
        load_nhf_scan(fv_path)


def test_sealed_heldout_quarantine_blocks_traversal_and_symlink(tmp_path: Path) -> None:
    sealed_dir = tmp_path / "raw" / "sealed_heldout"
    scan_path = sealed_dir / "Clara_A_1.nhf"
    _write_synthetic_nhf(scan_path, item_name="A")

    # Both paths require an explicit boolean opt-in even for header-only access.
    for reader in (read_nhf_metadata, load_nhf_scan):
        with pytest.raises(PermissionError, match="sealed_heldout"):
            reader(scan_path)
        for flag in (False, "false", "true", 1, np.bool_(True), None):
            with pytest.raises(PermissionError, match="sealed_heldout"):
                reader(scan_path, allow_heldout=flag)
    meta = read_nhf_metadata(scan_path, allow_heldout=True)
    assert meta.probe_label == "Clara"

    # Direct read blocked
    assert is_sealed_heldout_path(scan_path)
    with pytest.raises(PermissionError, match="sealed_heldout"):
        load_nhf_scan(scan_path)

    # Traversal with '..' blocked
    traversal = tmp_path / "raw" / "dev" / ".." / "sealed_heldout" / "Clara_A_1.nhf"
    assert is_sealed_heldout_path(traversal)
    with pytest.raises(PermissionError, match="sealed_heldout"):
        load_nhf_scan(traversal)

    # Symlink from dev/ into sealed_heldout/ blocked
    dev_dir = tmp_path / "raw" / "dev"
    dev_dir.mkdir(parents=True, exist_ok=True)
    link_path = dev_dir / "alias_clara.nhf"
    try:
        link_path.symlink_to(scan_path)
    except OSError:
        pass
    else:
        assert is_sealed_heldout_path(link_path)
        with pytest.raises(PermissionError, match="sealed_heldout"):
            read_nhf_metadata(link_path)
        with pytest.raises(PermissionError, match="sealed_heldout"):
            load_nhf_scan(link_path)

    # Explicit override permitted for one-shot protected evaluation
    scan = load_nhf_scan(scan_path, channels=("Topography",), allow_heldout=True)
    assert scan.topography_forward.shape == (8, 8)


def test_line_level_poly_removes_exact_row_trends() -> None:
    x = np.linspace(-1.0, 1.0, 32)
    row_offsets = np.arange(12, dtype=np.float64)[:, None] * 1.5
    row_slopes = (np.arange(12, dtype=np.float64)[:, None] - 5.0) * x[None, :]
    quad_bow = 0.25 * (x[None, :] ** 2)
    img = row_offsets + row_slopes + quad_bow

    resid_deg1 = line_level_poly(img, degree=1)
    assert resid_deg1.shape == img.shape
    # Deg-1 leaves pure zero-mean quadratic component identically across all rows
    assert np.allclose(resid_deg1, resid_deg1[0:1], atol=1e-12)

    resid_deg2 = line_level_poly(img, degree=2)
    assert np.max(np.abs(resid_deg2)) < 1e-12

    with pytest.raises(ValueError):
        line_level_poly(np.zeros((4, 4, 1)), degree=1)


@pytest.mark.skipif(
    not _DEV_SAMPLE.exists(),
    reason="Local dev sample Albert_A_1.nhf not ingested yet.",
)
def test_dev_sample_topography_pid_parity() -> None:
    scan = load_nhf_scan(_DEV_SAMPLE)
    assert scan.metadata.shape == (500, 500)
    assert scan.metadata.pixel_size_nm == pytest.approx((2.0, 2.0), rel=1e-6)
    diff_fwd = np.max(
        np.abs(scan.topography_forward - scan.forward["Z-Controller PID Out"].data)
    )
    diff_bwd = np.max(
        np.abs(scan.topography_backward - scan.backward["Z-Controller PID Out"].data)
    )
    assert diff_fwd < 1e-12
    assert diff_bwd < 1e-12
    assert np.all(np.isfinite(scan.topography_forward))
    assert np.all(np.isfinite(scan.topography_backward))
