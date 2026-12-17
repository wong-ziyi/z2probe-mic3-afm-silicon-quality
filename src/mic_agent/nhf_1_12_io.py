# SPDX-License-Identifier: MIT
"""Clean-room MIT reader and line-leveling helpers for Nanosurf `.nhf` AFM files.

Reads Nanosurf Studio HDF5 (`.nhf`, v2.x) topography and multi-channel WaveMode
datasets directly via `h5py` and `numpy` without requiring third-party GUI/COM
packages or proprietary code. Enforces fail-closed quarantine protection against
accidental reads of `sealed_heldout/` paths.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np

_FILENAME_RE = re.compile(r"^(.+?)_([A-Za-z]+)_(\d+)$")


@dataclass(frozen=True)
class NHFChannel:
    """Single calibrated 2-D scan channel from one scan direction."""

    name: str
    signal_id: str
    unit: str
    data: np.ndarray
    raw_dtype: str
    cal_min: float | None
    cal_max: float | None


@dataclass(frozen=True)
class NHFMetadata:
    """Header-only metadata parsed from an `.nhf` file without reading pixels."""

    filename: str
    probe_label: str
    filename_spot_label: str | None
    scan_index: int | None
    true_item_name: str
    item_uuid: str
    group_uuid: str
    filename_spot_mismatch: bool
    created_utc: str
    modified_utc: str
    file_version: tuple[int, int]
    shape: tuple[int, int]
    scan_size_m: tuple[float, float]
    pixel_size_nm: tuple[float, float]
    rect_rotation_deg: float
    scanner_offset_x_m: float
    scanner_offset_y_m: float
    scan_line_rate_hz: float
    scan_direction: str
    measurement_name: str
    measurement_mode: str
    spm_probe_uuid: str
    spm_probe_model_name: str
    spring_constant_n_per_m: float
    deflection_sensitivity_m_per_v: float
    q_factor: float
    resonance_frequency_hz: float
    wavemode_frequency_hz: float
    wavemode_amplitude_v: float
    wavemode_excitation_amplitude_v: float
    wavemode_lift_height_m: float
    laser_cleandrive_power_w: float
    photo_detector_sum_v: float
    z_ctrl_setpoint_v: float
    z_ctrl_pid_gains: tuple[float, float, float]
    software_name: str
    software_version: str
    channel_names: tuple[str, ...]


@dataclass(frozen=True)
class NHFScan:
    """Calibrated Forward/Backward multi-channel `.nhf` scan."""

    metadata: NHFMetadata
    forward: dict[str, NHFChannel]
    backward: dict[str, NHFChannel]
    free_wave: np.ndarray | None = None
    free_wave_baseline: float | None = None

    @property
    def topography_forward(self) -> np.ndarray:
        """Return calibrated Forward Topography in meters."""
        return self.forward["Topography"].data

    @property
    def topography_backward(self) -> np.ndarray:
        """Return calibrated Backward Topography in meters."""
        return self.backward["Topography"].data


def parse_filename_fields(filename: str) -> tuple[str, str | None, int | None]:
    """Parse `(probe_label, filename_spot_label, scan_index)` from `<Probe>_<Spot>_<Idx>.nhf`."""
    stem = Path(filename).stem
    match = _FILENAME_RE.match(stem)
    if match:
        return match.group(1), match.group(2), int(match.group(3))
    parts = stem.split("_")
    if len(parts) >= 2:
        return parts[0], parts[1], None
    return stem, None, None


def is_sealed_heldout_path(path: str | Path) -> bool:
    """Return True if `path` or its resolved target lies inside a `sealed_heldout` directory."""
    raw_str = os.fspath(path)
    candidates = [
        Path(raw_str),
        Path(os.path.normpath(raw_str)),
        Path(os.path.abspath(raw_str)),
    ]
    try:
        candidates.append(Path(raw_str).resolve(strict=False))
    except OSError:
        pass
    for candidate in candidates:
        if any(part.lower() == "sealed_heldout" for part in candidate.parts):
            return True
    return False


def calibrate_nhf_array(
    raw: np.ndarray,
    cal_min: float | None,
    cal_max: float | None,
    *,
    dtype_name: str | None = None,
    file_version: tuple[int, int] = (2, 6),
    fill_value: int | float | None = None,
) -> np.ndarray:
    """Convert raw `.nhf` dataset values into calibrated float64 SI units.

    For Nanosurf `.nhf` v2.x signed integers, the minimum integer (`info.min`)
    is reserved as the HDF5 fillvalue, so valid counts span `[info.min + 1, info.max]`
    mapped linearly to `[cal_min, cal_max]`.
    """
    arr = np.asarray(raw)
    invalid = None
    if fill_value is not None and np.issubdtype(arr.dtype, np.integer):
        invalid = arr == int(fill_value)

    if (
        np.issubdtype(arr.dtype, np.floating)
        or cal_min is None
        or cal_max is None
        or (dtype_name is not None and dtype_name.lower() in {"double", "float", "float64", "float32"})
    ):
        out = np.asarray(arr, dtype=np.float64).copy()
        if invalid is not None and np.any(invalid):
            out[invalid] = np.nan
        return out

    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"Unsupported NHF dataset dtype: {arr.dtype}")

    info = np.iinfo(arr.dtype)
    if file_version >= (2, 0):
        raw_low = 0.0 if info.min == 0 else float(info.min) + 1.0
        raw_high = float(info.max) - 1.0 if info.min == 0 else float(info.max)
    else:
        raw_low = float(info.min)
        raw_high = float(info.max)

    scale = (float(cal_max) - float(cal_min)) / (raw_high - raw_low)
    out = (arr.astype(np.float64) - raw_low) * scale + float(cal_min)
    if invalid is not None and np.any(invalid):
        out[invalid] = np.nan
    return out


def _decode_attr(val: Any, default: Any = "") -> Any:
    if val is None:
        return default
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    return val


def _float_attr(attrs: h5py.AttributeManager, key: str, default: float = float("nan")) -> float:
    if key not in attrs:
        return default
    return float(_decode_attr(attrs[key], default))


def _str_attr(attrs: h5py.AttributeManager, key: str, default: str = "") -> str:
    if key not in attrs:
        return default
    return str(_decode_attr(attrs[key], default))


def _find_measurement_group(handle: h5py.File) -> h5py.Group:
    if "group_0000" in handle and isinstance(handle["group_0000"], h5py.Group):
        return handle["group_0000"]
    for key in sorted(handle.keys()):
        obj = handle[key]
        if isinstance(obj, h5py.Group) and any(
            isinstance(obj[sub], h5py.Group) for sub in obj.keys()
        ):
            return obj
    raise ValueError("No valid measurement group found in NHF file.")


def _find_segment_group(measurement: h5py.Group, segment_id: str, fallback_key: str) -> h5py.Group:
    for key in sorted(measurement.keys()):
        obj = measurement[key]
        if isinstance(obj, h5py.Group) and _str_attr(obj.attrs, "segment_id") == segment_id:
            return obj
    if fallback_key in measurement and isinstance(measurement[fallback_key], h5py.Group):
        return measurement[fallback_key]
    raise ValueError(f"Segment '{segment_id}' not found in NHF measurement group.")


def _parse_metadata_from_handle(handle: h5py.File, path: Path) -> NHFMetadata:
    root_attrs = handle.attrs
    ver_major = int(_decode_attr(root_attrs.get("nsf_file_version_major"), 2))
    ver_minor = int(_decode_attr(root_attrs.get("nsf_file_version_minor"), 6))
    measurement = _find_measurement_group(handle)
    attrs = measurement.attrs
    fwd = _find_segment_group(measurement, "scan_forward", "subgroup_0000")

    raw_shape = _decode_attr(fwd.attrs.get("rect_axis_size"), [500, 500])
    ny, nx = int(raw_shape[0]), int(raw_shape[1])

    raw_size = _decode_attr(attrs.get("rect_axis_range"), [1e-6, 1e-6])
    size_x_m, size_y_m = float(raw_size[0]), float(raw_size[1])
    px_nm_x = size_x_m * 1e9 / nx if nx > 0 else float("nan")
    px_nm_y = size_y_m * 1e9 / ny if ny > 0 else float("nan")

    probe_label, fn_spot, scan_idx = parse_filename_fields(path.name)
    true_item = _str_attr(attrs, "item_name")
    mismatch = fn_spot is not None and bool(true_item) and fn_spot != true_item

    raw_gains = _decode_attr(attrs.get("z_ctrl_pid_gains"), [0.0, 0.0, 0.0])
    gains = (float(raw_gains[0]), float(raw_gains[1]), float(raw_gains[2]))

    channel_names: list[str] = []
    for dsk in sorted(fwd.keys()):
        ds = fwd[dsk]
        if isinstance(ds, h5py.Dataset) and ds.size > 0:
            cname = _str_attr(ds.attrs, "signal_name", dsk)
            channel_names.append(cname)

    return NHFMetadata(
        filename=path.name,
        probe_label=probe_label,
        filename_spot_label=fn_spot,
        scan_index=scan_idx,
        true_item_name=true_item,
        item_uuid=_str_attr(attrs, "item_uuid"),
        group_uuid=_str_attr(attrs, "group_uuid"),
        filename_spot_mismatch=mismatch,
        created_utc=_str_attr(attrs, "created", _str_attr(root_attrs, "created")),
        modified_utc=_str_attr(root_attrs, "modified"),
        file_version=(ver_major, ver_minor),
        shape=(ny, nx),
        scan_size_m=(size_x_m, size_y_m),
        pixel_size_nm=(px_nm_x, px_nm_y),
        rect_rotation_deg=_float_attr(attrs, "rect_rotation", 0.0),
        scanner_offset_x_m=_float_attr(attrs, "scanner_offset_x", 0.0),
        scanner_offset_y_m=_float_attr(attrs, "scanner_offset_y", 0.0),
        scan_line_rate_hz=_float_attr(attrs, "scan_line_rate", float("nan")),
        scan_direction=_str_attr(attrs, "scan_direction"),
        measurement_name=_str_attr(attrs, "measurement_name"),
        measurement_mode=_str_attr(attrs, "measurement_mode"),
        spm_probe_uuid=_str_attr(attrs, "spm_probe_uuid"),
        spm_probe_model_name=_str_attr(attrs, "spm_probe_model_name"),
        spring_constant_n_per_m=_float_attr(attrs, "spm_probe_calibration_spring_constant"),
        deflection_sensitivity_m_per_v=_float_attr(attrs, "spm_probe_calibration_deflection_sensitivity"),
        q_factor=_float_attr(attrs, "spm_probe_calibration_q_factor"),
        resonance_frequency_hz=_float_attr(attrs, "spm_probe_calibration_resonance_frequency"),
        wavemode_frequency_hz=_float_attr(attrs, "wavemode_frequency"),
        wavemode_amplitude_v=_float_attr(attrs, "wavemode_amplitude_value"),
        wavemode_excitation_amplitude_v=_float_attr(attrs, "wavemode_excitation_amplitude_value"),
        wavemode_lift_height_m=_float_attr(attrs, "wavemode_lift_height"),
        laser_cleandrive_power_w=_float_attr(attrs, "laser_cleandrive_power"),
        photo_detector_sum_v=_float_attr(attrs, "photo_detector_sum_signal"),
        z_ctrl_setpoint_v=_float_attr(attrs, "z_ctrl_setpoint_value"),
        z_ctrl_pid_gains=gains,
        software_name=_str_attr(attrs, "software_name"),
        software_version=_str_attr(attrs, "software_version"),
        channel_names=tuple(channel_names),
    )


def _guarded_path(path: str | Path, allow_heldout: bool) -> Path:
    file_path = Path(path)
    if is_sealed_heldout_path(file_path) and allow_heldout is not True:
        raise PermissionError("Refusing sealed_heldout access without explicit allow_heldout=True")
    return file_path


def read_nhf_metadata(path: str | Path, *, allow_heldout: bool = False) -> NHFMetadata:
    """Read a header under the same quarantine as pixel data."""
    file_path = _guarded_path(path, allow_heldout)
    with h5py.File(file_path, "r") as handle:
        return _parse_metadata_from_handle(handle, file_path)


def _read_segment_channels(
    segment: h5py.Group,
    shape: tuple[int, int],
    file_version: tuple[int, int],
    wanted: set[str] | None,
) -> dict[str, NHFChannel]:
    ny, nx = shape
    expected = ny * nx
    out: dict[str, NHFChannel] = {}
    for dsk in sorted(segment.keys()):
        ds = segment[dsk]
        if not isinstance(ds, h5py.Dataset) or ds.size == 0:
            continue
        name = _str_attr(ds.attrs, "signal_name", dsk)
        if wanted is not None and name not in wanted:
            continue
        if ds.size != expected:
            raise ValueError(
                f"Channel '{name}' has {ds.size} elements, expected {expected} for shape {shape}."
            )
        cal_min_raw = ds.attrs.get("signal_calibration_min")
        cal_max_raw = ds.attrs.get("signal_calibration_max")
        cal_min = None if cal_min_raw is None else float(_decode_attr(cal_min_raw))
        cal_max = None if cal_max_raw is None else float(_decode_attr(cal_max_raw))
        dtype_name = _str_attr(ds.attrs, "dataset_element_type", str(ds.dtype))
        cal_unit = _str_attr(ds.attrs, "signal_calibration_unit", _str_attr(ds.attrs, "signal_unit"))
        signal_id = _str_attr(ds.attrs, "signal_id", dsk)

        raw = np.asarray(ds[:])
        calibrated = calibrate_nhf_array(
            raw,
            cal_min,
            cal_max,
            dtype_name=dtype_name,
            file_version=file_version,
            fill_value=ds.fillvalue,
        ).reshape(ny, nx)
        if not np.all(np.isfinite(calibrated)):
            raise ValueError(f"Channel '{name}' contains non-finite values.")

        out[name] = NHFChannel(
            name=name,
            signal_id=signal_id,
            unit=cal_unit,
            data=calibrated,
            raw_dtype=str(ds.dtype),
            cal_min=cal_min,
            cal_max=cal_max,
        )
    return out


def load_nhf_scan(
    path: str | Path,
    *,
    channels: tuple[str, ...] | None = None,
    allow_heldout: bool = False,
) -> NHFScan:
    """Load calibrated Forward/Backward channels from a Nanosurf `.nhf` scan.

    Raises PermissionError if `path` is inside `sealed_heldout/` unless
    `allow_heldout=True` is explicitly provided for protected one-shot evaluation.
    """
    file_path = _guarded_path(path, allow_heldout)

    wanted = None if channels is None else set(channels)
    with h5py.File(file_path, "r") as handle:
        meta = _parse_metadata_from_handle(handle, file_path)
        measurement = _find_measurement_group(handle)
        fwd_grp = _find_segment_group(measurement, "scan_forward", "subgroup_0000")
        bwd_grp = _find_segment_group(measurement, "scan_backward", "subgroup_0001")
        fwd = _read_segment_channels(fwd_grp, meta.shape, meta.file_version, wanted)
        bwd = _read_segment_channels(bwd_grp, meta.shape, meta.file_version, wanted)

        if wanted is not None:
            missing_fwd = sorted(wanted - set(fwd.keys()))
            missing_bwd = sorted(wanted - set(bwd.keys()))
            if missing_fwd or missing_bwd:
                raise KeyError(
                    f"Requested channels missing in {file_path.name}: forward={missing_fwd}, backward={missing_bwd}"
                )

        free_wave: np.ndarray | None = None
        free_wave_baseline: float | None = None
        if channels is None and "dataset_0000" in measurement:
            fw_ds = measurement["dataset_0000"]
            if isinstance(fw_ds, h5py.Dataset) and fw_ds.size > 0:
                cmin = fw_ds.attrs.get("signal_calibration_min")
                cmax = fw_ds.attrs.get("signal_calibration_max")
                fw_arr = calibrate_nhf_array(
                    np.asarray(fw_ds[:]),
                    None if cmin is None else float(_decode_attr(cmin)),
                    None if cmax is None else float(_decode_attr(cmax)),
                    dtype_name=_str_attr(fw_ds.attrs, "dataset_element_type", str(fw_ds.dtype)),
                    file_version=meta.file_version,
                    fill_value=fw_ds.fillvalue,
                )
                if not np.all(np.isfinite(fw_arr)):
                    raise ValueError("WaveMode Free Wave dataset contains non-finite values.")
                free_wave = fw_arr
        if channels is None and "dataset_0002" in measurement:
            fwb_ds = measurement["dataset_0002"]
            if isinstance(fwb_ds, h5py.Dataset) and fwb_ds.size == 1:
                cmin = fwb_ds.attrs.get("signal_calibration_min")
                cmax = fwb_ds.attrs.get("signal_calibration_max")
                fwb_arr = calibrate_nhf_array(
                    np.asarray(fwb_ds[:]),
                    None if cmin is None else float(_decode_attr(cmin)),
                    None if cmax is None else float(_decode_attr(cmax)),
                    dtype_name=_str_attr(fwb_ds.attrs, "dataset_element_type", str(fwb_ds.dtype)),
                    file_version=meta.file_version,
                    fill_value=fwb_ds.fillvalue,
                )
                if not np.all(np.isfinite(fwb_arr)):
                    raise ValueError("WaveMode Free Wave Baseline contains non-finite values.")
                free_wave_baseline = float(fwb_arr[0])

    return NHFScan(
        metadata=meta,
        forward=fwd,
        backward=bwd,
        free_wave=free_wave,
        free_wave_baseline=free_wave_baseline,
    )


def line_level_poly(image: np.ndarray, degree: int = 1) -> np.ndarray:
    """Apply deterministic row-wise least-squares polynomial leveling to a 2-D image."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got shape {arr.shape}.")
    if degree < 0 or degree >= arr.shape[1]:
        raise ValueError(f"Polynomial degree {degree} invalid for width {arr.shape[1]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input image contains non-finite values.")

    x = np.linspace(-1.0, 1.0, arr.shape[1], dtype=np.float64)
    vand = np.vander(x, N=degree + 1, increasing=True)
    q_basis, _ = np.linalg.qr(vand)
    return arr - (arr @ q_basis) @ q_basis.T
