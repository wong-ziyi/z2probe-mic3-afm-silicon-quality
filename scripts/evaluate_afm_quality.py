# SPDX-License-Identifier: MIT
"""Score WaveMode trace/retrace measurements on a CPU.

Run without arguments for an offline synthetic demonstration. For local data:
  python scripts/evaluate_afm_quality.py --mode real --input scans/ --out runs/real
  python scripts/evaluate_afm_quality.py --mode sequence --input first.npz second.npz

Supply files in acquisition order. Directory mode uses natural scan-number order.
For a strict prefix, pass --prefix K with an ordered file list. No future file
is opened. Repeat comparisons use session, item name, offsets and pixel grid.

NPZ arrays f and b are topography in nm, both in spatial order. Supply numeric
scalars pixel_nm (square pixels) and line_hz. Optional arrays error, deflection,
baseline, x, y, z and 1-D wave must already be in nm or deflection-equivalent nm.
Optional repeat metadata: scalar strings session and item_name, scalar offsets
scanner_offset_x_m and scanner_offset_y_m. No pickles. Use trusted local files.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import stat
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from mic_agent import afm_1_12_eval as ev
from mic_agent import afm_1_12_sequence as seq
from mic_agent import nhf_1_12_io as nhf

MAX_BYTES = 256 * 1024**2
MAX_SIDE = 2048
TEXT = ("session", "item_name")
OFFSETS = ("scanner_offset_x_m", "scanner_offset_y_m")
ARRAYS = (*ev.IMAGES, "wave")
SCALES = (*ev.SCALARS, *OFFSETS)
ALIASES = {"forward_nm": "f", "backward_nm": "b"}


@dataclass
class Scan:
    name: str
    observation: dict
    session: str = ""
    item: str = ""
    offsets: tuple[float, float] | None = None
    timestamp: datetime | None = None
    mismatch: bool = False
    clock_key: str = ""


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def safe_path(path):
    path = Path(path)
    if nhf.is_sealed_heldout_path(path) or path.is_symlink() or path.resolve() != path.absolute():
        raise PermissionError("quarantined or indirect path")
    return path


def check_shape(shape):
    require(len(shape) == 2 and all(32 <= n <= MAX_SIDE for n in shape),
            "expected a raster with 32 through 2048 samples on each axis")


def scalar(value, name):
    a = np.asarray(value)
    require(a.shape == () and a.dtype.kind in "iuf" and a.dtype.itemsize <= 8 and np.isfinite(a),
            "expected a finite scalar for " + name)
    return float(a)


def validate(d):
    require({"f", "b", *ev.SCALARS} <= d.keys() <= {*ARRAYS, *ev.SCALARS},
            "supply f, b, pixel_nm, line_hz and only documented telemetry")
    for name in ev.SCALARS:
        d[name] = scalar(d[name], name)
        require(d[name] > 0., name + " must be positive")
    shape = np.shape(d["f"])
    check_shape(shape)
    for name in ARRAYS:
        if name not in d:
            continue
        a = np.asarray(d[name])
        if name == "wave":
            require(a.ndim == 1 and 8 <= a.size <= 65536, "invalid reference wave")
        else:
            require(a.shape == shape, "all rasters must have the same shape")
        require(a.dtype.kind in "iuf" and a.dtype.itemsize <= 8 and np.isfinite(a).all(),
                "invalid raster type or nonfinite samples")
        d[name] = a.astype(np.float64, copy=False)
        if name in ("x", "y"):
            d[name] = d[name] - d[name].mean()
    return d


def _npz_array(archive, member, name):
    # Check the allocation declared inside NPY before decoding its contents.
    with archive.open(member) as stream:
        fmt = np.lib.format
        version = fmt.read_magic(stream)
        require(version in ((1, 0), (2, 0)), "unsupported NPY version")
        read_header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, _, dtype = read_header(stream)
        if name in TEXT:
            require(shape == () and dtype.kind == "U" and 0 < dtype.itemsize <= 512,
                    "expected a short Unicode label")
        else:
            require(dtype.kind in "iuf" and dtype.itemsize <= 8, "expected real numeric data")
            if name in SCALES:
                require(not shape, "expected a scalar")
            elif name == "wave":
                require(len(shape) == 1 and 8 <= shape[0] <= 65536, "invalid wave length")
            else:
                check_shape(shape)
        require(stream.tell() + math.prod(shape)*dtype.itemsize == member.file_size,
                "NPY length differs from header")
    return np.load(io.BytesIO(archive.read(member)), allow_pickle=False)


def _npz(path):
    data = {}
    with ZipFile(path) as archive:
        members = archive.infolist()
        require(len(members) <= len(ARRAYS)+len(SCALES)+len(TEXT)
                and sum(m.file_size for m in members) <= MAX_BYTES, "archive too large")
        for m in members:
            require(m.filename.endswith(".npy") and m.orig_filename == m.filename
                    and m.compress_type in (ZIP_STORED, ZIP_DEFLATED) and not m.flag_bits & 1,
                    "unexpected archive member")
            key = m.filename[:-4]
            name = ALIASES.get(key, key)
            require(name in (*ARRAYS, *SCALES, *TEXT) and name not in data,
                    "unknown or duplicate field")
            data[name] = _npz_array(archive, m, name)
    session, item = (str(data.pop(key, "")).strip() for key in TEXT)
    require(session.isprintable() and item.isprintable(), "invalid label")
    offsets = None
    if set(OFFSETS).intersection(data):
        require(set(OFFSETS) <= data.keys(), "both scanner offsets required")
        offsets = tuple(scalar(data.pop(key), key) for key in OFFSETS)
    return Scan(path.name, validate(data), session, item, offsets, clock_key=session)


def _check_hdf(path):
    # A link or virtual data source could otherwise bypass the path guard.
    with h5py.File(path, "r") as root:
        groups = [root]
        total = count = 0
        while groups:
            group = groups.pop()
            for key in group:
                count += 1
                require(count <= 1024 and isinstance(group.get(key, getlink=True), h5py.HardLink),
                        "indirect or excessive HDF5 entries")
                obj = group[key]
                require(h5py.h5o.get_info(obj.id).rc == 1, "aliased HDF5 entry")
                if isinstance(obj, h5py.Group):
                    groups.append(obj)
                    continue
                require(isinstance(obj, h5py.Dataset) and not obj.is_virtual and not obj.external
                        and obj.dtype.kind in "fiu" and obj.dtype.itemsize <= 8
                        and obj.size is not None and obj.size <= MAX_SIDE**2,
                        "unsupported HDF5 storage")
                total += obj.size*obj.dtype.itemsize
                require(total <= MAX_BYTES, "oversized HDF5 measurement")
                prop = obj.id.get_create_plist()
                require(all(prop.get_filter(i)[0] in (1, 2, 3, 4, 5, 6)
                            for i in range(prop.get_nfilters())), "unsupported HDF5 filter")
        group = nhf._find_measurement_group(root)
        f = nhf._find_segment_group(group, "scan_forward", "subgroup_0000")
        b = nhf._find_segment_group(group, "scan_backward", "subgroup_0001")
        require(f.id != b.id and "rect_axis_range" in group.attrs and "rect_axis_size" in f.attrs,
                "missing spatial calibration or duplicate passes")
        shape = tuple(f.attrs["rect_axis_size"])
        check_shape(shape)
        require(tuple(b.attrs["rect_axis_size"]) == shape, "inconsistent pass dimensions")
        for segment in (f, b):
            names = [nhf._str_attr(obj.attrs, "signal_name") for obj in segment.values()
                     if isinstance(obj, h5py.Dataset) and obj.size]
            require(len(names) == len(set(names)) and "Topography" in names,
                    "missing topography or duplicate channels")
        return all("scanner_offset_"+axis in group.attrs for axis in "xy")


def _nhf(path):
    offsets_present = _check_hdf(path)
    scan = nhf.load_nhf_scan(path)
    m = scan.metadata
    require(m.file_version[0] == 2 and math.isclose(*m.pixel_size_nm, rel_tol=1.e-6),
            "expected NHF v2 with square pixels")
    d = dict(pixel_nm=m.pixel_size_nm[0], line_hz=m.scan_line_rate_hz)

    def read(channel, expected):
        require(channel.unit.lower() in expected, "unexpected units for " + channel.name)
        if np.dtype(channel.raw_dtype).kind in "iu":
            require(channel.cal_min is not None and channel.cal_max is not None
                    and math.isfinite(channel.cal_min) and math.isfinite(channel.cal_max)
                    and channel.cal_min < channel.cal_max, "missing or invalid calibration range")
        return channel.data

    metres = ("meter (m)", "m", "metre (m)")
    for key, segment in (("f", scan.forward), ("b", scan.backward)):
        d[key] = read(segment["Topography"], metres)*1.e9
    scale = m.deflection_sensitivity_m_per_v*1.e9
    for name, channel in (("error", "Z-Controller In"), ("deflection", "Deflection"),
                          ("baseline", "WaveMode Baseline")):
        if channel in scan.forward:
            d[name] = read(scan.forward[channel], ("volt (v)", "v"))*scale
    if scan.free_wave is not None:
        d["wave"] = scan.free_wave.ravel()*scale
    if any(k in d for k in ("error", "deflection", "baseline", "wave")):
        require(math.isfinite(scale) and scale > 0., "missing deflection sensitivity")
    for axis in "xyz":
        name = "Position "+axis.upper()
        if name in scan.forward:
            d[axis] = read(scan.forward[name], metres)*1.e9

    # A directory represents one experiment. Split further at acquisition
    # date or calibration changes. The spot token in a filename is unreliable.
    stamp = datetime.fromisoformat(m.created_utc.replace("Z", "+00:00")) if m.created_utc else None
    if stamp is not None and stamp.tzinfo is not None:
        stamp = stamp.astimezone(timezone.utc)
    group = (str(path.parent.resolve()), m.spm_probe_uuid, scale, m.rect_rotation_deg,
             m.scan_direction, stamp.date() if stamp else None)
    session = repr(group) if stamp and m.spm_probe_uuid else ""
    offsets = (m.scanner_offset_x_m, m.scanner_offset_y_m) if offsets_present else None
    require(offsets is None or all(map(math.isfinite, offsets)), "bad scanner offsets")
    probe_label, _, scan_idx = nhf.parse_filename_fields(path.name)
    probe_key = probe_label.casefold() if (probe_label and scan_idx is not None) else ""
    clock_key = repr((str(path.parent.resolve()), m.spm_probe_uuid, probe_key)) if m.spm_probe_uuid else repr((str(path.parent.resolve()), probe_key))
    return Scan(path.name, validate(d), session, m.true_item_name, offsets, stamp,
                bool(m.filename_spot_mismatch), clock_key=clock_key)


def load_scan(path):
    path = safe_path(path)
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and 0 < st.st_size <= MAX_BYTES,
            "expected a bounded local regular file without hard links")
    suffix = path.suffix.lower()
    require(suffix in (".npz", ".nhf"), "expected a .nhf or .npz file")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return (_npz if suffix == ".npz" else _nhf)(path)


def input_files(paths, prefix=None):
    require(paths, "provide an ordered list of local scans or one directory")
    if len(paths) == 1 and safe_path(paths[0]).is_dir():
        def key(p):
            probe, _, index = nhf.parse_filename_fields(p.name)
            if p.suffix.lower() == ".nhf" and index is not None:
                return (0, probe.casefold(), index)
            return (1, tuple((0, int(s)) if s.isdigit() else (1, s.casefold())
                             for s in re.split(r"(\d+)", p.name)))
        candidates = [p for p in Path(paths[0]).iterdir() if p.suffix.lower() in (".nhf", ".npz")]
        suffixes = {p.suffix.lower() for p in candidates}
        require(len(suffixes) <= 1, "directory mixes .nhf and .npz files; supply an explicit file list")
        if ".nhf" in suffixes:
            seen_nhf: set[tuple[str, int]] = set()
            for p in candidates:
                probe, _, index = nhf.parse_filename_fields(p.name)
                if index is not None:
                    slot = (probe.casefold(), index)
                    require(slot not in seen_nhf,
                            "ambiguous duplicate scan index in directory; supply an explicit file list")
                    seen_nhf.add(slot)
        paths = sorted(candidates, key=lambda p: (key(p), p.name))
    require(paths, "no .nhf or .npz scans found")
    if prefix is not None:
        return ev.score_prefix(paths, prefix, tuple)
    return paths


def demonstration():
    """Four acquisitions of the same simulated surface, with fixed pass noise."""
    from mic_agent import afm_1_12_twin as twin
    scene = twin.development(2000)
    sharp = scene.retip(10.)
    ref = twin.observe(sharp)
    rng = np.random.default_rng(ev.public_seed(2000)+112000)
    noisy = {**ref, **{k: ref[k]+rng.normal(0., .2, ref[k].shape) for k in ("f", "b")}}
    return [Scan("Reference", ref), Scan("Added noise", noisy),
            Scan("Blunt tip", twin.observe(scene.retip(40.))),
            Scan("Double tip", twin.observe(scene.retip(10., double=True)))]


def process_context():
    return mp.get_context("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")


def _measured_only(obs):
    """Spawned workers receive measured fields only, without a scene or path."""
    from mic_agent import afm_1_12_baselines as baselines, siqual_1_12 as phys
    return {ev.SCORERS[0]: baselines.score(obs), ev.SCORERS[1]: phys.score(obs)}


@contextmanager
def _scoring(workers):
    if workers == 1 and os.name == "posix":
        with ev.Scorer(*ev.SCORERS) as scorer:
            yield lambda observations: [scorer(obs) for obs in observations]
        return
    # spawn also works on platforms without Unix pass_fds. Never use fork.
    for name in ev.SCORERS:
        ev.audit_policy(Path(ev.__file__).with_name(name+".py").read_text(encoding="utf-8"))
    with process_context().Pool(workers) as pool:
        def score(observations):
            for obs in observations:
                ev._encode(obs)
            return pool.map_async(_measured_only, observations, chunksize=1).get(timeout=ev.TIMEOUT)
        yield score


def _result(scan, answer, frames, dates, scan_index):
    features, baseline = answer[ev.SCORERS[1]], answer[ev.SCORERS[0]]
    require(features is not None and baseline is not None and None not in baseline.values(),
            "undefined score")
    d = scan.observation
    row = dict(scan_index=scan_index, case_id=scan.name, item_name=scan.item or None,
               filename_mismatch=scan.mismatch, shape=list(d["f"].shape),
               pixel_nm=d["pixel_nm"], line_hz=d["line_hz"], baselines=baseline, **features)
    if frames is not None:
        if scan.timestamp:
            clock = scan.clock_key or scan.session
            previous = dates.get(clock)
            if previous is not None:
                require((previous.tzinfo is None) == (scan.timestamp.tzinfo is None),
                        "mixed timezone-aware and naive timestamps")
                require(previous <= scan.timestamp, "provide scans in chronological order")
            dates[clock] = scan.timestamp
        require(scan.item and scan.session and scan.offsets is not None,
                "sequence mode requires session, item name and both scanner offsets")
        frames.append(seq.Frame(scan.session, scan.item, scan.offsets, d["pixel_nm"], d["f"], features))
        row["repeat"] = seq.repeat_at(frames, len(frames))
    json.dumps(row, allow_nan=False)
    return row


def evaluate(mode="replay", paths=(), prefix=None, workers=1):
    """Score in caller order. Cut a requested prefix before loading or grouping."""
    require(mode in ("replay", "real", "sequence"), "unknown mode")
    require(type(workers) is int and 1 <= workers <= 8, "choose 1 through 8 workers")
    if mode == "replay":
        require(not paths and prefix is None, "replay accepts no local inputs")
        scans = demonstration()
    else:
        ordered = input_files(paths, prefix)
        scans = (load_scan(path) for path in ordered)
    frames = [] if mode == "sequence" else None
    rows, dates = [], {}
    with _scoring(workers) as score:
        if mode == "replay":
            answers = score([s.observation for s in scans])
            rows = [_result(s, a, None, {}, i) for i, (s, a) in enumerate(zip(scans, answers, strict=True), 1)]
        else:
            for i, scan in enumerate(scans, 1):
                answer, = score([scan.observation])
                rows.append(_result(scan, answer, frames, dates, i))
    return rows


def summary(mode, rows):
    return dict(schema="siqual_summary/1", mode=mode, n_scans=len(rows),
                synthetic=mode == "replay", method="SiQual-Phys",
                mean_quality=float(np.mean([r["quality_score"] for r in rows])),
                median_noise_nm=float(np.median([r["noise_nm"] for r in rows])),
                median_lag_nm=float(np.median([r["lag_nm"] for r in rows])),
                noisy_flags=sum(r["noisy"] for r in rows),
                tip_flags=sum(r["tip_status"].startswith("degraded") for r in rows),
                repeat_matches=sum(r.get("repeat", {}).get("matched", False) for r in rows),
                filename_mismatches=sum(r["filename_mismatch"] for r in rows),
                advisory="Check diagnostics before acting. Native quality and wear have no reference labels.",
                units=dict(height="nm", noise="nm rms per pass", lag="nm", rings_q="rad/nm",
                           q_frc="rad/nm", signal_nm2="nm² per ring", noise_nm2="nm² per ring",
                           voltage_channels="deflection-equivalent nm"))


def overview(rows, path, synthetic):
    """Plot per-scan values. Limit the display, never the saved results."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator

    ink, grey, blue, gold = "#162F44", "#526779", "#157D82", "#C55C2B"
    colors = (blue, gold, "#4856A2", "#872E60")
    fig = Figure(figsize=(11, 6.5), facecolor="#FAFBFC")
    FigureCanvasAgg(fig)
    header = "Simulated silicon" if synthetic else "Local measurements"
    fig.text(.06, .93, "SiQual     /     "+header, fontsize=11, color=blue, weight="bold")
    fig.text(.06, .855, "How much detail repeats across scan directions?",
             fontsize=21, color=ink, weight="bold")
    n = min(8, len(rows))
    subset = rows[:n]
    labels = [r["case_id"] if synthetic else f"Scan {i+1}" for i, r in enumerate(subset)]
    palette = [colors[i % 4] if synthetic else blue for i in range(n)]
    for x, heading, field, factor, decimals in (
            (.165, "Quality score", "quality_score", 1, 3),
            (.445, "Noise per pass (pm)", "noise_nm", 1e3, 1),
            (.722, "Echo score", "echo_z", 1, 1)):
        ax = fig.add_axes([x, .515, .194, .228])
        values = [r[field]*factor for r in subset]
        ax.barh(range(n), values, color=palette, height=.54)
        ax.set_title(heading, loc="left", color=ink, fontsize=12, weight="bold", pad=11)
        ax.set_yticks(range(n), labels if x < .2 else [""]*n)
        ax.set_ylim(n-.5, -.5)
        ax.set_xlim(min(0., *values), max(1.e-5, *values)*1.3)
        for j, v in enumerate(values):
            ax.annotate(f"{v:.{decimals}f}", (v, j), xytext=(5, 0), textcoords="offset points",
                        va="center", color=ink, fontsize=9)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.patch.set_alpha(0)
        ax.tick_params(length=0, colors=ink, labelsize=10)
    ax = fig.add_axes([.1, .16, .48, .254])
    for i, r in enumerate(subset[:4]):
        ax.plot(r["rings_q"], r["frc"], color=colors[i], lw=1.6, label=labels[i])
    ax.axhline(1/7, color=grey, lw=1, ls="--")
    ax.set_ylim(min(-.25, min(min(r["frc"]) for r in subset[:4])-.03), 1.02)
    ax.set_xlim(left=0)
    ax.set_ylabel("Ring correlation", color=ink)
    ax.set_xlabel("Angular spatial frequency (rad/nm)", color=ink)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="y", color="#E0E6EB", linewidth=.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=grey, length=0, pad=5, labelsize=9)
    fig.text(.635, .403, "Registered trace and retrace", fontsize=12, color=ink, weight="bold")
    fig.text(.635, .365, "Scan", color=grey, fontsize=9)
    fig.text(.839, .365, "Lag (nm)", ha="right", color=grey, fontsize=9)
    fig.text(.94, .365, "r after", ha="right", color=grey, fontsize=9)
    for i, row in enumerate(subset[:4]):
        y = .317 - .044*i
        fig.text(.635, y, labels[i], color=colors[i], fontsize=10, weight="bold")
        fig.text(.839, y, f"{row['lag_nm']:+.2f}", ha="right", color=ink, fontsize=10)
        fig.text(.94, y, f"{row['r_after']:.3f}", ha="right", color=ink, fontsize=10)
    coverage = ("One surface, four conditions. Noise injection is 200 pm per pass."
                if synthetic else f"Bars show {n} of {len(rows)} scans. Curves show the first {min(4,n)}.")
    caption = coverage+" The dashed line marks the 1/7 correlation threshold."
    fig.text(.06, .04, caption, color=grey, fontsize=9)
    fig.savefig(path, dpi=160, metadata={"Software": "SiQual"})


def write(out, mode, rows, *, overwrite=False):
    out = safe_path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = summary(mode, rows)
    files = ("results.json", "afm_quality_overview.png", "summary.json")
    if any(os.path.lexists(out/name) for name in files):
        if mode != "replay" and not overwrite:
            raise ValueError("output directory already contains results; pass --overwrite to replace")
        for name in files:
            p = safe_path(out/name)
            require(p.is_file() and p.stat().st_nlink == 1, "use an empty output directory")
        prior = json.loads((out/files[-1]).read_bytes())
        require(prior.get("schema") == report["schema"] and prior.get("mode") == mode,
                "output directory belongs to a different study or mode")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        for name, data in ((files[0], dict(schema="siqual_scans/1", mode=mode, scans=rows)),
                           (files[-1], report)):
            (folder/name).write_text(json.dumps(data, allow_nan=False, sort_keys=True, indent=2)+"\n",
                                     encoding="utf-8")
        overview(rows, folder/files[1], mode == "replay")
        for name in files:
            os.replace(folder/name, out/name)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("replay", "real", "sequence"), default="replay")
    ap.add_argument("--input", nargs="+", type=Path, default=(), help="ordered files or one directory")
    ap.add_argument("--prefix", type=int, help="read only the first K files")
    ap.add_argument("--out", type=Path, help="output directory, defaults to runs/MODE")
    ap.add_argument("--workers", type=int, default=1, help="parallel replay workers (1 to 8)")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing existing results from the same mode in --out")
    args = ap.parse_args(argv)
    try:
        rows = evaluate(args.mode, args.input, args.prefix, args.workers)
        info = write(args.out or Path("runs")/args.mode, args.mode, rows, overwrite=args.overwrite)
    except (ArithmeticError, BadZipFile, EOFError, IndexError, KeyError, OSError, RuntimeError,
            TypeError, ValueError, mp.TimeoutError) as exc:
        ap.error(str(exc))
    print(json.dumps(info, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
