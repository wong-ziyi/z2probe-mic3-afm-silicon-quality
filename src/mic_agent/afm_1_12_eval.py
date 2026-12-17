"""Evaluator-side projection, split firewall and isolated scoring for SiQual.

The process boundary protects against accidental information flow through the
Python heap, imports, environment or wire format. Like mic_agent.evaluator this
is for audited policies, not an OS security boundary against hostile native code.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import socket
import struct
import subprocess
import time
import sys
import tempfile

import numpy as np

from .nhf_1_12_io import is_sealed_heldout_path, load_nhf_scan

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/challenges_2026/1.12"
CATALOG = DATA / "index/metadata_catalog.csv"
CATALOG_SHA256 = "f94aee63afa628699b0a71b90aae1f7dbbae9d1a2eecc89685516c22df1cbcce"
SCORERS = ("afm_1_12_baselines", "siqual_1_12")
IMAGES = ("f", "b", "error", "deflection", "baseline", "x", "y", "z")
SCALARS = ("pixel_nm", "line_hz")
TIMEOUT = 30.0


def public_seed(index: int) -> int:
    """No raw seed outside the two public pools, including via bool or float."""
    if type(index) is int and (2000 <= index < 2050 or 5000 <= index < 6000):
        return index
    raise PermissionError("outside development pools")


def catalog(split="dev"):
    if split not in ("dev", "sealed_heldout"):
        raise ValueError("unknown split")
    content = CATALOG.read_bytes()
    if hashlib.sha256(content).hexdigest() != CATALOG_SHA256:
        raise PermissionError("metadata catalog changed")
    rows = csv.DictReader(content.decode().splitlines())
    return sorted((r for r in rows if r["split"] == split),
                  key=lambda r: (r["session"], r["created_utc"], int(r["scan_index"])))


def load_dev(path):
    """Only a regular, unique, registered development file with pinned bytes."""
    p = Path(path).absolute()
    rows = {r["filename"]: r for r in catalog()}
    if (p.name not in rows or p != DATA / "raw/dev" / p.name
            or is_sealed_heldout_path(p) or p.resolve() != p or p.stat().st_nlink != 1):
        raise PermissionError("not a canonical development scan")
    if hashlib.sha256(p.read_bytes()).hexdigest() != rows[p.name]["sha256"]:
        raise PermissionError("dev scan changed")
    return load_nhf_scan(p)


def observation(scan):
    """Project onto measured arrays in nm. No file, probe, split or target IDs."""
    m = scan.metadata
    scale = m.deflection_sensitivity_m_per_v * 1e9
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("bad deflection sensitivity")
    result = dict(f=scan.topography_forward * 1e9, b=scan.topography_backward * 1e9,
                  pixel_nm=m.pixel_size_nm[0], line_hz=m.scan_line_rate_hz)
    for key, name in (("error", "Z-Controller In"), ("deflection", "Deflection"),
                      ("baseline", "WaveMode Baseline")):
        result[key] = scan.forward[name].data * scale
    for axis in "xyz":
        result[axis] = scan.forward["Position " + axis.upper()].data * 1e9
    for axis in "xy":
        result[axis] -= result[axis].mean()
    if scan.free_wave is not None:
        result["wave"] = scan.free_wave.ravel() * scale
    return result


def score_prefix(scans, k, summarize):
    """The callback has no handle on future items, even during grouping."""
    if type(k) is not int or not 1 <= k <= len(scans):
        raise ValueError("prefix length")
    return summarize(tuple(scans[:k]))


class NonfiniteObservation(FloatingPointError):
    """A numerical acquisition failure, distinct from an invalid wire schema."""


def _encode(obs):
    if type(obs) is not dict or not {"f", "b", *SCALARS} <= obs.keys() or (
            obs.keys() - {*IMAGES, "wave", *SCALARS}):
        raise ValueError("unexpected observation fields")
    header = {}
    for key in SCALARS:
        v = obs[key]
        if type(v) not in (float, int, np.float32, np.float64) or (np.isfinite(v) and v <= 0):
            raise ValueError("bad scale")
        header[key] = float(v)
    chunks = []
    for key in (*IMAGES, "wave"):
        if key not in obs:
            continue
        a = obs[key]
        if type(a) is not np.ndarray or a.dtype.kind not in "iuf" or a.dtype.itemsize > 8:
            raise ValueError("bad observation array")
        if key == "wave":
            if a.ndim != 1 or not 8 <= a.size <= 65536:
                raise ValueError("bad waveform")
        elif a.ndim != 2 or a.shape != obs["f"].shape or min(a.shape) < 8 or max(a.shape) > 2048:
            raise ValueError("bad scan dimensions")
        header[key] = a.shape
        chunks.append(a.astype("<f8", copy=False).tobytes())
    if not all(np.isfinite(x).all() for x in obs.values()):
        raise NonfiniteObservation("nonfinite acquisition")
    return json.dumps(header, allow_nan=False).encode() + b"\n", chunks


# One exact set drives both admission and eager imports. A package name
# does not grant access to arbitrary submodules via "from package import x".
POLICY_MODULES = (
    "__future__", "math", "statistics", "typing", "dataclasses",
    "numpy", "numpy.fft", "numpy.linalg", "scipy", "scipy.ndimage",
    "scipy.signal", "scipy.stats", "scipy.fft", "scipy.optimize",
    "scipy.linalg", "scipy.special", "scipy.interpolate", "scipy.spatial",
)
POLICY_SYMBOLS = {
    "__future__": ("annotations",),
    "dataclasses": ("dataclass", "field", "replace"),
    "typing": ("Any", "Callable", "Mapping", "Sequence"),
    "math": ("pi", "sqrt", "exp", "log"),
    "statistics": ("mean", "median"),
    "numpy": ("ndarray",),
    "scipy.ndimage": ("gaussian_filter", "laplace", "shift"),
}


def audit_policy(source):
    """Allow only numerical libraries and pure helpers. Reject dynamic loaders."""
    denied = {"open", "exec", "eval", "compile", "globals", "locals", "vars", "getattr",
              "setattr", "delattr", "breakpoint", "input", "load", "save", "fromfile",
              "tofile", "memmap", "loadtxt", "genfromtxt", "savetxt", "ctypes", "ctypeslib",
              "os", "sys", "importlib", "subprocess", "pickle", "inspect"}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [node.module] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
            if getattr(node, "level", 0) or any(n not in POLICY_MODULES for n in names):
                raise PermissionError("policy import")
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (f"{node.module}.{alias.name}" not in POLICY_MODULES
                            and alias.name not in POLICY_SYMBOLS.get(node.module, ())):
                        raise PermissionError("policy submodule or symbol")
            if any(a.name in denied or a.name == "*"
                   for a in node.names):
                raise PermissionError("policy alias")
        name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", "")
        if name.startswith("__") or name in denied:
            raise PermissionError("policy capability")
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            if any(t in str(node.value).lower() for t in
                   ("sealed_heldout", "true_surface", "true_tip", "true_noise", "_twin", "_salt")):
                raise PermissionError("policy references evaluator data")


# Starts via exec, never fork with an evaluator heap. No repo on sys.path.
# Source is already audited. Public messages use JSON and raw float64, never pickle.
_CHILD = "import " + ", ".join(POLICY_MODULES) + r"""
import socket, json, sys, types, struct
import numpy as np
stream = socket.socket(fileno=int(sys.argv[1])).makefile("rwb")
sources = json.loads(stream.readline())
def guard(event, args):
    if event == "open" or event.startswith(("os.", "subprocess.", "socket.", "ctypes.dlopen")):
        raise PermissionError("I/O disabled in scorer")
sys.addaudithook(guard)
policies = {}
for key, source in sources.items():
    mod = types.ModuleType(key)
    sys.modules[key] = mod
    exec(compile(source, key, "exec"), mod.__dict__)
    policies[key] = mod.score
def numeric(value):
    if isinstance(value, dict):
        return {k: numeric(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [numeric(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value
for line in stream:
    req_id = int(line)
    obs = json.loads(stream.readline())
    for key, shape in obs.items():
        if isinstance(shape, list):
            raw = stream.read(8 * int(np.prod(shape)))
            obs[key] = np.frombuffer(raw, dtype="<f8").reshape(shape)
    answer = {}
    for key, fn in policies.items():
        try:
            answer[key] = numeric(fn(dict(obs)))
        except ArithmeticError:
            answer[key] = None
    data = json.dumps(dict(req_id=req_id, answer=answer), allow_nan=False).encode()
    stream.write(struct.pack("!I", len(data)) + data)
    stream.flush()
"""


class Scorer:
    """Persistent child for a fixed set of reviewed scorers. Call as a context manager."""

    def __init__(self, *names):
        if not names or not set(names) <= set(SCORERS):
            raise PermissionError("unknown scorer")
        sources = {}
        for name in names:
            source = Path(__file__).with_name(name + ".py").read_text()
            audit_policy(source)
            sources[name] = source
        self._names = set(names)
        self._req = 0
        self._cwd = tempfile.TemporaryDirectory()
        self._wire, child = socket.socketpair()
        self._wire.settimeout(30)
        try:
            with child:
                fd = child.fileno()
                self._proc = subprocess.Popen(
                    [sys.executable, "-I", "-B", "-c", _CHILD, str(fd)],
                    cwd=self._cwd.name, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    pass_fds=(fd,), env={k: "1" for k in
                                        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
            self._wire.sendall(json.dumps(sources).encode() + b"\n")
        except BaseException:
            self._wire.close()
            if hasattr(self, "_proc"):
                self._proc.kill()
                self._proc.wait()
            self._cwd.cleanup()
            raise

    def __enter__(self):
        return self

    def _remaining(self, deadline):
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("scorer deadline")
        self._wire.settimeout(seconds)

    def _read(self, size, deadline):
        data = bytearray()
        while len(data) < size:
            self._remaining(deadline)
            chunk = self._wire.recv(size - len(data))
            if not chunk:
                raise RuntimeError("premature end of scorer response")
            data.extend(chunk)
        return data

    def __call__(self, obs):
        header, chunks = _encode(obs)
        self._req += 1
        deadline = time.monotonic() + TIMEOUT
        try:
            for data in [str(self._req).encode() + b"\n" + header, *chunks]:
                self._remaining(deadline)
                self._wire.sendall(data)
            size, = struct.unpack("!I", self._read(4, deadline))
            if not 0 < size <= 2**20:
                raise ValueError("invalid scorer frame")
            obj = json.loads(self._read(size, deadline))
            if (type(obj) is not dict or set(obj) != {"req_id", "answer"}
                    or type(obj["req_id"]) is not int or obj["req_id"] != self._req
                    or type(obj["answer"]) is not dict or set(obj["answer"]) != self._names):
                raise ValueError("mismatched scorer response")
            json.dumps(obj, allow_nan=False)
            return obj["answer"]
        except BaseException:
            self._wire.close()
            self._proc.kill()
            raise

    def __exit__(self, *exc):
        self._wire.close()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        finally:
            self._cwd.cleanup()
