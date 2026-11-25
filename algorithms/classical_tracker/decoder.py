"""Causal 1 Hz tracking on the fixed 40:2:210 BPM grid. One Tracker per recording.

Natural-log spectral scores need no rowwise scaling. A quality of zero or a flat
row carries no evidence. Before the first informative row, outputs are NaN.
After startup, filters hold their last reading during missing observations and
the probabilistic filters diffuse their internal distributions once per second.
The instant control emits NaN on every missing observation.
"""
import ctypes as ct
import hashlib
import os
from collections import deque
from functools import lru_cache
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np


MODES = ("instant", "median5", "diffuse", "relock", "steady")
GRID = np.arange(40., 211., 2.)
GRID.setflags(write=False)
N = GRID.size
BAND_KERNEL = np.ones(5)
PTR = ct.POINTER(ct.c_double)
# slow/fast SD (BPM/s), slow->fast, fast->slow, jump, evidence power,
# soft likelihood floor, confirmation seconds, reset probability mass
PARAMS = {
    "diffuse": (2.4, 2.4, .025, .24, .035, .65, .008, 0, 0.),
    "relock": (1.2, 4.2, .025, .24, .009, .68, .012, 3, .42),
    "steady": (.8, 3., .012, .30, .003, .46, .020, 5, .32),
}


@lru_cache(maxsize=1)
def _native():
    src = Path(__file__).resolve().with_name("decoder_core.c")
    compiler = shlex.split(os.environ.get("CC", ""), posix=os.name != "nt")
    if not compiler:
        compiler = [next((path for name in ("cc", "gcc", "clang")
                          if (path := shutil.which(name))), "cc")]
    flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fno-fast-math",
             "-shared"]
    ext = ".dll" if os.name == "nt" else ".so"
    if os.name != "nt":
        flags.append("-fPIC")
    digest = hashlib.sha256(src.read_bytes() + repr((sys.platform, compiler, flags)).encode()).hexdigest()[:16]
    folder = src.parent / ".decoder_build"
    folder.mkdir(exist_ok=True)
    target = folder / ("decoder_" + digest + ext)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            temp_target = Path(tmp) / target.name
            run = subprocess.run([*compiler, *flags, str(src), "-o", str(temp_target), "-lm"],
                                 capture_output=True, text=True, check=False)
            if run.returncode:
                raise RuntimeError("Compiling the HR decoder failed: " + run.stderr[-800:])
            try:
                os.replace(temp_target, target)
            except PermissionError:
                if not target.exists():
                    raise
    lib = ct.CDLL(str(target))
    lib.cd_bytes.argtypes = []
    lib.cd_bytes.restype = ct.c_size_t
    lib.cd_init.argtypes = [ct.c_void_p, ct.c_int]
    lib.cd_init.restype = None
    lib.cd_push.argtypes = [ct.c_void_p, PTR, ct.c_double]
    lib.cd_push.restype = ct.c_double
    lib.cd_run.argtypes = [ct.c_void_p, PTR, PTR, ct.c_size_t, PTR]
    lib.cd_run.restype = None
    return lib


def _kernel(sd):
    radius = int(np.ceil(3 * sd / 2))
    k = np.exp(-.5 * (2 * np.arange(-radius, radius + 1) / sd) ** 2)
    return k, np.convolve(np.ones(N), k, "same")


def _diffuse(bank, kernel):
    weights, norm = kernel
    return np.convolve(bank / norm, weights, "same")


def _centre(p):
    masses = np.convolve(p, BAND_KERNEL, "same")
    idx = int(np.argmax(masses >= masses.max() * (1 - 1e-12)))
    window = slice(max(0, idx - 2), min(N, idx + 3))
    return float(np.dot(GRID[window], p[window]) / p[window].sum())


class _NumpyState:
    def __init__(self, mode):
        self.mode = mode
        self.last = np.nan
        self.history = deque(maxlen=5)
        self.streak = 0
        self.alt = np.nan
        if mode in PARAMS:
            slow, fast, self.sf, self.fs, self.jump, self.power, self.floor, self.confirm, self.reset_share = PARAMS[mode]
            self.slow_kernel = _kernel(slow)
            self.fast_kernel = _kernel(fast)

    def step(self, z, q):
        mx = z.max()
        has = q > 0 and np.isfinite(mx) and mx - z.min() > 1e-10
        if has:
            lz = np.maximum(-60., z - mx)
            obs = np.exp(lz)
            obs /= obs.sum()
            raw = _centre(obs)
        else:
            raw = np.nan
        if self.mode == "instant":
            return raw
        if self.mode == "median5":
            if has:
                self.history.append(raw)
                self.last = float(np.median(self.history))
            return self.last
        if np.isnan(self.last):
            if has:
                self.s, self.f = .85 * obs, .15 * obs
                self.last = raw
            return self.last
        prior_s = _diffuse((1 - self.sf) * self.s + self.fs * self.f, self.slow_kernel)
        prior_f = _diffuse(self.sf * self.s + (1 - self.fs) * self.f, self.fast_kernel)
        jump = self.jump * q if has else 0.
        prior_s *= 1 - jump
        prior_f = (1 - jump) * prior_f + jump / N
        evidence = 1.
        if has:
            evidence = self.floor + (1 - self.floor) * np.exp(self.power * q * lz)
        if self.confirm and has and q >= .35 and abs(raw - self.last) > 14 + 1e-10:
            prev = lz[np.abs(GRID - self.last) <= 6 + 1e-10].max()
            new = lz[np.abs(GRID - raw) <= 6 + 1e-10].max()
            if new - prev >= .70 - 1e-10:
                self.streak = self.streak + 1 if self.streak and abs(raw - self.alt) <= 8 + 1e-10 else 1
                self.alt = raw
            else:
                self.streak = 0
            if self.streak >= self.confirm:
                boost = self.reset_share * q
                band = np.abs(GRID - raw) <= 8 + 1e-10
                prior_s *= 1 - boost
                prior_f *= 1 - boost
                prior_f[band] += boost * obs[band] / obs[band].sum()
                self.streak = 0
        else:
            self.streak = 0
        self.s, self.f = prior_s * evidence, prior_f * evidence
        total = self.s + self.f
        norm = total.sum()
        self.s /= norm
        self.f /= norm
        if has:
            self.last = _centre(total)
        return self.last


def _check_scores(z, single):
    z = np.ascontiguousarray(z, dtype=np.float64)
    if (single and z.shape != (N,)) or (not single and (z.ndim != 2 or z.shape[1] != N)):
        raise ValueError("Expected 86 log scores per second on the 40:2:210 BPM grid")
    if np.isnan(z).any() or np.isposinf(z).any():
        raise ValueError("Use quality=0 for a missing row, or -inf for an excluded bin")
    return z


def _quality_stream(q, length):
    if q is None:
        return np.ones(length)
    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 0:
        q = np.full(length, float(q))
    if q.shape != (length,) or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("Expected one finite quality in [0,1] per second")
    return np.ascontiguousarray(q)


class Tracker:
    """Reset on new recording. Interleave step() and update_batch() as needed."""
    def __init__(self, mode="relock", *, backend="auto"):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}, choose one of {MODES}")
        if backend not in {"auto", "c", "numpy"}:
            raise ValueError("backend must be auto, c, or numpy")
        self.mode = mode
        self._lib = None
        if backend == "c" or (backend == "auto" and os.name != "nt"):
            try:
                self._lib = _native()
            except (OSError, RuntimeError):
                if backend == "c":
                    raise
        self.backend = "c" if self._lib else "numpy"
        self.reset()

    def reset(self):
        if self._lib:
            self._state = ct.create_string_buffer(self._lib.cd_bytes())
            self._lib.cd_init(self._state, MODES.index(self.mode))
        else:
            self._state = _NumpyState(self.mode)

    def step(self, logits, quality=1.):
        z = _check_scores(logits, True)
        q = 1. if quality is None else float(quality)
        if not 0 <= q <= 1:
            raise ValueError("quality must be in [0,1]")
        if self._lib:
            return self._lib.cd_push(self._state, z.ctypes.data_as(PTR), q)
        return self._state.step(z, q)

    def update_batch(self, logits, quality=None):
        z = _check_scores(logits, False)
        q = _quality_stream(quality, len(z))
        out = np.empty(len(z))
        if self._lib:
            self._lib.cd_run(self._state, z.ctypes.data_as(PTR), q.ctypes.data_as(PTR),
                             len(z), out.ctypes.data_as(PTR))
        else:
            for i, (row, confidence) in enumerate(zip(z, q)):
                out[i] = self._state.step(row, confidence)
        return out


def decode(logits, mode="relock", quality=None, *, backend="auto"):
    """Decode one continuous session, preserving the full second-level time axis."""
    return Tracker(mode, backend=backend).update_batch(logits, quality)
