"""Fixed analytic alternatives for persistent ambiguity, at 1 Hz on 40:2:210 BPM.

Path scores are discounted max-plus evidence, not normalized probabilities.
A path can advance by at most 6 BPM/s. Likelihood deficits are clipped at 2.5
natural log units each second. The winning path can change anywhere on the grid
when another continuously tracked path overtakes it. No forced reacquisition,
optical-quality injection, or lagged/offline backtrace is used.
"""
import ctypes as ct
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from . import decoder as base
else:
    import decoder as base


PATH_MODES = ("path14", "path35", "path70", "path105")
MODES = PATH_MODES
HALF_LIFE = {"path14": 14., "path35": 35., "path70": 70., "path105": 105.}
COST = (.0, .45, 1.20, 2.25)


@lru_cache(maxsize=1)
def _library():
    src = Path(__file__).resolve().with_name("path_core.c")
    cc = shlex.split(os.environ.get("CC", ""), posix=os.name != "nt") or [
        next((path for name in ("cc", "gcc", "clang") if (path := shutil.which(name))), "cc")
    ]
    flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fno-fast-math", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    digest = hashlib.sha256(src.read_bytes() + repr((cc, flags, sys.platform)).encode()).hexdigest()[:16]
    folder = src.parent / ".decoder_build"
    folder.mkdir(exist_ok=True)
    target = folder / ("path_" + digest + (".dll" if os.name == "nt" else ".so"))
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            artifact = Path(tmp) / target.name
            run = subprocess.run([*cc, *flags, str(src), "-o", str(artifact), "-lm"],
                                 capture_output=True, text=True, check=False)
            if run.returncode:
                raise RuntimeError("Compiling the HR path decoder failed: " + run.stderr[-800:])
            try:
                os.replace(artifact, target)
            except PermissionError:
                if not target.exists():
                    raise
    lib = ct.CDLL(str(target))
    lib.cd_bytes.argtypes = []
    lib.cd_bytes.restype = ct.c_size_t
    lib.cd_init.argtypes = [ct.c_void_p, ct.c_int]
    lib.cd_init.restype = None
    lib.cd_push.argtypes = [ct.c_void_p, base.PTR, ct.c_double]
    lib.cd_push.restype = ct.c_double
    lib.cd_run.argtypes = [ct.c_void_p, base.PTR, base.PTR, ct.c_size_t, base.PTR]
    lib.cd_run.restype = None
    return lib


class _PathNumpy:
    def __init__(self, mode):
        self.alpha = .5 ** (1 / HALF_LIFE[mode])
        self.score = None
        self.last = np.nan

    def step(self, z, q):
        hi = z.max()
        valid = q > 0 and np.isfinite(hi) and hi - z.min() > 1e-10
        if self.score is None:
            if not valid:
                return np.nan
            predicted = np.zeros(base.N)
        else:
            old = self.alpha * self.score
            predicted = old.copy()
            for d, cost in enumerate(COST[1:], start=1):
                np.maximum(predicted[d:], old[:-d] - cost, out=predicted[d:])
                np.maximum(predicted[:-d], old[d:] - cost, out=predicted[:-d])
        if valid:
            predicted += q * np.maximum(-2.5, z - hi)
        self.score = predicted - predicted.max()
        if valid:
            j = int(np.argmax(self.score >= -1e-11))
            offset = 0.
            if 0 < j < base.N - 1:
                left, centre, right = self.score[j - 1:j + 2]
                curvature = 2 * centre - left - right
                if curvature > 1e-10:
                    offset = np.clip((right - left) / curvature, -1., 1.)
            self.last = float(base.GRID[j] + offset)
        return self.last


class PathTracker(base.Tracker):
    """Streaming state; step() and update_batch() share the same recurrence."""
    def __init__(self, mode="path14", *, backend="auto"):
        if mode not in PATH_MODES:
            raise ValueError(f"Unknown path mode {mode!r}, choose one of {PATH_MODES}")
        if backend not in {"auto", "c", "numpy"}:
            raise ValueError("backend must be auto, c, or numpy")
        self.mode = mode
        self._lib = None
        if backend == "c" or (backend == "auto" and os.name != "nt"):
            try:
                self._lib = _library()
            except (OSError, RuntimeError):
                if backend == "c":
                    raise
        self.backend = "c" if self._lib else "numpy"
        self.reset()

    def reset(self):
        if self._lib:
            self._state = ct.create_string_buffer(self._lib.cd_bytes())
            self._lib.cd_init(self._state, PATH_MODES.index(self.mode))
        else:
            self._state = _PathNumpy(self.mode)


def decode_path(logits, mode="path14", quality=None, *, backend="auto"):
    """New independent recording, one causal endpoint per input second."""
    return PathTracker(mode, backend=backend).update_batch(logits, quality)
