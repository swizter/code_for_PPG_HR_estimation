"""Frequency-specific, causal optical-motion interference cancellation at 20 Hz.

One replaceable 40:2:210 BPM log-observation per requested raw frame. No fitted
weights. For each frequency, a complex-valued ridge fit on past 8 s spectra
predicts optical motion interference from three synchronous accelerometer axes.
Two newer windows verify the transfer on data excluded from the fit.
"""
import numpy as np


FS = 20
WIN = 8 * FS
NFFT = 600   # Each positive-frequency FFT bin spans exactly 2 BPM.
GRID = np.arange(40., 211., 2.)
BINS = np.arange(6, 120)
CAND = np.arange(20, 106) - BINS[0]
NEIGHBORS = CAND[:, None] + np.r_[np.arange(-14, -5), np.arange(6, 15)]
VALID_LAGS = (8 * FS, 12 * FS)
FIT_LAGS = tuple(t * FS for t in (16, 20, 24, 28, 32, 36, 40))
KEEP = WIN + max(FIT_LAGS)
MIN_RETAIN = .025   # even perfectly predicted lines retain 2.5% optical power
WINDOW = np.hanning(WIN)
EPS = np.finfo(np.float64).tiny


def _spectrum(a):
    n = len(a)
    w = WINDOW if n == WIN else np.hanning(n)
    axis = np.arange(n) - (n - 1) / 2
    # Weighted linear detrending removes DC/slope before testing phase coherence.
    shifted = a - a[0]
    centered = shifted - np.sum(w[:, None] * shifted, axis=0) / w.sum()
    slope = np.sum((w * axis)[:, None] * centered, axis=0) / np.dot(w, axis**2)
    windowed = (centered - axis[:, None] * slope) * w[:, None]
    return np.fft.rfft(windowed, n=NFFT, axis=0)[BINS]


def _clean(now, train, audit):
    y = now[:, 0]
    power = np.abs(y)**2
    empty = np.zeros(len(y))
    if len(train) < 3 or len(audit) < 2:
        return power, empty, np.ones(len(y))
    training = np.stack(train)
    acc = training[:, :, 1:]
    ppg = training[:, :, 0]
    gram = np.einsum("wfi,wfj->fij", acc.conj(), acc)
    rhs = np.einsum("wfi,wf->fi", acc.conj(), ppg)
    scale = np.trace(gram, axis1=1, axis2=2).real
    if scale.max() <= EPS:
        return power, empty, np.ones(len(y))
    # Spectral relative ridge plus broadband noise floor for unexcited bins.
    ridge = .065 * scale + .001 * scale.max()
    for i in range(3):
        gram[:, i, i] += ridge
    beta = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
    audit = np.stack(audit)
    val_hat = np.einsum("wfi,fi->wf", audit[:, :, 1:], beta)
    val_y = audit[:, :, 0]
    val_power = np.sum(np.abs(val_y)**2, axis=0)
    val_err = np.sum(np.abs(val_y - val_hat)**2, axis=0)
    explained = 1 - val_err / np.maximum(val_power, EPS)
    # A stable transfer must predict optical phase AND amplitude out of sample.
    gate = np.clip((explained - .20) / .65, 0., 1.) * min(1., (len(train) - 2) / 3)
    a_now = now[:, 1:]
    motion = np.sum(np.abs(a_now)**2, axis=1)
    gate *= motion / np.maximum(motion + .006 * motion.max(), EPS)
    pred = np.einsum("fi,fi->f", a_now, beta)
    residual = np.abs(y - pred)**2
    # A failed prediction cannot add optical energy. Protect simultaneous HR
    # even when it cannot be separated from a phase-locked motion source.
    kept = np.clip(residual / np.maximum(power, EPS), MIN_RETAIN, 1.)
    retained = 1. - gate * (1. - kept)
    return power * retained, gate, retained


def _readout(p, confidence):
    optical = p[CAND]
    scale = optical.max()
    if scale <= EPS:
        return np.zeros(len(GRID), np.float32)
    # Local background uses an annulus 12–28 BPM away; retain broad peaks by
    # giving this correction a small exponent compared with absolute line power.
    bg = np.median(p[NEIGHBORS] / scale, axis=1)
    z = 1.15 * np.log(optical / scale + .0015) - .40 * np.log(bg + .018)
    z += .45 * np.log(GRID / 100.)
    return (confidence * (z - z.max())).astype(np.float32)


class CleanStream:
    """Independent state per continuous recording; observe at the latest sample.

    push() accepts any block length, including a single [PPG, Ax, Ay, Az] row.
    observe() neither advances the clock nor modifies a fitted physiological state.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self._raw = np.empty((0, 4))
        self._cache = {}

    def push(self, samples):
        a = np.atleast_2d(np.asarray(samples, dtype=np.float64))
        if a.ndim != 2 or a.shape[1] != 4 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Expected a nonempty block of finite [PPG, Ax, Ay, Az] rows")
        self._raw = np.concatenate((self._raw, a[-KEEP:]))[-KEEP:].copy()
        self.n += len(a)

    def _at(self, end):
        if end not in self._cache:
            offset = self.n - len(self._raw)
            start = max(0, end - WIN)
            if start < offset:
                raise RuntimeError("Past spectral window outside the causal history")
            self._cache[end] = _spectrum(self._raw[start - offset:end - offset])
        return self._cache[end]

    def observe(self, details=False):
        if not self.n:
            raise ValueError("No sensor samples received")
        self._cache = {t: v for t, v in self._cache.items() if t >= self.n - max(FIT_LAGS)}
        if self.n < 3 * FS:
            out = np.zeros(len(GRID), np.float32)
            return (out, {"raw_score": out.copy(), "gate": out.copy(),
                          "retained": np.ones_like(out)}) if details else out
        now = self._at(self.n)
        train = [self._at(self.n - lag) for lag in FIT_LAGS if self.n - lag >= WIN]
        audit = [self._at(self.n - lag) for lag in VALID_LAGS if self.n - lag >= WIN]
        cleaned, gate, retained = _clean(now, train, audit)
        conf = min(1., self.n / WIN)
        out = _readout(cleaned, conf)
        if details:
            return out, {"raw_score": _readout(np.abs(now[:, 0])**2, conf),
                         "gate": gate[CAND].astype(np.float32),
                         "retained": retained[CAND].astype(np.float32)}
        return out


def clean_frames(wave, frames):
    """wave is a sensor archive with ppg[N], acc[N,3], or an [N,4] array.

    Frame indices are zero-based and inclusive, need not begin at a whole
    second, and may have gaps. Each query sees only raw values through its frame.
    """
    if isinstance(wave, np.ndarray):
        samples = np.asarray(wave)
    else:
        ppg = np.asarray(wave["ppg"]).reshape(-1)
        acc = np.asarray(wave["acc"])
        if acc.shape != (len(ppg), 3) and acc.shape == (3, len(ppg)):
            acc = acc.T
        samples = np.column_stack((ppg, acc))
    frame = np.asarray(frames)
    if samples.ndim != 2 or samples.shape[1] != 4:
        raise ValueError("Expected raw [N,4] sensor samples")
    if frame.ndim != 1 or (len(frame) and (not np.issubdtype(frame.dtype, np.integer)
            or frame[0] < 0 or frame[-1] >= len(samples) or (frame[1:] <= frame[:-1]).any())):
        raise ValueError("Expected ascending in-range integer frame indices")
    stream = CleanStream()
    rows = np.empty((len(frame), len(GRID)), dtype=np.float32)
    start = 0
    for i, f in enumerate(frame):
        end = int(f) + 1
        stream.push(samples[start:end])
        rows[i] = stream.observe()
        start = end
    return rows
