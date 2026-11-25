"""Paper-based JOSS, IEEE TBME 2015. One-sided arithmetic for real sensor inputs.

Inputs are contiguous samples starting at time zero. Each block of eight seconds
ends at an integer second. No target values, subject names or future data enter
this module. See README.md for the implementation decisions.
"""
from functools import lru_cache

import numpy as np
from scipy.fft import irfft, rfft
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.signal import butter, find_peaks, sosfilt, sosfilt_zi


NFFT = 1024
RIDGE = np.sqrt(1e-10)  # the published MFOCUSS.m denominator uses sqrt(lambda)
PRUNE = 1e-4


def _joint_power(block):
    """Compute |X|² after four regularized row-weighted minimum norm solves."""
    length = len(block)
    sd = block.std(axis=0, ddof=1)
    y = np.divide(block - block.mean(0), sd, out=np.zeros_like(block), where=sd > 1e-12)
    # For a complete Fourier dictionary, Phi Phi^H = NFFT I.
    coef = rfft(y, n=NFFT, axis=0) / (NFFT + RIDGE)
    for _ in range(3):
        weight = np.mean(np.abs(coef)**2, axis=1)**0.6  # 1 - p/2, p = 0.8
        weight[weight <= PRUNE] = 0.0
        if not np.any(weight):
            return np.zeros_like(weight[:, None] * sd[None, :])
        # Phi diag(weight) Phi^H is real symmetric Toeplitz. The one-sided
        # weights represent both a frequency and its conjugate counterpart.
        col = NFFT * irfft(weight, n=NFFT)[:length]
        col[0] += RIDGE
        gram = toeplitz(col)
        inverse_y = cho_solve(cho_factor(gram, check_finite=False),
                              y, check_finite=False)
        coef = weight[:, None] * rfft(inverse_y, n=NFFT, axis=0)
    return np.abs(coef)**2


@lru_cache(maxsize=96)
def _prediction_weights(length, smooth):
    # The next sample is missing. Solve the Whittaker penalized least-squares
    # system (second differences) and retain its linear extrapolation weights.
    size = length + 1
    d = np.diff(np.eye(size), n=2, axis=0)
    measured = np.r_[np.ones(length), 0.]
    normal = np.diag(measured) + smooth * d.T @ d
    rhs = np.eye(size)[-1]
    return np.linalg.solve(normal, rhs)[:-1]


def _predict(history, span, smooth):
    h = np.asarray(history[-span:], dtype=float)
    if len(h) == 1:
        return float(h[-1])
    return float(_prediction_weights(len(h), smooth) @ h)


def estimate_diagnostics(ppg, acc, fs=20):
    """Return endpoint seconds, output BPM, and per-window spectral/tracker data."""
    fs = float(fs)
    optical = np.asarray(ppg, dtype=float)
    if optical.ndim == 2:
        optical = optical[:, 0]  # original JOSS uses one optical channel
    a = np.asarray(acc, dtype=float)
    if optical.ndim != 1 or a.shape != (len(optical), 3):
        raise ValueError("expected PPG length N and accelerometry N x 3")
    x = np.column_stack((optical, a))
    if not np.isfinite(x).all():
        raise ValueError("segment/reset at missing samples before inference")
    if fs > 25:
        # Downsample onto the original paper's 25 Hz axis using only past samples.
        target = 25
        count = int(np.floor(len(x) * target / fs))
        x = x[np.floor(np.arange(count) * fs / target).astype(int)]
        fs = float(target)
    if fs != int(fs) or fs <= 8:
        raise ValueError("this adapter requires an integer grid above 8 Hz")
    fs = int(fs)
    ends = np.arange(8, len(x)//fs + 1, 2)
    hr = np.full(len(ends), np.nan)
    info = {key: np.full(len(ends), np.nan) for key in
            ("top1","top2","top3","ppg_top1","held","discovery","kurtosis","selected_bin","tracker_state")}
    if len(ends) == 0:
        return ends, hr, info
    sos = butter(2, [0.4, 4.0], fs=fs, btype="bandpass", output="sos")
    initial = sosfilt_zi(sos)[:, :, None] * x[0]
    x, _ = sosfilt(sos, x, axis=0, zi=initial)
    bpm_per_bin = 60.0 * fs / NFFT
    grid = bpm_per_bin * np.arange(NFFT//2 + 1)
    init_bins = np.flatnonzero((grid >= 48) & (grid <= 150))
    band = (grid >= 24) & (grid <= 240)
    # Preserve the widths in BPM on a native 20 Hz input.
    d1, d2, d3 = np.floor(np.array([15,25,30]) * (25/fs) + 0.5).astype(int)
    history = []
    trap = 0
    for i, end in enumerate(ends):
        power = _joint_power(x[(end-8)*fs:end*fs])
        clean = power[:, 0] - power[:, 1:].max(axis=1)
        clean[~band] = 0
        clean[clean < max(0., np.max(clean)/4)] = 0
        peaks = find_peaks(clean)[0]
        peaks = peaks[np.argsort(-clean[peaks], kind="stable")]
        for rank, peak in enumerate(peaks[:3], start=1):
            info[f"top{rank}"][i] = grid[peak]
        raw = power[init_bins, 0]
        if np.max(raw) > 0:
            info["ppg_top1"][i] = grid[init_bins[np.argmax(raw)]]
        deviation = raw - np.mean(raw)
        second = np.mean(deviation**2)
        kurtosis = np.mean(deviation**4)/second**2 if second > 0 else 0
        info["kurtosis"][i] = kurtosis
        info["discovery"][i] = 0
        if not history:
            info["tracker_state"][i] = 0  # not yet initialized
            if kurtosis <= 10:
                continue
            loc = int(init_bins[np.argmax(raw)])
            info["held"][i] = 0
            info["tracker_state"][i] = 1
        else:
            prev = history[-1]
            near = peaks[np.abs(peaks-prev) <= d1][:3]
            if len(near):
                distance = np.abs(near-prev)
                ties = near[distance == distance.min()]
                if len(ties) == 1:
                    loc = int(ties[0])
                else:
                    trend = _predict(history, 10, 5)
                    loc = int(ties[np.argmin(abs(ties-trend))])
            else:
                wide = peaks[np.abs(peaks-prev) <= d2]
                loc = int(wide[0]) if len(wide) else prev
            if abs(loc-prev)*bpm_per_bin > 12:
                loc = prev
            trap = trap+1 if loc==prev else 0
            info["tracker_state"][i] = 2
            if trap > 3:
                pred = int(np.clip(np.floor(_predict(history,30,20)+0.5),
                                   np.flatnonzero(band)[0],np.flatnonzero(band)[-1]))
                options = peaks[np.abs(peaks-pred) <= d3]
                loc = int(options[0]) if len(options) else pred
                info["discovery"][i] = 1
                info["tracker_state"][i] = 3 if len(options) else 4
                if loc != prev:
                    trap = 0
            info["held"][i] = float(loc == prev)
        history.append(loc)
        info["selected_bin"][i] = loc
        hr[i] = grid[loc]
    return ends, hr, info


def estimate(ppg, acc, fs=20):
    ends, hr, _ = estimate_diagnostics(ppg, acc, fs)
    return ends, hr

