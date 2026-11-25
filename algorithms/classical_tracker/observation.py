"""Analytic HR-grid observations for the independent 31-channel PPG/IMU frontend.

scores(x, ctx, mode) -> float32 [seconds, 86], with max 0 in each row.
Column order is the v2 cache's x/context schema, grid 40:2:210 BPM. All
constants are fixed. No fitted statistics, reference HR, or classic HR are
used. Each output depends on exactly one row of already-causal evidence.
Natural-log likelihood scores can be multiplied by the decoder evidence power.
"""
import numpy as np

GRID = np.arange(40, 211, 2, dtype=np.float32)
MODES = ("harmonic", "periodicity", "consensus")
_LOG17 = np.float32(np.log(17.0))
_I2 = np.minimum(np.rint((2 * GRID - GRID[0]) / 2).astype(np.intp), len(GRID)-1)
_IHALF = np.maximum(np.rint((GRID / 2 - GRID[0]) / 2).astype(np.intp), 0)


def _power(encoded):
    """Reverse the frontend's log1p(16*power)/log(17) spectral display map."""
    return np.expm1(_LOG17 * np.clip(encoded, 0, 1.5)) / 16


def _peaknorm(a):
    return a / np.maximum(a.max(axis=1, keepdims=True), 1.e-8)


def _logscore(a, floor, exponent):
    # Keep an absolute floor. Weak, nearly flat measurements should contribute
    # little to a recursive filter, even when one bin is a local maximum.
    value = exponent * np.log(np.maximum(a, 0.) + floor)
    return value - value.max(axis=1, keepdims=True)


def _spectral(x, c):
    # Use the same physical power units at f and 2f within each sensor view.
    # The ranges of independently peak-normalized raw and projected spectra
    # do not convey how much physical energy regression removed.
    lost = 1 - np.clip(c[:, 4:5], 0, 1)
    motion = -np.expm1(-np.clip(c[:, 3:4], 0, 8) ** 2)
    projected_share = .42 + .43 * motion
    fund = np.zeros(x.shape[:2], np.float32)
    overtone = np.zeros_like(fund)
    imu = np.zeros_like(fund)
    raw = np.zeros_like(fund)
    projected = np.zeros_like(fund)
    for start, weight in ((0, .26), (5, .48), (10, .26)):
        r, p, m, r2, p2 = (_power(x[:, :, start+i]) for i in range(5))
        raw += weight * r
        projected += weight * p
        fund += weight * ((1-projected_share) * r + projected_share * p)
        overtone += weight * ((1-projected_share) * r2 + projected_share * p2)
        imu += weight * m

    # A strong second harmonic helps only if the fundamental has some power.
    template = fund + .90 * np.sqrt(fund * overtone)
    half = (1-projected_share)*_power(x[:, :, 15]) + projected_share*_power(x[:, :, 16])
    # A putative harmonic cannot count both the f/2 line and f as evidence
    # for f. Suppress f only to the extent that f/2 dominates optical power.
    octave = np.maximum(half - fund, 0) / (.15 + half + fund)
    template /= 1 + 1.8 * octave

    # Penalize coincidence most when motion projects strongly out of the
    # time signal AND the optical line's relative prominence is reduced.
    reduction = np.maximum(raw-projected, 0) / (.1 + raw + projected)
    related = np.maximum(imu, .25 * np.maximum(
        imu[:, _I2] * (GRID <= 105), imu[:, _IHALF] * (GRID >= 80)))
    motion_penalty = 1 + motion * related * (.28 + 3.4*lost + 2.8*reduction)
    return template / motion_penalty, motion_penalty


def _pulse(x, c):
    # Both signs of the PPG can carry clean systolic edges. An agreement
    # term rewards two similar interval votes without requiring both.
    short = np.maximum(x[:,:,19], x[:,:,20])
    long = np.maximum(x[:,:,21], x[:,:,22])
    intervals = .27*short + .28*long + .45*np.sqrt(short*long)

    # Pair interval similarity and phase coherence *within* the same edge
    # polarity. Phase alone often supports exact multiples of the pulse rate.
    raw_shape = np.maximum(np.sqrt(x[:,:,23]*x[:,:,24]), np.sqrt(x[:,:,25]*x[:,:,26]))
    clean_shape = np.maximum(np.sqrt(x[:,:,27]*x[:,:,28]), np.sqrt(x[:,:,29]*x[:,:,30]))
    motion = -np.expm1(-np.clip(c[:,3:4],0,8)**2)
    mix = .40 + .32*motion
    shape = (1-mix)*raw_shape + mix*clean_shape

    # Autocorrelation at the candidate beat period; a strong positive value
    # corroborates timing but does not by itself resolve a factor-of-two alias.
    acf = np.maximum(0, (1-mix)*x[:,:,17] + mix*x[:,:,18])
    timing = (.53*intervals + .47*shape) * (.52 + .98*acf)
    phase = (1-mix)*np.maximum(x[:,:,24],x[:,:,26]) + mix*np.maximum(x[:,:,28],x[:,:,30])
    cycle = acf * (.18 + .82*phase)
    return timing, cycle


def _credibility(a, scale):
    """Amplitude and contrast; a constant or absent view carries no vote."""
    gap = a.max(axis=1,keepdims=True) - a.mean(axis=1,keepdims=True)
    return np.clip(gap / scale, 0., 1.)


def scores(x, ctx, mode):
    """Return centered natural-log scores, with shape [T,86]; no frame history.

    harmonic: multispectral fundamental/overtone allocation with selective
    IMU suppression. periodicity: beat intervals and shape/phase consensus,
    corroborated by autocorrelation, with a small spectrally guided fallback
    only when timing is diffuse. consensus: pairwise optical/interval/cycle
    products; one bad view cannot veto two other concordant observations.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {MODES}")
    x = np.asarray(x)
    c = np.asarray(ctx, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (len(GRID),31) or c.shape != (len(x),10):
        raise ValueError("Expected x[T,86,31] and context[T,10]")
    if not len(x): return np.empty((0,len(GRID)),np.float32)
    # Cap intermediate allocations when called on very long complete records.
    if len(x)>512:
        return np.concatenate([scores(x[i:i+512],c[i:i+512],mode) for i in range(0,len(x),512)])
    x = x.astype(np.float32,copy=False)
    spectral, penalty = _spectral(x,c)
    if mode=="harmonic":
        result = _logscore(spectral,.003,1.55)
    else:
        timing, cycle = _pulse(x,c)
        if mode=="periodicity":
            support = _credibility(timing,.48)
            # Optical fallback tapers away as the beat view becomes clear.
            result = _logscore(timing+.20*(1-support)*spectral,.009,2.15) - .40*np.log(penalty)
            result -= result.max(1,keepdims=True)
        else:
            a = _peaknorm(spectral)*_credibility(spectral,.75)
            b = _peaknorm(timing)*_credibility(timing,.48)
            d = _peaknorm(cycle)*_credibility(cycle,.40)
            # Pairwise model averaging tolerates one missing/incorrect view;
            # a weak single-view term keeps evidence when only one is available.
            joint = a*b + .70*a*d + .35*b*d + .10*a + .07*b + .025*d
            result = _logscore(joint,.007,1.55)
    # A causal session may start with only a small fraction of the longest
    # window observed. Reduce the confidence rather than invent a default HR.
    return (result * np.sqrt(c[:,9:10].clip(0,1))).astype(np.float32,copy=False)

