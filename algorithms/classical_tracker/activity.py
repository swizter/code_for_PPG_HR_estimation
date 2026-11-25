"""Causal activity-conditioned broad rate prior. No labels, subject ID, or fitted weights.

Input observation scores are the raw optical analytic scores, before adding
this prior and before tracking. Time is uniform 1 Hz. Reset per recording.
Calling prior on a full session is the same recurrence as Activity.step.
"""
import numpy as np

GRID = np.arange(40., 211., 2., dtype=np.float64)
_NEAR = np.abs(GRID[:, None]-GRID[None, :]) <= 8.
_FAR = np.abs(GRID[:, None]-GRID[None, :]) >= 16.
_ZERO = np.zeros(len(GRID), dtype=np.float32)
_REST_DECAY = np.exp(-1./1300.)
_RISE = -np.expm1(-1./22.)
_FALL = -np.expm1(-1./75.)


def _ramp(x, a, b):
    return min(1., max(0., (x-a)/(b-a)))


class Activity:
    """One continuous session at 1 Hz; use only pre-prior optical observations."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.hist = np.zeros(len(GRID), dtype=np.float64)
        self.load = 0.
        self.quiet_run = 0
        self.stable = 0
        self.last_mode = None

    def step(self, scores, ctx):
        """Return zero-centered relative log evidence [86] for the current second."""
        z = np.asarray(scores, dtype=np.float64)
        c = np.asarray(ctx, dtype=np.float64)
        if z.shape != GRID.shape or c.shape != (10,):
            raise ValueError("Expected one 86-bin observation and 10-element context")
        if not np.isfinite(z).all() or not np.isfinite(c).all():
            raise ValueError("Expected finite optical scores and movement context")
        # motion_log_level = log(1 + 50 * RMS of lagged IMU regressors in g)
        # Smooth motion over heart-rate onset and a slower post-activity recovery.
        motion = np.expm1(np.clip(c[[0,3,6]], 0., 7.)) / 50.
        rms = float(.40*motion[0]+.40*motion[1]+.20*motion[2])
        drive = -np.expm1(-max(0., rms-.018)/.20)
        self.load += (_RISE if drive > self.load else _FALL)*(drive-self.load)

        k = int(np.argmax(z))
        centered = z-z[k]
        p = np.exp(np.maximum(centered,-60.))
        p /= p.sum()
        m = float(p[_NEAR[k]].sum())
        gap = -float(centered[_FAR[k]].max())
        confidence = _ramp(m,.39,.72) * _ramp(gap,.65,2.15)
        mode = float(GRID[k])
        if self.last_mode is not None and abs(mode-self.last_mode) <= 6.:
            self.stable += 1
        else:
            self.stable = 1
        self.last_mode = mode

        # Only previous seconds contribute to the personalized anchor.
        total = float(self.hist.sum())
        if total > 8.:
            cdf = self.hist.cumsum()
            q = np.searchsorted(cdf, np.array([.2,.4,.75])*total)
            rest = float(GRID[q[1]])
            spread = float(GRID[q[2]]-GRID[q[0]])
            certainty = _ramp(total,8.,35.) / (1. + (spread/40.)**2)
            expected = rest + 57.*self.load
            sigma = 20. + 16.*self.load + .42*spread
            distance = (GRID-expected)/sigma
            # A constant mixture component retains finite support even far
            # outside the guessed cardiac response to wrist motion.
            likelihood = .22 + .78*np.exp(-.5*distance**2)
            # Let a strongly concentrated current observation override the prior.
            gain = certainty*(1.-.38*confidence)
            logprior = np.log(likelihood)
            result = (gain*(logprior-logprior.max())).astype(np.float32)
        else:
            result = _ZERO.copy()

        # Exclude recent vigorous activity and transient quiet between swings.
        quiet = rms < .040 and motion.max() < .056 and self.load < .20
        self.quiet_run = self.quiet_run+1 if quiet else 0
        self.hist *= _REST_DECAY
        if self.quiet_run >= 12 and self.stable >= 4 and c[9] >= .95 and confidence > .12:
            # Use the optical probability mass around its own mode instead of
            # treating an individual grid bin as an exact resting measurement.
            local = p*_NEAR[k]
            strength = confidence*_ramp(self.quiet_run,11,35)*_ramp(self.stable,3,10)
            self.hist += strength*local/max(1.e-12,local.sum())
        return result


def prior(scores, ctx):
    """Process one complete session. For chunked streams retain one Activity instance."""
    scores = np.asarray(scores)
    ctx = np.asarray(ctx)
    if scores.ndim != 2 or scores.shape[1]!=86 or ctx.shape!=(len(scores),10):
        raise ValueError("Expected scores[T,86] and context[T,10]")
    state = Activity()
    result = np.empty(scores.shape, dtype=np.float32)
    for i in range(len(result)):
        result[i] = state.step(scores[i],ctx[i])
    return result

