"""Causal histogram filter on a uniform HR grid. Inputs are observation logits only."""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class Settings:
    diffusion_bpm: float
    jump_probability: float
    evidence_power: float


# Prespecified before the validation trajectories are scored. Raw uses the same
# posterior read-out with no memory, so only the propagation step changes.
PRESETS = {
    "raw": Settings(0., 1., 1.),
    "agile": Settings(3.5, .12, .85),
    "balanced": Settings(2., .035, .55),
    "persistent": Settings(1.3, .008, .38),
}
def configurations():
    return {name: asdict(value) for name, value in PRESETS.items()}


class HistogramTracker:
    """Start a new instance (or reset) for every uninterrupted recording."""
    def __init__(self, grid_bpm, settings):
        self.grid = np.asarray(grid_bpm, dtype=np.float64)
        steps = np.diff(self.grid)
        if self.grid.ndim != 1 or len(self.grid) < 2 or not (
            np.all(np.isfinite(self.grid)) and np.all(steps > 0) and np.allclose(steps, steps[0])
        ):
            raise ValueError("Expected a finite, increasing uniform BPM grid")
        self.step = steps[0]
        self.settings = settings
        self.bins = len(self.grid)
        if not 0 < settings.jump_probability <= 1 or settings.evidence_power <= 0 or settings.diffusion_bpm < 0:
            raise ValueError("Invalid filter specification")
        if settings.diffusion_bpm > 0:
            radius = min((self.bins - 1)//2, int(np.ceil(3*settings.diffusion_bpm/self.step)))
            d = np.arange(-radius, radius+1)*self.step
            self.kernel = np.exp(-.5*(d/settings.diffusion_bpm)**2)
            # Outgoing mass is normalized for each source bin, including edges.
            self.source_norm = np.convolve(np.ones(self.bins), self.kernel, mode="same")
        else:
            self.kernel = self.source_norm = np.ones(1)
        self.reset()

    def reset(self):
        self.posterior = None

    def predict(self, logits):
        obs = np.asarray(logits, dtype=np.float64)
        if obs.shape != self.grid.shape or not np.isfinite(obs).all():
            raise ValueError("Missing or invalid observer logits")
        likelihood = np.exp(np.maximum(-80., (obs-obs.max())*self.settings.evidence_power))
        refresh = self.settings.jump_probability
        if self.posterior is not None and refresh < 1:
            local = np.convolve(self.posterior/self.source_norm, self.kernel, mode="same")
            likelihood *= (1-refresh)*local + refresh/self.bins
        self.posterior = likelihood/likelihood.sum()
        # Median of a piecewise-uniform density. This is the Bayes estimate for MAE.
        cdf = self.posterior.cumsum()
        i = int(np.searchsorted(cdf, .5))
        within_bin = 1-(cdf[i]-.5)/self.posterior[i]
        return float(np.clip(self.grid[i]+(within_bin-.5)*self.step, self.grid[0], self.grid[-1]))


def decode(logits, grid_bpm, settings, time_s=None):
    z = np.asarray(logits)
    if z.ndim != 2 or z.shape[1] != len(grid_bpm):
        raise ValueError("Observation matrix and grid do not match")
    if time_s is not None:
        t = np.asarray(time_s)
        if t.shape != (len(z),) or not np.isfinite(t).all() or not np.allclose(np.diff(t),1.,rtol=0.,atol=1e-6):
            raise ValueError("Decoder expects one full contiguous session at 1 Hz")
    tracker = HistogramTracker(grid_bpm, settings)
    return np.fromiter((tracker.predict(row) for row in z), dtype=np.float64, count=len(z))
