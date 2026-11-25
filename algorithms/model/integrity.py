"""Identify an unreadable optical channel from its causal history."""
import numpy as np


class OpticalIntegrity:
    """Repeated ADC values and a collapsed dynamic range jointly identify an unreadable waveform."""
    def __init__(self, grid):
        self.grid = np.asarray(grid, dtype=float)
        self.reset()

    def reset(self):
        self.history = np.empty(0)
        self.peak_span = 0.
        self.centre = None
        self.gap = 0

    def push(self, samples):
        self.history = np.concatenate((self.history, np.asarray(samples)[:, 0]))[-80:]

    def step(self, logits):
        data = self.history
        centered = logits - np.max(logits)
        # These order statistics use no ADC scale, sign, absolute rail or device label.
        ordered = np.sort(data)
        span = float(ordered[int(.94*(len(data)-1))] - ordered[int(.06*(len(data)-1))])
        repeated = max(np.mean(data == ordered[-1]), np.mean(data == ordered[0]))
        few_values = np.count_nonzero(np.diff(ordered)) + 1 <= .20*len(data)
        self.peak_span = max(self.peak_span * .998, span)
        collapsed = span < .018*max(self.peak_span, 1.e-15)
        invalid = len(data) >= 60 and (span == 0 or (collapsed and repeated >= .13 and few_values))
        if self.centre is None or not invalid:
            p = np.exp(np.clip(centered, -65., 0.))
            midpoint = float(self.grid[np.searchsorted(np.cumsum(p), .5*p.sum())])
            self.centre = midpoint if self.centre is None else .75*self.centre + .25*midpoint
            self.gap = 0
            return 0., centered
        self.gap += 1
        # Preserve a location but broaden uncertainty as time without a usable waveform increases.
        width = min(30., 5. + .13*self.gap)
        prior = -.5*((self.grid-self.centre)/width)**2
        return 1., (prior-prior.max()).astype('f')

