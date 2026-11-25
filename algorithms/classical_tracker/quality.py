"""Optical integrity flag based on a trailing, scale-invariant ADC check."""
import numpy as np

class Quality:
    def __init__(self):
        self.past = np.empty(0)
        self.span = 0.

    def step(self, samples):
        self.past = np.concatenate((self.past, np.asarray(samples))) [-80:]
        data = np.sort(self.past)
        n = len(data)
        span = data[int(.94*(n-1))] - data[int(.06*(n-1))]
        self.span = max(.998*self.span, span)
        if n < 60:
            return 1.
        if span == 0:
            return 0.
        if span >= .018*max(self.span, 1e-15):
            return 1.
        repeated = max(np.sum(data==data[0]), np.sum(data==data[-1]))/n
        few = np.count_nonzero(np.diff(data))+1 <= .20*n
        return float(not (repeated>=.13 and few))

def flags(ppg):
    check = Quality()
    return np.array([check.step(ppg[j-19:j+1]) for j in range(19,len(ppg),20)], np.float32)
