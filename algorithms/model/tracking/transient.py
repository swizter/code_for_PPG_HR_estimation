"""Optional output-only trailing median limiter. It never feeds back to the observer or tracker."""
from collections import deque
import math
from statistics import median
import numpy as np


WINDOWS=(1,5,9)
CAP_BPM=8.


class TransientLimiter:
    def __init__(self,window=1):
        if window not in WINDOWS:raise ValueError("Window must be 1 (identity), 5 or 9 seconds")
        self.window=int(window)
        self.reset()

    def reset(self):
        self.history=deque(maxlen=self.window)

    def step(self,hr_bpm):
        x=float(hr_bpm)
        if not math.isfinite(x):
            self.reset()
            return x
        self.history.append(x)
        if self.window==1:return x
        # Including the current *unmodified* output. At startup use all available samples.
        center=median(self.history)
        return min(center+CAP_BPM,max(center-CAP_BPM,x))


def limit_sequence(values,window):
    values=np.asarray(values)
    if values.ndim!=1:raise ValueError("Expected one complete 1 Hz session")
    limiter=TransientLimiter(window)
    return np.fromiter((limiter.step(x) for x in values),dtype=np.float64,count=len(values))
