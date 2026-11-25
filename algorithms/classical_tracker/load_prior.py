"""Broad absolute pulse-rate context from lagged wrist acceleration. No labels or calibration."""
import numpy as np
GRID = np.arange(40,211,2,dtype=np.float32)
class LoadPrior:
    def __init__(self):
        self.load = 0.
    def step(self,ctx):
        motion = float(np.expm1(np.clip(ctx[3],0.,8.))/50.)
        drive = 1.-np.exp(-max(0.,motion-.014)/.22)
        self.load += (drive-self.load)*(1.-np.exp(-1./(25. if drive>self.load else 70.)))
        center = 78.+59.*self.load
        width = 20.+9.*self.load
        v = -.5*((GRID-center)/width)**2
        return np.maximum(v,-6.) - np.max(v)
def load_prior(ctx):
    state=LoadPrior()
    return np.stack([state.step(c) for c in ctx])
