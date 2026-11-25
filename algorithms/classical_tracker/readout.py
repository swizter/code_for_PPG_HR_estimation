"""Causal display conditioning. History contains past estimates on this recording only."""
from collections import deque
import numpy as np
MODES = ('direct','guard','lead3','lead5','limit')
class Display:
    def __init__(self, mode):
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        self.history=deque(maxlen=10)
        self.last=np.nan
    def step(self,hr,q=1.):
        if self.mode=='direct':return hr
        if not np.isfinite(hr):
            self.history.clear();self.last=np.nan
            return hr
        if q==0 and np.isfinite(self.last):
            self.history.clear()
            return self.last
        self.history.append(float(hr))
        a=np.asarray(self.history)
        # Require a cluster of recent raw path endpoints for abrupt mode changes.
        pivot=np.median(a[-5:])
        target=np.clip(hr,pivot-6,pivot+6)
        if len(a)>=8 and self.mode.startswith('lead'):
            left=np.median(a[-8:-5]);right=np.median(a[-3:])
            slope=np.clip((right-left)/5.,-1.8,1.8)
            # Suppress trend extrapolation across a discrete change of the winning path.
            smooth=max(0.,1.-np.max(np.abs(np.diff(a[-8:])))/8.)
            target+=float(self.mode[-1])*slope*smooth
        if self.mode=='limit' and np.isfinite(self.last):
            target=np.clip(target,self.last-3.,self.last+3.)
        self.last=float(np.clip(target,40,210))
        return self.last

def apply(hr,q,mode):
    if mode=='direct':return np.asarray(hr)
    from numpy.lib.stride_tricks import sliding_window_view
    # Vectorized common path, exactly preserving reset/hold on missing seconds.
    if len(hr)==0:return np.array([],float)
    if mode=='limit' or np.any(~np.isfinite(hr)) or np.any(q==0):
        obj=Display(mode)
        return np.fromiter((obj.step(v,w) for v,w in zip(hr,q)),float,count=len(hr))
    win=sliding_window_view(np.pad(hr,(7,0),constant_values=np.nan),8)
    target=np.clip(hr,np.nanmedian(win[:,-5:],axis=1)-6,np.nanmedian(win[:,-5:],axis=1)+6)
    if mode.startswith('lead') and len(hr)>=8:
        w=win[7:]; slope=np.clip((np.median(w[:,-3:],axis=1)-np.median(w[:,:3],axis=1))/5.,-1.8,1.8)
        target[7:]+=float(mode[-1])*slope*np.maximum(0,1.-np.abs(np.diff(w,axis=1)).max(1)/8.)
    return np.clip(target,40,210)
