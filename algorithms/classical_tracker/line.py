"""Compare spectral lines on a residual background with motion-conditional pre-emphasis."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
GRID = np.arange(40,211,2,dtype=np.float32)

def line_score(x,ctx):
    if len(x)>384:
        return np.concatenate([line_score(x[j:j+384],ctx[j:j+384]) for j in range(0,len(x),384)])
    x=np.asarray(x,dtype=np.float32)
    ctx=np.asarray(ctx,dtype=np.float32)
    motion=np.clip((ctx[:,3:4]-.35)/1.7,0,1)
    retained=np.clip(ctx[:,4:5],0,1)
    results=[]
    for k in (0,5,10):
        vals=np.expm1(np.minimum(x[:,:,k:k+5],1.55)*np.log(17.))/16
        raw,clean,imu,hraw,hclean=np.moveaxis(vals,-1,0)
        optical=(.78+.16*motion)*clean+(.22-.16*motion)*raw
        # An approximately red motion background can strongly favour the low edge of
        # the band. Pre-emphasis here applies to spectral measurement, not to HR output.
        slope= (.65+1.35*motion)*np.log(GRID/100.)
        base=np.log(.007+optical)+slope
        background=np.log(.03+gaussian_filter1d(optical,8,axis=1,mode='nearest'))
        restored=np.clip(np.log((.06+clean)/(.06+raw)),-1.2,1.8)
        ratio = np.log1p(10*imu)
        acc_cost = motion*(.45+.5*(1-retained))*ratio
        harmonic=np.log1p(np.minimum(1.5,np.sqrt(hclean/(.05+clean))))
        results.append(base-.48*background+.52*motion*restored-acc_cost+.32*harmonic)
    score=.26*results[0]+.46*results[1]+.28*results[2]
    phase=np.maximum(x[:,:,28],x[:,:,30])
    score+=.50*phase+.48*np.maximum(x[:,:,27],x[:,:,29])
    return (score-score.max(axis=1,keepdims=True)).astype('f')
