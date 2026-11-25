"""Optional v2 beat evidence. Stateless at inference given the same trailing buffer."""
import numpy as np
from scipy import signal
from numpy.lib.stride_tricks import sliding_window_view
from .evidence import GRID, FS, MAX_SAMPLES, filter_series, initialize

MORPH_NAMES=tuple(f"{sensor}_{direction}_{method}" for sensor in ("ppg","projected")
                  for direction in ("up","down") for method in ("shape_interval","phase_train"))
SIZE=14*FS


def edge_evidence(w):
    """Shape-compatible edge intervals and phase coherence; all input ends at the current frame."""
    # Derivative of a centered 7-sample quadratic local fit, calculated only where
    # the complete support and a 9-sample morphology snippet are already available.
    slope=signal.savgol_filter(w,7,2,deriv=1,mode="interp")
    scale=np.std(slope)
    snippets=sliding_window_view(w,9)
    votes=np.zeros((len(GRID),4),np.float32)
    if scale<1.e-8:
        return votes
    for d,sgn in enumerate((1,-1)):
        y=slope*sgn
        peak,prop=signal.find_peaks(y[4:-4],distance=4,prominence=.33*scale)
        peak+=4
        if len(peak)<3:
            continue
        pos=peak+np.clip(.5*(y[peak+1]-y[peak-1])/np.maximum(
            2*y[peak]-y[peak+1]-y[peak-1],1.e-12),-.5,.5)
        pulse=snippets[peak-4]
        pulse=pulse-pulse.mean(1,keepdims=True)
        pulse=pulse/np.maximum(np.linalg.norm(pulse,axis=1,keepdims=True),1.e-12)
        quality=np.minimum(3,prop["prominences"]/scale)*np.exp((pos-SIZE)/(FS*8))
        a,b=np.triu_indices(len(peak),k=1)
        nearby=(b-a<=3)&(pos[b]-pos[a]<=FS*1.6)
        a,b=a[nearby],b[nearby]
        if len(a):
            interval=60*FS/(pos[b]-pos[a])
            sim=np.clip((pulse[a]*pulse[b]).sum(axis=1),0,1)**3
            strength=sim*np.sqrt(quality[a]*quality[b])/(b-a)**2
            bw=3+.023*interval
            kernel=np.exp(-.5*((GRID[:,None]-interval)/bw)**2)
            votes[:,2*d]=kernel@strength/max(1.e-6,quality.sum())
        # Morphologies inconsistent with the stronger edges get less influence.
        central=(quality@pulse)/max(quality.sum(),1.e-6)
        stability=np.clip(pulse@central,0,1)**2
        q=quality*stability
        phase=np.multiply.outer(GRID,pos-pos[-1])*(2*np.pi/(60*FS))
        mag=(np.cos(phase)@q)**2+(np.sin(phase)@q)**2
        votes[:,2*d+1]=np.maximum(0,mag-q@q)/max(1.e-6,q.sum()**2-q@q)
    return votes


def describe_morph(blocks):
    data=np.ascontiguousarray(blocks[:,-SIZE:,:13])
    p=data[:,:,0]-data[:,:,0].mean(1,keepdims=True)
    ref=data[:,:,1:]-data[:,:,1:].mean(1,keepdims=True)
    rt=ref.swapaxes(1,2)
    gram=rt@ref
    gram[:,np.arange(12),np.arange(12)]+=(.035*np.trace(gram,axis1=1,axis2=2)/12+1.e-8)[:,None]
    coeff=np.linalg.solve(gram,rt@p[:,:,None])
    cleaned=p-(ref@coeff)[:,:,0]
    out=np.empty((len(data),len(GRID),len(MORPH_NAMES)),np.float32)
    for i,(raw,residual) in enumerate(zip(p,cleaned)):
        out[i,:,:4]=edge_evidence(raw)
        out[i,:,4:]=edge_evidence(residual)
    return out


def extract_morph(ppg,acc,frame,batch=48):
    samples=np.column_stack((ppg,np.asarray(acc).T)).astype(np.float64)
    fields,*_=filter_series(samples,*initialize(samples))
    buf=np.pad(fields,((SIZE-1,0),(0,0)))
    view=sliding_window_view(buf,SIZE,axis=0).swapaxes(1,2)
    return np.concatenate([describe_morph(view[frame[j:j+batch]]) for j in range(0,len(frame),batch)])


def observe_v2(stream):
    x,ctx=stream.observe()
    more=describe_morph(stream.history[None]) [0]
    return np.concatenate((x,more),axis=-1),ctx
