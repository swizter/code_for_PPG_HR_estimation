"""Online residual calibration of frozen observation likelihoods, without labels."""
import numpy as np

HORIZONS=(4,16,64,120)
DECAY=np.exp(-1/np.asarray(HORIZONS,dtype=np.float64))
DIM=5+5*len(HORIZONS)


def _evidence(z,grid):
    centered=z.astype(np.float64)-z.max(axis=-1,keepdims=True)
    p=np.exp(np.maximum(centered,-60.))
    p/=p.sum(axis=-1,keepdims=True)
    conf=1+(p*np.log(p+1.e-16)).sum(axis=-1,keepdims=True)/np.log(len(grid))
    return p,conf


def _describe(z,p,conf,hist,grid):
    """Broadcast over leading axes, including a scalar time step."""
    mode=grid[p.argmax(-1)][...,None]
    norm=(z-z.max(-1,keepdims=True)).clip(-12,0)/6
    coord=(grid-mode)/50.
    mean=(p*grid).sum(-1,keepdims=True)
    feats=[norm,coord.clip(-3,3),np.broadcast_to(conf,z.shape),
           np.broadcast_to(((mean-mode)/40.).clip(-2,2),z.shape),
           np.broadcast_to(np.sqrt((p*((grid-mean)/40.)**2).sum(-1,keepdims=True)),z.shape)]
    for h in hist:
        hmode=grid[h.argmax(-1)][...,None]
        certainty=1+(h*np.log(h+1.e-16)).sum(-1,keepdims=True)/np.log(len(grid))
        agreement=np.sqrt(h*p).sum(-1,keepdims=True)
        lh=np.log(h/h.max(-1,keepdims=True)+1.e-8).clip(-12,0)/6
        feats.extend([lh,((grid-hmode)/50.).clip(-3,3),np.broadcast_to(certainty,z.shape),
                      np.broadcast_to(agreement,z.shape),np.broadcast_to(((hmode-mode)/50.).clip(-3,3),z.shape)])
    return np.stack(feats,axis=-1).astype(np.float32)


def sequence_features(logits,grid):
    """Prefix-equivalent to AdaptiveHead.step. Filter each row using strictly prior observations."""
    from scipy.signal import lfilter
    z=np.asarray(logits,dtype=np.float32);g=np.asarray(grid,dtype=np.float64)
    p,conf=_evidence(z,g); weight=.1+conf**2
    hist=[]
    for a in DECAY:
        numer=lfilter([1-a],[1.,-a],p*weight,axis=0)
        h=np.vstack([p[:1],numer[:-1]/np.maximum(numer[:-1].sum(-1,keepdims=True),1.e-12)])
        hist.append(h)
    return _describe(z,p,conf,hist,g)


class AdaptiveHead:
    """State is four decaying histograms of uncorrected observations; output never feeds back."""
    def __init__(self,weights):
        self.w=weights
        self.grid=np.asarray(weights['grid'],np.float64)
        self.reset()

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            return cls(dict(z))

    def reset(self):
        self.acc=np.zeros((len(DECAY),len(self.grid)),np.float64)
        self.count=0

    def step(self,logits):
        z=np.asarray(logits,dtype=np.float32)
        p,conf=_evidence(z,self.grid)
        hist=self.acc/self.acc.sum(-1,keepdims=True).clip(1.e-12) if self.count else np.broadcast_to(p,self.acc.shape)
        f=_describe(z,p,conf,hist,self.grid)
        alpha=DECAY[:,None]
        self.acc=alpha*self.acc+(1-alpha)*(.1+conf**2)*p
        self.count+=1
        return self.apply(z,f)

    def apply(self,z,f):
        w=self.w
        hidden=np.maximum(0,f@w['w1'].T+w['b1'])
        out=hidden@w['w2'].T+w['b2']
        return z+5*np.tanh(out[...,0])

