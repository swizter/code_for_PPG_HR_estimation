"""Bounded causal observation model with NumPy inference and portable FP32 weights.

Example: python -m observer.export --weights weights/fold0/observer_training.pt --out work/observer.npz
"""
import numpy as np


def silu(v):
    return v / (1. + np.exp(-np.clip(v,-80.,80.)))


class ObserverStream:
    """One synchronized 1 Hz stream. Call reset when beginning a new session."""
    history=32
    def __init__(self, weights):
        self.w=weights
        self.grid=weights['grid']
        self.width=weights['enc_x.bias'].size
        self.ring=np.zeros((self.history,len(self.grid),self.width),dtype=np.float32)
        self.sums=np.zeros((3,len(self.grid),self.width),dtype=np.float64)
        self.reset()

    @classmethod
    def from_npz(cls,path):
        with np.load(path,allow_pickle=False) as z:
            return cls({k:z[k] for k in z.files})

    def reset(self):
        self.count=0
        self.ring.fill(0.)
        self.sums.fill(0.)

    def dense(self, name, x):
        return x @ self.w[name+'.weight'].T + self.w[name+'.bias']

    def step(self,x,context):
        """Consume one feature grid and its context, and emit an unnormalized BPM score vector."""
        w=self.w
        # The signed portable model uses the training cache's 16-bit feature representation.
        x=np.asarray(x,dtype=np.float16).astype(np.float32)
        ctx=np.asarray(context,dtype=np.float32)
        x=np.clip((x-w['x_mean']) / w['x_std'],-6,6)
        ctx=np.clip((ctx-w['c_mean']) / w['c_std'],-6,6)
        z=silu(self.dense('enc_x',np.concatenate((x,w['coord']),axis=-1)) + self.dense('enc_ctx',ctx))
        z=silu(self.dense('enc.1',z))
        below=np.concatenate((np.broadcast_to(z[:1],(3,self.width)),z[:-3]))
        above=np.concatenate((z[3:],np.broadcast_to(z[-1:],(3,self.width))))
        local=self.dense('local',np.concatenate((z,below,above),axis=-1))
        pooled=np.broadcast_to(z.max(axis=0),z.shape)
        rivals=self.dense('other',np.concatenate((pooled,z[w['half_idx']]*w['half_valid'],
                                                z[w['double_idx']]*w['double_valid']),axis=-1))
        e=silu(local+rivals+z)
        history=[e]
        for idx,length in enumerate((4,12,self.history)):
            if self.count >= length:
                self.sums[idx]-=self.ring[(self.count-length)%self.history]
            self.sums[idx]+=e
            history.append((self.sums[idx]/min(self.count+1,length)).astype(np.float32))
        self.ring[self.count%self.history]=e
        self.count+=1
        mixed=silu(self.dense('history_mix',np.concatenate(history,axis=-1))+e)
        return self.dense('decode.3',silu(self.dense('decode.1',mixed)))[:,0]

