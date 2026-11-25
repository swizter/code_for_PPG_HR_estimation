"""Online 20 Hz single-channel WFPV port. Frozen class body from spectral.py."""
from collections import deque
import numpy as np
from scipy.signal import butter, lfilter

class WFPV:
    def __init__(self):
        self.b,self.a=butter(4,[.4,4],btype="bandpass",fs=20)
        f=np.linspace(0,20,1024)
        self.lo,self.hi=[int(np.argmin(abs(f-v))) for v in [1,3]]
        self.f=f[self.lo:self.hi+1]
        self.prev=None; self.raw=deque(maxlen=16);self.clean=deque(maxlen=16)
        self.history=[];self.region=np.arange(len(self.f));self.max_jump=0.
    def update(self,window):
        if np.ptp(window[:,0])==0:
            self.__init__();return np.nan
        y=lfilter(self.b,self.a,window,axis=0)
        y[:,0]=(y[:,0]-y[:,0].mean())/max(y[:,0].std(ddof=1),1e-15)
        z=np.fft.fft(y,1024,axis=0)[self.lo:self.hi+1]
        freq=self.f
        if self.prev is not None:
            base=(np.angle(z[:,0])-np.angle(self.prev))/(2*np.pi)
            freq=(base+np.clip(np.round(2*self.f-base),0,19))/2
        self.prev=z[:,0].copy()
        freq=np.pad(np.convolve(freq,np.ones(3)/3,"valid"),1,mode="edge")
        amp=abs(z[:,0]); norm=amp/max(1e-15,amp.max())
        motion=abs(z[:,1:]);noise=(motion/np.maximum(motion.max(0),1e-15)).mean(1)
        self.raw.append(norm); self.clean.append(norm)
        p,c=[np.mean(h,axis=0) for h in [self.raw,self.clean]]
        p/=max(1e-15,p.max());c/=max(1e-15,c.max())
        gain=1-noise/np.maximum(p,1e-15)
        s1=amp*np.where(gain<0,-1,gain)
        s2=amp*c/np.maximum(c+noise,1e-15)
        self.clean[-1]=s2/max(s2.max(),1e-15)
        score=s1/max(s1.std(ddof=1),1e-15)+s2/max(s2.std(ddof=1),1e-15)
        pos=self.region[np.argmax(score[self.region])]
        hr=freq[pos]*60
        h=self.history
        radius=int(np.floor((25 if len(h)<30 else self.max_jump+5)/(60*(self.f[1]-self.f[0]))+.5))
        self.region=np.arange(max(0,pos-radius),min(len(freq),pos+radius+1))
        if len(h)>=5 and abs(hr-h[-1])>5:
            hr=.8*hr+.2*np.dot([-.4,-.1,.2,.5,.8],h[-5:])
        hr+=.1*np.sign(np.diff([*h[-7:],hr])).sum()
        if h:self.max_jump=max(self.max_jump,abs(hr-h[-1]))
        h.append(hr);return hr
