"""Pure NumPy recurrent deployment. step returns a correction to the supplied base logits."""
import numpy as np


def sigmoid(x):
    return 1/(1+np.exp(-x.clip(-65.,65.)))


class SequenceHead:
    def __init__(self,weights):
        self.w=weights
        self.reset()

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            return cls(dict(z))

    def reset(self):
        self.s=np.zeros((86,12),np.float32)
        self.r=np.zeros_like(self.s)

    def dense(self,name,x):
        return x@self.w[name+'.weight'].T+self.w[name+'.bias']

    def gru(self,name,x,h):
        w=self.w
        ih=x@w[name+'.weight_ih_l0'].T+w[name+'.bias_ih_l0']
        hh=h@w[name+'.weight_hh_l0'].T+w[name+'.bias_hh_l0']
        r=sigmoid(ih[:,:12]+hh[:,:12]);u=sigmoid(ih[:,12:24]+hh[:,12:24])
        n=np.tanh(ih[:,24:]+r*hh[:,24:])
        return n+u*(h-n)

    def step(self,x,ctx,base_logits):
        """Advance one second, return learned replacement minus the supplied observation."""
        w=self.w
        x=((np.asarray(x,dtype=np.float16).astype('f')-w['mean'])/w['scale']).clip(-5,5)
        ctx=((np.asarray(ctx,dtype='f')-w['cm'])/w['cs']).clip(-5,5)
        z=np.asarray(base_logits,dtype='f')
        centered=z-z.max();p=np.exp(centered.clip(-100,0));p/=p.sum()
        conf=1+(p*np.log(p+1e-12)).sum()/np.float32(4.454347296253507)
        coord=(w['grid']-100.)/70.
        x=np.column_stack([x,(centered/6).clip(-4,0),p,coord])
        embedded=np.maximum(0,self.dense('local',x)+self.dense('context',ctx))
        a=self.gru('sensory',embedded,self.s);self.s=a
        exchanged=np.column_stack((a,a[w['left']],a[w['right']],a[w['half_i']]*w['half_ok'],
                                   a[w['dbl_i']]*w['dbl_ok'],np.broadcast_to(a.max(0),a.shape)))
        b=self.gru('ridge',np.maximum(0,self.dense('compare',exchanged)),self.r);self.r=b
        raw=self.dense('head.2',np.maximum(0,self.dense('head.0',np.column_stack((a,b)))))[:,0]
        gate=sigmoid(self.dense('gate',np.r_[b.max(0),ctx,np.float32(conf)]))
        return gate*((raw-raw.max())-centered)

