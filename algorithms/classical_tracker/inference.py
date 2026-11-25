"""Run the frozen classical estimator on synchronized 20 Hz PPG and three-axis acceleration in g."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from frontend.evidence import Stream, GRID
from frontend.morphology import observe_v2
from line import line_score
from observation import scores
from fusion import recipe,fuse
from decoder import Tracker
from path_decoder import PathTracker
from load_prior import LoadPrior
from activity import Activity
from readout import Display
from quality import Quality

ROOT=Path(__file__).resolve().parent

class HeartRateStream:
    def __init__(self,fold=None,*,config=None):
        if config is not None:self.config=dict(config)
        elif fold is None:self.config=json.loads((ROOT/'config/shipping.json').read_text())
        else:self.config=json.loads((ROOT/'config/frozen.json').read_text())[str(fold)]
        self.reset()
    def reset(self):
        c=self.config; self.views=set(recipe(c['obs']))
        self.front=Stream()
        self.extra=self.beat=self.clean=None
        if c['extra']:
            from extra import ExtraStream
            self.extra=ExtraStream()
        if 'clean' in self.views:
            from spectral_clean import CleanStream
            self.clean=CleanStream()
        if 'beat' in self.views:
            from beat import BeatStream
            self.beat=BeatStream()
        self.load=LoadPrior()
        self.anchor=Activity() if c['anchor'] else None
        self.decoder=(PathTracker if c['track'].startswith('path') else Tracker)(c['track'])
        self.display=Display(c['display'])
        self.optical=Quality()
        self.buffer=np.empty((20,4),dtype=np.float64)
        self.used=0
    def _second(self,block):
        self.front.push(block)
        for component in (self.extra,self.beat,self.clean):
            if component is not None:component.push(block)
        q=self.optical.step(block[:,0])
        x,ctx=observe_v2(self.front)
        x=x.astype(np.float16)[None]; ctx=ctx.astype('f')
        maps={}
        for name in self.views:
            if name=='line':v=line_score(x,ctx[None])[0]
            elif name=='clean':v=self.clean.observe()
            elif name=='beat':v=self.beat.observe()
            elif name=='simple':v=np.log(np.maximum(np.expm1(np.log(17.)*x[0,:,6].astype('f'))/16,1e-5))
            else:v=scores(x,ctx[None],name)[0]
            maps[name]=v
        c=self.config
        base=fuse(maps,c['obs'])
        if self.extra is not None:base=base+c['extra']*self.extra.observe()
        z=base.copy()
        if c['load']:z+=c['load']*self.load.step(ctx)
        if self.anchor is not None:z+=c['anchor']*self.anchor.step(base if q else np.zeros_like(base),ctx)
        y=self.decoder.step(c['power']*z,q)
        return self.front.n-1,self.display.step(y,q)
    def push(self,samples):
        s=np.asarray(samples,dtype=np.float64)
        if s.ndim==1:s=s[None]
        if s.ndim!=2 or s.shape[1]!=4 or not np.isfinite(s).all():raise ValueError('Expected finite PPG, ax, ay, az [N,4]')
        out=[]; j=0
        while j<len(s):
            step=min(20-self.used,len(s)-j)
            self.buffer[self.used:self.used+step]=s[j:j+step];self.used+=step;j+=step
            if self.used==20:
                out.append(self._second(self.buffer));self.used=0
        return out

def run_sensors(ppg,acc,fold=None,block=257):
    s=HeartRateStream(fold)
    samples=np.column_stack((ppg,acc.T))
    return np.asarray([row for j in range(0,len(samples),block) for row in s.push(samples[j:j+block])],dtype=float).reshape(-1,2)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wave',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fold',type=int,choices=(0,1,2))
    a=p.parse_args()
    with np.load(a.wave,allow_pickle=False) as z:rows=run_sensors(z['ppg'],z['acc'],a.fold)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['frame','hr_bpm']);writer.writerows((int(t),v) for t,v in rows)

