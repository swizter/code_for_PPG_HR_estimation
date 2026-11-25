"""Independent checks on released event times, score maps and retrospective paths."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/temporal_context'
def check_map(key,traces):
    # Dense transition matrix implementation independent of the batched predecessor updates.
    with np.load(OUT/(key+'_map.npz')) as raw:
        z=raw['score'].astype(float);q=raw['quality'];grid=raw['grid']
    distance=abs(grid[:,None]-grid[None,:])//2
    penalty=np.full(distance.shape,np.inf)
    for i,cost in enumerate((0,.45,1.2,2.25)): penalty[distance==i]=cost
    state=np.zeros(len(grid));previous=[];causal=[]
    for obs,weight in zip(z,q):
        transitions=state[:,None]*(.5**(1/105))-penalty
        previous.append(transitions.argmax(axis=0))
        state=transitions.max(axis=0)+weight*np.maximum(-2.5,obs-obs.max())
        state-=state.max()
        causal.append(grid[np.flatnonzero(state>=-1e-11)[0]])
    last=np.flatnonzero(state>=-1e-11)[0]
    path=[]
    for pred in reversed(previous):
        path.append(grid[last]);last=pred[last]
    published=traces[traces['case']==key]
    np.testing.assert_equal(causal,published.causal_grid.to_numpy())
    np.testing.assert_equal(path[::-1],published.retro_grid.to_numpy())

def verify():
    c=pd.read_csv(OUT/'context_traces.csv')
    for key in ['clear','mixed']:check_map(key,c)
    ff=pd.read_csv(OUT/'fork_traces.csv')
    for _,g in ff.groupby('panel'):
        g=g.assign(error=abs(g.hr-g.reference))
        assert (g[g.end_s.sub(g.onset).between(-10,-2)].error<=10).all()
        after=g[g.end_s.sub(g.onset).between(0,4)]
        assert after.groupby('method').error.min().gt(20).sum()==1
        assert after.groupby('method').error.max().le(10).sum()==1
    w=pd.read_csv(OUT/'whole_session_windows.csv.gz')
    assert len(w)==267268 and w.stem.nunique()==83 and not w[['causal_grid','retro_grid']].isna().any().any()
    group=w.groupby(['cohort','person'])
    p=pd.DataFrame({k:(w[k]-w.reference).abs().groupby([w.cohort,w.person]).mean() for k in ['causal_grid','retro_grid']})
    z=pd.read_csv(OUT/'whole_session_summary.csv').set_index('cohort')
    np.testing.assert_allclose(p.groupby('cohort').mean().loc[z.index],z[['causal','retro']],atol=1e-8)
    # Recompute early block contrasts directly on matched archived windows.
    windows=pd.read_csv(OUT/'context_windows.csv.gz')
    meta=pd.read_csv(ROOT/'data/manifest.csv').set_index('stem')
    early=windows[windows.end_s-windows.start<10]
    published=pd.read_csv(OUT/'paired_summary.csv').query('horizon==10')
    for key,left,right in [('history','warm','cold'),('future','retro_grid','causal_grid')]:
        eligible=early.dropna(subset=[left,right,'reference']).copy()
        eligible['diff']=(eligible[left]-eligible.reference).abs()-(eligible[right]-eligible.reference).abs()
        b=eligible.groupby(['stem','start']).mean(numeric_only=True).reset_index().join(meta[['cohort','person']],on='stem')
        mean=b.groupby(['cohort','person'])['diff'].mean().groupby('cohort').mean()
        s=published[published.contrast==key].set_index('cohort')
        np.testing.assert_allclose(mean.loc[s.index],s.delta,atol=1e-9)
    print('Verified case backtraces, abrupt onset criteria, whole-record and early paired MAEs.')
if __name__=='__main__': verify()

