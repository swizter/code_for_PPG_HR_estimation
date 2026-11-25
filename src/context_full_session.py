"""Compare one causal and one backtraced grid path per complete recording."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from temporal_context import decode, ROOT, OUT

def run(job):
    cache,stem=job
    with np.load(cache/(stem+'.npz')) as data:
        display,online,retro=decode(data['score'][None],data['weight'][None])
        difference=np.nanmax(np.abs(display[0]-data['output']))
    assert difference<.1,(stem,difference)
    assert np.allclose(online[0,-1],retro[0,-1],equal_nan=True)
    return pd.DataFrame(dict(stem=stem,end_s=np.arange(1,online.size+1),
                          causal_grid=online[0],retro_grid=retro[0])),(stem,difference)

def main(cache,workers):
    events=pd.read_csv(ROOT/'results/classical/events.csv.gz',usecols=['stem','cohort','person','end_s','reference','classic'])
    outputs=[];errors=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for windows,error in pool.map(run,[(cache,s) for s in events.stem.unique()]):
            outputs.append(windows);errors.append(error)
    data=events.merge(pd.concat(outputs),on=['stem','end_s'],validate='one_to_one',how='left')
    data.to_csv(OUT/'whole_session_windows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(errors,columns=['stem','max_display_difference']).to_csv(OUT/'whole_session_parity.csv',index=False)
    valid=data.dropna(subset=['reference','causal_grid','retro_grid']).copy()
    for arm in ['causal_grid','retro_grid']:
        valid[arm]=abs(valid[arm]-valid.reference)
    arms=['causal_grid','retro_grid']
    people=valid.groupby(['cohort','person'])[arms].mean().reset_index()
    people['delta']=people.retro_grid-people.causal_grid
    people.to_csv(OUT/'whole_session_people.csv',index=False)
    summary=[]
    for cohort,g in people.groupby('cohort'):
        rng=np.random.default_rng(17021)
        diff=rng.choice(g.delta,(5000,len(g)),replace=True).mean(axis=1)
        summary.append(dict(cohort=cohort,people=len(g),reference_times=(data.cohort==cohort).sum(),
              paired=(valid.cohort==cohort).sum(),causal=g.causal_grid.mean(),retro=g.retro_grid.mean(),delta=g.delta.mean(),
              lo=np.quantile(diff,.025),hi=np.quantile(diff,.975)))
    pd.DataFrame(summary).to_csv(OUT/'whole_session_summary.csv',index=False)
    sessions=valid.groupby(['cohort','stem'])[arms].mean().reset_index()
    sessions['delta']=sessions.retro_grid-sessions.causal_grid
    sessions.to_csv(OUT/'whole_session_scores.csv',index=False)
    suitable=sessions[(sessions.cohort=='PPG-DaLiA')&(sessions.delta<=-.1)].copy()
    suitable['distance']=(suitable.delta-suitable.delta.median()).abs()
    stem=suitable.sort_values(['distance','stem']).iloc[0].stem
    g=valid[valid.stem==stem].copy()
    g['start']=((g.end_s-1)//60)*60+1
    blocks=g.groupby('start').agg(n=('end_s','size'),causal=('causal_grid','mean'),retro=('retro_grid','mean'))
    blocks['delta']=blocks.retro-blocks.causal
    b=blocks[(blocks.n==60)&(blocks.delta<=-5)].copy()
    b['distance']=(b.delta-b.delta.median()).abs()
    pick=b.sort_values(['distance','start']).iloc[[0]].copy()
    pick['stem']=stem
    pick.to_csv(OUT/'whole_session_case.csv')
if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();main(a.cache,a.workers)

