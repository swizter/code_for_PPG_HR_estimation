"""Score-map, restart and retrospective experiments on fixed, nonoverlapping one-minute blocks."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'algorithms/classical_tracker'))
from path_decoder import COST, HALF_LIFE, PathTracker
from readout import apply
OUT = ROOT/'results/temporal_context'
GRID = np.arange(40, 211, 2)
LENGTH = 60

def decode(z, weight):
    # Batch independent uniform starts. Save the predecessor maximizing the frozen discounted recurrence.
    n, length, bins = z.shape
    idx = np.arange(bins)
    alpha = 0.5**(1/HALF_LIFE['path105'])
    current = np.zeros((n,bins))
    initialized = np.zeros(n, bool)
    back = np.empty((n,length,bins), np.uint8)
    online = np.full((n,length),np.nan)
    smooth = np.full_like(online,np.nan)
    endpoints = np.full_like(online,np.nan)
    for t in range(length):
        old = current * alpha
        best = old.copy()
        previous = np.broadcast_to(idx,(n,bins)).copy()
        for step, cost in enumerate(COST[1:],1):
            for shift in (step,-step):
                dest = slice(shift,None) if shift>0 else slice(None,shift)
                src = slice(None,-shift) if shift>0 else slice(-shift,None)
                candidate = old[:,src] - cost
                better = candidate > best[:,dest]
                previous[:,dest] = np.where(better,idx[src],previous[:,dest])
                best[:,dest] = np.maximum(candidate,best[:,dest])
        back[:,t] = previous
        raw = z[:,t]
        valid = (weight[:,t]>0) & np.isfinite(raw).all(axis=1) & (np.ptp(raw,axis=1)>1e-10)
        initialized |= valid
        obs = weight[:,t,None]*np.maximum(-2.5,raw-raw.max(axis=1,keepdims=True))
        best[valid] += obs[valid]
        current = best-best.max(axis=1,keepdims=True)
        winner = (current>=-1e-11).argmax(axis=1)
        # Match the causal engine's held endpoint on invalid inputs.
        left,center,right = [current[np.arange(n),np.clip(winner+d,0,bins-1)] for d in (-1,0,1)]
        curvature = 2*center-left-right
        offset = np.zeros(n)
        interior = (winner>0)&(winner<bins-1)&(curvature>1e-10)
        offset[interior] = np.clip((right[interior]-left[interior])/curvature[interior],-1,1)
        for array, value in [(online,GRID[winner]),(smooth,GRID[winner]+offset)]:
            array[:,t] = np.where(valid,value,array[:,t-1])
        endpoints[:,t] = np.where(initialized,winner,np.nan)
    path = winner.copy()
    retrospective = np.full_like(online,np.nan)
    for t in reversed(range(length)):
        retrospective[:,t] = np.where(np.isfinite(endpoints[:,t]),GRID[path],np.nan)
        path = back[np.arange(n),t,path]
    display = np.stack([apply(row,q,'guard') for row,q in zip(smooth,weight)])
    return display,online,retrospective

def score_session(meta, series, file):
    with np.load(file) as data:
        z=data['score']; w=data['weight']; warm=data['output']
    seconds=series.end_s.to_numpy(int)
    published=series.classic.to_numpy()
    diff=np.nanmax(np.abs(warm[seconds-1]-published))
    assert diff < .1,(meta.stem,diff)
    # Check one complete block per recording against the public streaming implementation.
    count=(len(z)-LENGTH)//LENGTH
    if count<=0:return pd.DataFrame(),pd.DataFrame(),dict(stem=meta.stem,blocks=0,max_frozen_difference=diff)
    times=np.arange(61,61+count*LENGTH).reshape(count,LENGTH)
    blocks=z[times-1]; weights=w[times-1]
    cold,causal,retro=decode(blocks,weights)
    tracker=PathTracker('path105',backend='numpy')
    expected=apply(tracker.update_batch(blocks[0],weights[0]),weights[0],'guard')
    np.testing.assert_allclose(cold[0],expected,atol=.001,rtol=0,equal_nan=True)
    np.testing.assert_equal(causal[:,-1],retro[:,-1])
    ref=series.set_index('end_s').reference.reindex(times.ravel()).to_numpy().reshape(times.shape)
    peak=GRID[blocks.argmax(axis=2)]
    quality=(weights>0)&(np.ptp(blocks,axis=2)>1e-10)
    scored=np.isfinite(ref)&quality
    near=((abs(peak-ref)<=5)&scored).sum(axis=1)
    far=((abs(peak-ref)>=15)&scored).sum(axis=1)
    denomin=scored.sum(axis=1)
    metrics=pd.DataFrame(dict(cohort=meta.cohort,person=meta.person,stem=meta.stem,start=times[:,0],
                              score_times=denomin,near=near,far=far))
    metrics['near_share']=metrics.near/metrics.score_times
    metrics['far_share']=metrics.far/metrics.score_times
    metrics['landscape']=np.select([denomin==0,metrics.near_share>=.90,
        metrics.near_share.between(.20,.80)&metrics.far_share.ge(.20)],['unscored','clear','mixed'],default='other')
    traces=pd.DataFrame(dict(stem=meta.stem,start=np.repeat(times[:,0],LENGTH),end_s=times.ravel(),
         reference=ref.ravel(),warm=warm[times-1].ravel(),cold=cold.ravel(),causal_grid=causal.ravel(),retro_grid=retro.ravel()))
    return metrics,traces,dict(stem=meta.stem,blocks=count,max_frozen_difference=diff)

def summarize(blocks,windows):
    records=[]
    for key,left,right in [('history','warm','cold'),('future','retro_grid','causal_grid')]:
        sc=windows.dropna(subset=['reference']).copy()
        sc['valid']=sc[[left,right]].notna().all(axis=1)
        for arm in [left,right]:
            sc[arm+'_error']=abs(sc[arm]-sc.reference).where(sc.valid)
            sc[arm+'_hit']=(sc[arm+'_error']<=10)&(sc.end_s-sc.start<10)
            sc[arm+'_wait']=(sc.end_s-sc.start).where(sc[arm+'_error']<=10,60)
        by=['stem','start']
        for horizon in [10,60]:
            part=sc[sc.end_s-sc.start<horizon]
            grp=part.groupby(by)
            rec=grp.agg(available=('reference','size'),paired=('valid','sum'),
                      left_error=(left+'_error','mean'),right_error=(right+'_error','mean'),
                      left_hit10=(left+'_hit','max'),right_hit10=(right+'_hit','max'),
                      left_wait=(left+'_wait','min'),right_wait=(right+'_wait','min')).reset_index()
            if horizon!=60:rec[['left_wait','right_wait']]=np.nan
            rec['contrast']=key;rec['horizon']=horizon
            records.append(rec)
    per=pd.concat(records).merge(blocks[['cohort','person','stem','start','landscape']],on=['stem','start'])
    per['delta']=per.left_error-per.right_error
    per.to_csv(OUT/'paired_blocks.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    # Average blocks within participant then participants equally within each dataset.
    summaries=[]
    for keys,g in per.groupby(['cohort','contrast','horizon']):
        who=g.groupby('person')[['left_error','right_error','delta','left_hit10','right_hit10','left_wait','right_wait']].mean()
        dif=who.delta.dropna().to_numpy()
        rng=np.random.default_rng(17021)
        boot=rng.choice(dif,size=(5000,len(dif)),replace=True).mean(axis=1)
        summaries.append(dict(cohort=keys[0],contrast=keys[1],horizon=keys[2],participants=len(who),blocks=len(g),
             available=g.available.sum(),paired=g.paired.sum(),**who.mean().to_dict(),
             lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(summaries).to_csv(OUT/'paired_summary.csv',index=False)
    return per

def figures_data(cache,blocks,windows,per):
    # Illustrate two score arrangements in one person and session.
    options=blocks[blocks.cohort.eq('PPG-DaLiA') & blocks.score_times.ge(55)]
    clear=options[options.landscape.eq('clear')].copy()
    mixed=options[options.landscape.eq('mixed')].copy()
    paired=clear.merge(mixed,on='stem',suffixes=('_a','_b'))
    paired['distance']=(paired.near_share_a-clear.near_share.median()).abs()+(paired.near_share_b-mixed.near_share.median()).abs()
    z=paired.sort_values(['distance','stem','start_a','start_b']).iloc[0]
    cases=[('clear',z.stem,z.start_a),('mixed',z.stem,z.start_b)]
    for kind in ['history','future']:
        g=per[(per.contrast==kind)&(per.horizon==10)&(per.delta<=-10)&(per.cohort=='PPG-DaLiA')].copy()
        g['dist']=(g.delta-g.delta.median()).abs()
        case=g.sort_values(['dist','stem','start']).iloc[0]
        cases.append((kind,case.stem,case.start))
    index=pd.DataFrame(cases,columns=['case','stem','start'])
    index.to_csv(OUT/'context_cases.csv',index=False)
    joined=index.merge(windows,on=['stem','start'])
    joined.to_csv(OUT/'context_traces.csv',index=False)
    for tag,stem,start in cases[:2]:
        with np.load(cache/(stem+'.npz')) as data:
            np.savez_compressed(OUT/(tag+'_map.npz'),score=data['score'][start-1:start+59],
                                quality=data['weight'][start-1:start+59],grid=GRID,end_s=np.arange(start,start+60))

def main(cache):
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(ROOT/'data/manifest.csv')
    events=pd.read_csv(ROOT/'results/classical/events.csv.gz',usecols=['stem','end_s','reference','classic'])
    block_list=[];trace_list=[];parity=[]
    for meta in manifest.itertuples():
        b,t,p=score_session(meta,events[events.stem==meta.stem],cache/(meta.stem+'.npz'))
        block_list.append(b);trace_list.append(t);parity.append(p)
    blocks=pd.concat(block_list,ignore_index=True);windows=pd.concat(trace_list,ignore_index=True)
    blocks.to_csv(OUT/'score_blocks.csv',index=False)
    windows.to_csv(OUT/'context_windows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(parity).to_csv(OUT/'parity.csv',index=False)
    per=summarize(blocks,windows)
    figures_data(cache,blocks,windows,per)
if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    main(parser.parse_args().cache)


