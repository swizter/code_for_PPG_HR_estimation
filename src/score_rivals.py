"""Audit simultaneous local peaks, changes in the leading rate and frequency matches."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/score_rivals'
GRID = np.arange(40,211,2)
DEFICIT = .45

def spectral_evidence(wave, times):
    """Validate the archived dominant motion rate and its prominence on the same trailing 8 s."""
    frequencies=np.fft.rfftfreq(2048,1/20)*60
    band=(frequencies>=40)&(frequencies<=210)
    rates=frequencies[band]
    peak=[]; ratio=[]; interior=[]
    for start in range(0,len(times),128):
        ends=times[start:start+128]*20
        x=wave[ends[:,None]+np.arange(-160,0),1:].astype(float)
        x=(x-x.mean(axis=1,keepdims=True))*np.hanning(160)[None,:,None]
        power=(abs(np.fft.rfft(x,2048,axis=1)[:,band,:])**2).sum(axis=2)
        idx=power.argmax(axis=1); top=power.max(axis=1)
        median=np.median(power,axis=1)
        peak.extend(np.where(top>0,rates[idx],np.nan))
        ratio.extend(np.divide(top,median,out=np.zeros_like(top),where=median>0))
        interior.extend((idx>0)&(idx<len(rates)-1))
    return np.array(peak),np.array(ratio),np.array(interior)

def local_scores(z):
    mask=(z>np.pad(z[:,:-1],((0,0),(1,0)),constant_values=-np.inf)) & (z>np.pad(z[:,1:],((0,0),(0,1)),constant_values=-np.inf))
    plateau=np.any(np.diff(z,axis=1)==0,axis=1)
    for i in np.flatnonzero(plateau):
        peaks=find_peaks(np.r_[-np.inf,z[i],-np.inf])[0]-1
        mask[i]=False; mask[i,peaks]=True
    return np.where(mask,z,-np.inf)

def best(scores,mask):
    eligible=np.where(mask,scores,-np.inf)
    strength=eligible.max(axis=1)
    rate=np.where(np.isfinite(strength),GRID[eligible.argmax(axis=1)],np.nan)
    return rate,strength

def matches(f, tolerance=5):
    motion=f.acc_peak.where(f.acc_qualified)
    acc_dist=np.minimum.reduce([abs(f.rival_rate-motion*k) for k in (.5,1,2)])
    hr_dist=np.minimum(abs(f.rival_rate-f.reference/2),abs(f.rival_rate-2*f.reference))
    return np.select([(acc_dist<=tolerance)&(hr_dist<=tolerance),acc_dist<=tolerance,hr_dist<=tolerance],
                     ['both','motion_only','hr_multiple_only'],default='other')

def session(stem,rows,cache):
    with np.load(cache/(stem+'.npz')) as data:
        score,weight=data['score'],data['weight']
    count=(len(score)-60)//60
    f=rows[rows.end_s.between(61,60+60*count)].copy()
    if f.empty:return f
    indices=f.end_s.to_numpy(int)-1
    z=score[indices]
    good=(weight[indices]>0)&(np.ptp(z,axis=1)>1e-10)&np.isfinite(f.reference)
    f=f[good].copy(); z=z[good]
    if f.empty:return f
    ref=f.reference.to_numpy()[:,None]
    scores=local_scores(z)
    near,ns=best(scores,abs(GRID-ref)<=5)
    rival,rs=best(scores,abs(GRID-ref)>=15)
    high=z.max(axis=1)
    f['block']=61+((f.end_s-61)//60)*60
    f['near_rate']=near;f['rival_rate']=rival
    f['near_deficit']=np.where(np.isfinite(ns),high-ns,np.nan)
    f['rival_deficit']=np.where(np.isfinite(rs),high-rs,np.nan)
    f['winner']=GRID[z.argmax(axis=1)]
    with np.load(ROOT/'data/waves'/(stem+'.npz')) as raw:
        peak,ratio,interior=spectral_evidence(raw['sensors'],f.end_s.to_numpy(int))
    f['archive_motion_agrees']=np.isclose(peak,f.motion,atol=.0001,equal_nan=True)
    f['acc_peak']=peak;f['acc_peak_median_ratio']=ratio
    f['acc_qualified']=interior&(ratio>=4)
    f['source']=matches(f)
    optics=f[[f'opt{i}' for i in range(1,6)]].sub(f.rival_rate,axis=0).abs()
    f['raw_optical_match']=optics.min(axis=1).le(5)
    return f

def supported_changes(df):
    # Count reversals between near and distant leadership, requiring two adjacent scored samples per run.
    changes=0; last=None; sign=None; length=0; prev=None
    for row in df.itertuples():
        if prev is None or row.end_s-prev!=row.cadence:
            last=None; sign=None; length=0
        distance=abs(row.winner-row.reference)
        curr='near' if distance<=5 else 'far' if distance>=15 else None
        length=length+1 if curr==sign else 1
        sign=curr;prev=row.end_s
        if length==2 and curr is not None:
            changes+=int(last is not None and curr!=last)
            last=curr
    return changes

def main(cache):
    OUT.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(ROOT/'results/classical/events.csv.gz',usecols=['cohort','stem','person','end_s','cadence','reference','motion','opt1','opt2','opt3','opt4','opt5'])
    frames=[session(stem,g,cache) for stem,g in data.groupby('stem')]
    f=pd.concat([g for g in frames if len(g)],ignore_index=True)
    f['strong_rival']=f.rival_deficit.le(DEFICIT)
    f['near_strong']=f.near_deficit.le(DEFICIT)
    f['arrangement']=np.select([f.near_strong & f.strong_rival,f.near_strong,f.strong_rival],
                            ['both','near_only','far_only'],default='neither')
    f.to_csv(OUT/'readings.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    f.groupby(['cohort','arrangement']).size().rename('readings').to_csv(OUT/'arrangements.csv')
    f[f.strong_rival].groupby(['cohort','source']).size().rename('readings').to_csv(OUT/'frequency_matches.csv')
    b=pd.read_csv(ROOT/'results/temporal_context/score_blocks.csv').rename(columns={'start':'block'})
    flips=f.groupby(['stem','block']).apply(supported_changes,include_groups=False).rename('changes').reset_index()
    b=b.merge(flips,on=['stem','block'],how='left',validate='one_to_one')
    b.to_csv(OUT/'blocks.csv',index=False)
    panels=pd.read_csv(ROOT/'results/temporal_context/context_cases.csv').query("case in ['clear','mixed']").rename(columns={'start':'block'})
    panels.merge(f,on=['stem','block']).to_csv(OUT/'figure1_readings.csv',index=False)
    summary=[]
    for margin in [.25,.45,.9]:
        for tol in [3,5,8]:
            subset=f[f.rival_deficit.le(margin)]
            c=pd.Series(matches(subset,tol)).value_counts()
            summary.append(dict(deficit=margin,tolerance=tol,total=len(subset),**c.to_dict()))
    pd.DataFrame(summary).to_csv(OUT/'sensitivity.csv',index=False)
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    main(p.parse_args().cache)



