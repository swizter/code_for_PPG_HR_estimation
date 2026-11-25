"""Per-subject, common-event, paired and episode metrics for the classical track."""
from itertools import combinations
import numpy as np
import pandas as pd

METHODS = ("classic", "joss", "wfpv")

def ci(x):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if not len(x):return [np.nan,np.nan]
    ind=np.random.default_rng(20261119).integers(len(x),size=(10000,len(x)))
    return np.quantile(x[ind].mean(1),[.025,.975])
def err(j,m):
    return (j[m].where(np.isfinite(j[m])&j[m].gt(0))-j.reference).abs()
def metrics(j,m,methods=METHODS):
    e=err(j,m);v=e.notna()
    common=(np.isfinite(j[list(methods)]) & j[list(methods)].gt(0)).all(axis=1)
    loss=lambda cap:e.clip(upper=cap).fillna(cap).mean()
    return dict(n=len(j),valid=int(v.sum()),coverage=v.mean(),mae=e.mean(),common_n=int(common.sum()),common_mae=e[common].mean(),
                l60=loss(60),l30=loss(30),l90=loss(90),hit10=(e<=10).mean(),missing=int((~v).sum()),
                prior_tick=int((v&j[m+"_age"].eq(1)).sum()))
def grouping(w,out,methods=METHODS):
    sub=[];summary=[];pairs=[];pdiffs=[];micro=[]
    for c,h in w.groupby("cohort"):
        for m in methods:
            people=[dict(cohort=c,person=p,method=m,**metrics(j,m,methods)) for p,j in h.groupby("person")]
            sub.extend(people)
            x=pd.DataFrame(people)
            r=dict(cohort=c,method=m,persons=len(x),persons_with_output=int(x.mae.notna().sum()),events=len(h),
                   valid=int(x.valid.sum()),common_events=int(x.common_n.sum()),prior_tick=int(x.prior_tick.sum()))
            for k in ["mae","common_mae","l60","coverage","hit10","l30","l90"]:
                r[k]=x[k].mean();r[k+"_lo"],r[k+"_hi"]=ci(x[k])
            summary.append(r);micro.append(dict(cohort=c,method=m,**metrics(h,m,methods)))
        pp=pd.DataFrame([row for row in sub if row["cohort"]==c])
        for a,b in combinations(methods,2):
            aa=pp[pp.method==a].set_index("person");bb=pp[pp.method==b].set_index("person")
            for k in ["mae","common_mae","l60","coverage","hit10"]:
                v=aa[k]-bb[k];lo,hi=ci(v)
                pairs.append(dict(cohort=c,first=a,second=b,metric=k,people=v.count(),delta=v.mean(),lo=lo,hi=hi,
                                  below_zero=int(v.lt(0).sum())))
                pdiffs.extend(dict(cohort=c,person=p,first=a,second=b,metric=k,delta=x) for p,x in v.items())
    for name,rows in [("primary",summary),("subjects",sub),("paired",pairs),("subject_differences",pdiffs),("micro",micro)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
def segments(mask,t,cad):
    pos=np.flatnonzero(np.asarray(mask))
    if not len(pos):return []
    cuts=np.flatnonzero((np.diff(pos)!=1)|(np.diff(t[pos])!=cad))+1
    return [(a[0],a[-1]+1) for a in np.split(pos,cuts)]
def loss_of_lock(w, methods):
    """Score continuous severe-error runs and observed recovery within each session."""
    episodes=[];burden=[]
    for c,g in w.groupby("cohort"):
        cad=int(g.cadence.iloc[0])
        for m in methods:
            ea=err(g,m);bad=ea.gt(20);events=[];long_error=0.;longest=0
            for stem,h in g.groupby("stem"):
                e=err(h,m).to_numpy();t=h.end_s.to_numpy()
                for s,b in segments(e>20,t,cad):
                    secs=(b-s)*cad;longest=max(longest,secs)
                    if secs>=30:long_error+=e[s:b].sum()
                    if secs<6:continue
                    k=b
                    while k<len(e) and t[k]-t[k-1]==cad and np.isfinite(e[k]) and e[k]>10:k+=1
                    recovered=k<len(e) and t[k]-t[k-1]==cad and np.isfinite(e[k]) and e[k]<=10
                    events.append(dict(cohort=c,stem=stem,person=h.person.iloc[0],method=m,start=t[s],last=t[b-1],duration=secs,
                                       followup_s=cad*(k-s),recovered=recovered))
            episodes.extend(events);rs=[e["followup_s"] for e in events if e["recovered"]]
            burden.append(dict(cohort=c,method=m,events=len(g),missing=int(ea.isna().sum()),severe_s=int(bad.sum()*cad),
                    severe_share_error=ea[bad].sum()/ea.sum(),long_share_error=long_error/ea.sum(),
                    episodes=len(events),episodes_hour=3600*len(events)/(len(g)*cad),longest_s=longest,
                    recovered=len(rs),censored=len(events)-len(rs),observed_recovery_median=np.median(rs) if rs else np.nan))
    return pd.DataFrame(episodes), pd.DataFrame(burden)

def detail(w,out,methods=METHODS):
    episodes, burden = loss_of_lock(w, methods)
    mech=[];starts=[];strata=[]
    for c,g in w.groupby("cohort"):
        for m in methods:
            ea=err(g,m);bad=ea.gt(20)
            for stem,h in g.groupby("stem"):
                e=err(h,m).to_numpy();t=h.end_s.to_numpy()
                outs=np.flatnonzero(np.isfinite(e))
                starts.append(dict(cohort=c,stem=stem,method=m,first_ref=t[0],first_scored_output=t[outs[0]] if len(outs) else np.nan,
                                   missing=int((~np.isfinite(e)).sum()),missing_first60=int((~np.isfinite(e[t<=60])).sum())))
            for phase,sel in [("cold",g.end_s<=60),("later",g.end_s>60)]:
                by_person=[metrics(j,m,methods) for _,j in g[sel].groupby("person")]
                if by_person:
                    s=pd.DataFrame(by_person)
                    strata.append(dict(cohort=c,method=m,phase=phase,people=len(s),events=s.n.sum(),coverage=s.coverage.mean(),l60=s.l60.mean(),mae=s.mae.mean()))
            for grp,mask in [("severe",bad),("other_valid",~bad&ea.notna())]:
                h=g[mask];o=h[[f"opt{i}" for i in range(1,6)]].sub(h.reference,axis=0).abs().min(axis=1)
                row=dict(cohort=c,method=m,group=grp,n=len(h),opt_available=int(o.notna().sum()),
                    opt_near_ref=(o[o.notna()]<=5).mean(),output_near_motion=((h[m]-h.motion).abs().dropna()<=5).mean(),
                    median_motion_rms=h.acc_rms.median())
                cols=[k for k in (m+"_top1",m+"_top2",m+"_top3") if k in h]
                if cols:
                    native=h[h[m+"_age"]==0]
                    near=native[cols].where(native[cols]>0).sub(native.reference,axis=0).abs()
                    row.update(native_events=len(native),pool_available=near.notna().any(axis=1).sum(),
                               any_pool_near=(near.min(axis=1).dropna()<=5).mean(),
                               strongest_near=(near.iloc[:,0].dropna()<=5).mean())
                mech.append(row)
    for name,rows in [("episodes",episodes),("burden",burden),("mechanisms",mech),("startup",starts),("phase",strata)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
