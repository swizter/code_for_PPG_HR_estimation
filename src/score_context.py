"""Secondary descriptive summaries of the fixed dataset-by-person mixture and measured replay cost."""
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from score_metrics import METHODS
def summarize(score, out, events, runtime, models, methods=METHODS):
    out.mkdir(parents=True,exist_ok=False)
    sub=pd.read_csv(score/"subjects.csv")
    measures=["mae","common_mae","l60","coverage","hit10"]
    rows=[];deltas=[]
    for measure in measures:
        cohorts=[]
        for _,g in sub.groupby("cohort"):
            v=g.pivot(index="person", columns="method",values=measure).loc[:,list(methods)].to_numpy()
            assert np.isfinite(v).all()
            cohorts.append(v)
        rng=np.random.default_rng(20261119)
        n=sum(map(len,cohorts))
        estimates=sum(v.sum(axis=0) for v in cohorts)/n
        boot=sum(v[rng.integers(len(v),size=(10000,len(v)))].sum(axis=1) for v in cohorts)/n
        for i,m in enumerate(methods):
            lo,hi=np.quantile(boot[:,i],[.025,.975])
            rows.append(dict(method=m,metric=measure,n=n,mean=estimates[i],lo=lo,hi=hi))
        for i,j in combinations(range(len(methods)),2):
            lo,hi=np.quantile(boot[:,i]-boot[:,j],[.025,.975])
            deltas.append(dict(first=methods[i],second=methods[j],metric=measure,delta=estimates[i]-estimates[j],lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(out/"combined.csv",index=False)
    pd.DataFrame(deltas).to_csv(out/"combined_pairs.csv",index=False)
    rt=runtime.copy()
    rt["input_seconds"]=rt.frames/20
    rt["ms_per_input_second"]=1000*rt.seconds/rt.input_seconds
    costs=[]
    for (c,m),g in rt.groupby(["cohort","method"]):
        costs.append(dict(cohort=c,method=m,sessions=len(g),elapsed_sum_s=g.seconds.sum(),input_s=g.input_seconds.sum(),
                          ms_per_input_second=1000*g.seconds.sum()/g.input_seconds.sum(),median_session_ms_per_s=g.ms_per_input_second.median()))
    pd.DataFrame(costs).to_csv(out/"cost.csv",index=False)
    w=events[["cohort","person","reference","gru"]].copy()
    models.mkdir(parents=True,exist_ok=False)
    w["error"]=(w.gru-w.reference).abs();w["valid"]=np.isfinite(w.gru)&w.gru.gt(0)
    assert w.valid.all()
    mm=w.groupby(["cohort","person"]).agg(mae=("error","mean"),coverage=("valid","mean"),events=("valid","size")).reset_index()
    mm.to_csv(models/"frozen_gru_subjects.csv",index=False)
    mm.groupby("cohort").agg(mae=("mae","mean"),coverage=("coverage","mean"),people=("person","nunique"),events=("events","sum")).to_csv(models/"frozen_gru.csv")
