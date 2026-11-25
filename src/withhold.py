"""Reconstruct the frozen tracker state from PPG/ACC and withhold a single onset update."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from rescore import summarize_intervention
from observations import classic_observations

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"algorithms/classical_tracker"))
from path_decoder import PathTracker
from readout import Display


def run_session(job):
    stem,cohort,onsets,events=job
    with np.load(ROOT/"data/waves"/(stem+".npz")) as sensor:
        scores,weights,factual,config=classic_observations(sensor["sensors"])
    tracker=PathTracker(config["track"],backend="numpy")
    display=Display(config["display"])
    replayed=np.empty(len(scores))
    reference=events.set_index("end_s").reference.to_dict()
    rows=[]
    for i,(z,q) in enumerate(zip(scores,weights)):
        if i+1 in onsets:
            branch=deepcopy(tracker)
            branch_display=deepcopy(display)
            for k in range(i,min(i+31,len(scores))):
                w=0. if k==i else weights[k]
                hr=branch_display.step(branch.step(scores[k],w),w)
                if k>i and k+1 in reference:
                    rows.append((stem,cohort,i+1,k+1,reference[k+1],hr))
        replayed[i]=display.step(tracker.step(z,q),q)
    np.testing.assert_allclose(replayed, factual, rtol=0,atol=.1,equal_nan=True)
    difference=np.abs(replayed[events.end_s.to_numpy(int)-1]-events.classic)
    result=pd.DataFrame(rows,columns=["stem","cohort","onset","end_s","reference","withheld"])
    result["factual"]=replayed[result.end_s.to_numpy(int)-1]
    return result,dict(stem=stem,cohort=cohort,seconds=len(scores),
                       max_replay_difference=np.nanmax(abs(replayed-factual)),
                       max_published_difference=difference.max())


def main(score,out,session,workers):
    events=pd.read_csv(score/"events.csv.gz",usecols=["cohort","stem","end_s","reference","classic"])
    episodes=pd.read_csv(score/"episodes.csv")
    events=events[events.cohort.isin(["WESAD","PPG-DaLiA"])]
    if session:
        events=events[events.stem.eq(session)]
    jobs=[]
    for (cohort,stem),g in events.groupby(["cohort","stem"]):
        onsets=set(episodes.loc[episodes.stem.eq(stem)&episodes.method.eq("classic"),"start"])
        jobs.append((stem,cohort,onsets,g))
    if not jobs:
        raise ValueError("Requested session is outside the two intervention cohorts")
    out.mkdir(exist_ok=False,parents=True)
    if workers==1:
        results=list(map(run_session,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results=list(pool.map(run_session,jobs))
    w=pd.concat([r[0] for r in results],ignore_index=True)
    w["ae_factual"]=(w.factual-w.reference).abs()
    w["ae_withheld"]=(w.withheld-w.reference).abs()
    w["delta"]=w.ae_withheld-w.ae_factual
    w.to_csv(out/"windows.csv.gz",index=False)
    pd.DataFrame(r[1] for r in results).to_csv(out/"parity.csv",index=False)
    summarize_intervention(w,out)
    print(f"{len(jobs)} sessions; {len(w)} paired follow-up observations")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("score",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--session")
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    main(a.score,a.out,a.session,a.workers)
