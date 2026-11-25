"""Recompute both study summaries from the retained event, update and intervention tables."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

from score_gru_lock import write_gru_lock
from score_context import summarize
from score_metrics import METHODS, grouping, detail, segments


def summarize_candidates(source, out):
    data = pd.read_csv(source / "observations/candidate_events.csv.gz")
    assert set(data.method) == set(METHODS)
    assert not data.duplicated(["method","stem","end_s"]).any()
    distance = data[["peak1","peak2","peak3"]].sub(data.reference,axis=0).abs()
    nearest, strongest = distance.min(axis=1), distance["peak1"]
    error = (data.hr.where(data.hr.gt(0)) - data.reference).abs()
    data["pattern"] = np.select(
        [error.isna(), nearest.isna(), nearest.gt(5), strongest.gt(5)],
        ["missing_output","empty_pool","no_near_in_top3","near_lower_rank"], default="near_top")
    data["err"] = error
    data["min_distance"] = nearest
    summaries, disagreements = [], []
    for cohort, cohort_rows in data.groupby("cohort"):
        for method in METHODS:
            rows = cohort_rows[cohort_rows.method.eq(method)]
            for group, mask in [("severe", rows.err.gt(20)), ("other_valid", rows.err.le(20))]:
                selected = rows[mask]
                item = dict(cohort=cohort,method=method,group=group,updates=len(selected),
                            with_candidates=int(selected.min_distance.notna().sum()))
                for pattern in ("empty_pool","no_near_in_top3","near_lower_rank","near_top"):
                    item[pattern] = int(selected.pattern.eq(pattern).sum())
                summaries.append(item)
            for stem, recording in rows.groupby("stem"):
                end = recording.end_s.to_numpy()
                for first, after in segments(recording.err.gt(20) & recording.pattern.eq("near_top"),end,2):
                    disagreements.append(dict(cohort=cohort,method=method,stem=stem,start=end[first],
                                              last=end[after-1],nominal_s=2*(after-first)))
    out.mkdir()
    pd.DataFrame(summaries).to_csv(out/"candidate_counts.csv",index=False)
    pd.DataFrame(disagreements).to_csv(out/"observation_output_disagreements.csv",index=False)


def summarize_intervention(windows, out):
    windows = windows.copy()
    windows["ae_factual"] = (windows.factual - windows.reference).abs()
    windows["ae_withheld"] = (windows.withheld - windows.reference).abs()
    windows["delta"] = windows.ae_withheld - windows.ae_factual
    events = windows.groupby(["cohort","stem","onset"]).agg(
        factual_mae=("ae_factual","mean"),withheld_mae=("ae_withheld","mean"),
        delta=("delta","mean"),followup_events=("delta","count")).reset_index()
    stats = events.groupby("cohort").agg(
        onsets=("onset","size"),mean_delta=("delta","mean"),median_delta=("delta","median"),
        improved_gt1=("delta",lambda x: x.lt(-1).sum()),
        worsened_gt1=("delta",lambda x: x.gt(1).sum())).reset_index()
    out.mkdir(exist_ok=True)
    events.to_csv(out/"onsets.csv",index=False)
    stats.to_csv(out/"summary.csv",index=False)


def main(source, out):
    out.mkdir(parents=True,exist_ok=False)
    w = pd.read_csv(source/"events.csv.gz")
    assert len(w)==267268 and w.stem.nunique()==83 and not w.duplicated(["stem","end_s"]).any()
    grouping(w,out)
    detail(w,out)
    ticks = out/"update_ticks"
    ticks.mkdir()
    grouping(w[w.end_s.ge(8)&w.end_s.mod(2).eq(0)],ticks)
    summarize(out,out/"context",w,pd.read_csv(source/"runtime.csv"),out/"models")
    write_gru_lock(w, out/"models")
    summarize_candidates(source,out/"observations")
    summarize_intervention(pd.read_csv(source/"withhold/windows.csv.gz"),out/"withhold")
    print(f"{len(w)} events; {len(METHODS)} classical implementations; four frozen GRU cohort scores.")


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.source,args.out)

