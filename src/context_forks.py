"""Find abrupt divergences on the common two-second grid, anchored on shared accuracy."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/temporal_context'
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    obs = pd.read_csv(ROOT/'results/classical/observations/candidate_events.csv.gz')
    events = []
    for (cohort,stem), group in obs.groupby(['cohort','stem']):
        ref = group.drop_duplicates('end_s').set_index('end_s').reference.sort_index()
        times = ref.index.to_numpy()
        outputs = group.pivot(index='end_s', columns='method', values='hr')
        err = outputs.sub(ref, axis=0).abs()
        for peer in ['wfpv','joss']:
            for loser,winner in [('classic',peer),(peer,'classic')]:
                near = group[group.method.eq(loser)].set_index('end_s').sort_index()
                accurate = (err[loser].le(10) & err[winner].le(10)).to_numpy()
                split = (err[loser].gt(20) & err[winner].le(10)).to_numpy()
                for i in np.flatnonzero(split):
                    if i<5 or i+2>=len(times) or times[i+2]-times[i-5]!=14:continue
                    if not accurate[i-5:i].all() or not split[i:i+3].all():continue
                    ranks = near.pattern.iloc[i:i+3]
                    absent = ranks.isin(['empty_pool','no_near_in_top3'])
                    leading = ranks.eq('near_top')
                    events.append(dict(cohort=cohort,stem=stem,peer=peer,loser=loser,onset=times[i],
                                       absent=int(absent.sum()),leading=int(leading.sum()),
                                       absent_onset=bool(absent.iloc[0]),leading_onset=bool(leading.iloc[0]),
                                       error_at_onset=err[loser].iloc[i],winner_error=err[winner].iloc[i]))
    ledger=pd.DataFrame(events)
    ledger.to_csv(OUT/'forks.csv',index=False)
    pairs=[]
    for peer in ['wfpv','joss']:
        a=ledger[(ledger.peer==peer)&(ledger.loser=='classic')&ledger.absent_onset]
        b=ledger[(ledger.peer==peer)&(ledger.loser==peer)&ledger.leading_onset]
        for x in a.itertuples():
            for y in b.itertuples():
                pairs.append((-(x.absent+y.leading),int(peer!='wfpv'),int(x.stem!=y.stem),
                      int(x.cohort!=y.cohort),int(x.cohort!='PPG-DaLiA'),x.stem,y.stem,x.onset,y.onset,x.Index,y.Index))
    if not pairs:raise ValueError('No pair satisfied the evidence criteria')
    chosen=ledger.loc[list(min(pairs)[-2:])].copy()
    traces=[]
    for j,z in enumerate(chosen.itertuples()):
        q=obs[(obs.stem==z.stem)&obs.method.isin(['classic',z.peer])&obs.end_s.between(z.onset-16,z.onset+20)].copy()
        q['panel']='AB'[j];q['onset']=z.onset
        traces.append(q)
    chosen.to_csv(OUT/'fork_cases.csv',index=False)
    pd.concat(traces).to_csv(OUT/'fork_traces.csv',index=False)
    print(ledger.groupby(['peer','loser']).size(),chosen.to_string(index=False))
if __name__=='__main__':main()

