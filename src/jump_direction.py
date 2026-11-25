"""Assess a jump against keeping the preceding reading at the same reference times."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/decision_audit'
ID = ['cohort', 'stem', 'method']
MARGIN = 5.0

def classify(gain, margin):
    return np.select([gain >= margin, gain <= -margin], ['better','worse'], default='small')

def summarize(frame):
    rec = []
    for (cohort, method), group in frame.groupby(['cohort','method']):
        counts = dict(cohort=cohort, method=method, jumps=len(group),
                      incomplete=int((~group.complete).sum()))
        for label in ['better','worse','small']:
            arm = group[group.direction.eq(label)]
            counts[label] = len(arm)
            if label != 'small':
                counts[label+'_eligible'] = int(arm.complete.sum())
                counts[label+'_persistent'] = int(arm.same_direction_all_three.sum())
        rec.append(counts)
    return pd.DataFrame(rec)

def main():
    old = pd.read_csv(OUT/'jumps.csv.gz')
    source = ROOT/'results/classical/observations/candidate_events.csv.gz'
    ticks = pd.read_csv(source, usecols=ID+['end_s','hr','reference']).sort_values(ID+['end_s'])
    g = ticks.groupby(ID)
    before = g.hr.shift()
    prior_ref = g.reference.shift()
    adjacent = g.end_s.diff().eq(2)
    valid = ticks.hr.gt(0) & before.gt(0) & np.isfinite(ticks.reference) & np.isfinite(prior_ref)
    jumps = ticks[valid & adjacent & ticks.hr.sub(before).abs().ge(10)].copy()
    jumps['start'] = jumps.end_s
    jumps['before'] = before.loc[jumps.index]
    jumps['prior_reference'] = prior_ref.loc[jumps.index]
    for offset in (0,2,4):
        right = ticks[ID+['end_s','hr','reference']].rename(columns={
            'hr':f'hr_{offset}', 'reference':f'reference_{offset}'})
        right['start'] = right.end_s - offset
        jumps = jumps.merge(right.drop(columns='end_s'),on=ID+['start'],how='left',validate='one_to_one')
        hr, ref = jumps[f'hr_{offset}'], jumps[f'reference_{offset}']
        jumps[f'gain_{offset}'] = ((jumps.before-ref).abs() - (hr-ref).abs()).where(hr.gt(0) & np.isfinite(hr) & np.isfinite(ref))
    joins = ID+['start']
    jumps = jumps.merge(old[joins+['category']],on=joins,how='outer',indicator=True,validate='one_to_one')
    assert jumps._merge.eq('both').all()
    jumps = jumps.drop(columns='_merge')
    gains = jumps[['gain_0','gain_2','gain_4']]
    jumps['complete'] = gains.notna().all(axis=1)
    assert jumps.complete.equals(jumps.category.ne('incomplete'))
    jumps['direction'] = classify(jumps.gain_0,MARGIN)
    jumps['same_direction_all_three'] = gains.ge(MARGIN).all(axis=1) | gains.le(-MARGIN).all(axis=1)
    jumps['actual_error_reduction'] = (jumps.before-jumps.prior_reference).abs()-(jumps.hr-jumps.reference).abs()
    jumps.to_csv(OUT/'jump_direction_events.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.concat([summarize(jumps),summarize(jumps.assign(cohort='Pooled'))]).to_csv(OUT/'jump_direction_counts.csv',index=False)
    rows=[]
    for (cohort,method), group in pd.concat([jumps,jumps.assign(cohort='Pooled')]).groupby(['cohort','method']):
        for margin in [1,2,5]:
            for metric in ['gain_0','actual_error_reduction']:
                labels=pd.Series(classify(group[metric],margin))
                rows.append(dict(cohort=cohort,method=method,metric=metric,margin=margin,
                        **{label:int(labels.eq(label).sum()) for label in ['better','worse','small']}))
    pd.DataFrame(rows).to_csv(OUT/'jump_direction_sensitivity.csv',index=False)
if __name__=='__main__':
    main()

