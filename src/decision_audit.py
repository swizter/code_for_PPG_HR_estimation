"""Score candidate evidence, jumps and conflicts on archived two-second updates."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/decision_audit'
CASE_COHORTS = ['PPG-DaLiA','WESAD']

def load():
    base = ROOT/'results/classical'
    keys = ['cohort','stem','end_s']
    raw = pd.read_csv(base/'events.csv.gz', usecols=keys+[f'opt{i}' for i in range(1,6)])
    obs = pd.read_csv(base/'observations/candidate_events.csv.gz')
    return obs.merge(raw, on=keys, how='left', validate='many_to_one',indicator=True).sort_values(['cohort','stem','method','end_s'])

def scan(group, jumps, conflicts):
    times = group.end_s.to_numpy()
    output = group.hr.to_numpy()
    reference = group.reference.to_numpy()
    peak = group.peak1.to_numpy()
    error = abs(output - reference)
    valid = np.isfinite(output) & (output > 0) & np.isfinite(reference)
    identity = {key: group[key].iloc[0] for key in ('cohort', 'stem', 'method')}

    def complete(first, last):
        return (first >= 0 and last < len(times)
                and times[last] - times[first] == 2 * (last - first)
                and valid[first:last + 1].all())

    for i in np.flatnonzero(abs(np.diff(output)) >= 10) + 1:
        if not complete(i - 1, i):
            continue
        category = 'other'
        if not complete(i, i + 2):
            category = 'incomplete'
        elif error[i - 1] > 20 and (error[i:i + 3] <= 10).all():
            category = 'corrective'
        elif error[i - 1] <= 10 and (error[i:i + 3] > 20).all():
            category = 'harmful'
        prior = error[i - 3:i]
        stable = complete(i - 3, i - 1) and ((prior > 20).all() or (prior <= 10).all())
        jumps.append(dict(**identity, start=times[i], before=output[i - 1], after=output[i],
                          reference=reference[i], delta=output[i] - output[i - 1],
                          prior_error=error[i - 1], category=category, stable_prior=stable))

    i = 1
    while i < len(times):
        if not complete(i - 1, i) or not np.isfinite(peak[i]) or abs(peak[i] - output[i - 1]) <= 20:
            i += 1
            continue
        anchor = output[i - 1]
        first_peak = peak[i]
        j = i
        while (complete(j, j + 1) and abs(peak[j + 1] - first_peak) <= 10
               and abs(peak[j + 1] - anchor) > 20):
            j += 1
        state = 'intermediate'
        if abs(output[j] - anchor) <= 10:
            state = 'held'
        elif abs(output[j] - peak[j]) <= 10:
            state = 'followed'
        quality = 'accurate' if error[j] <= 10 else 'severe' if error[j] > 20 else 'intermediate'
        interval = slice(i, j + 1)
        conflicts.append(dict(
            **identity, start=times[i], last=times[j], updates=j - i + 1,
            stratum='single' if i == j else 'repeated', anchor=anchor, first_peak=first_peak,
            end_hr=output[j], end_peak=peak[j], end_ref=reference[j], state=state, quality=quality,
            old_accurate_all=(abs(reference[interval] - anchor) <= 10).all(),
            peak_near_all=(abs(reference[interval] - peak[interval]) <= 5).all(),
            held_all=(abs(output[interval] - anchor) <= 10).all()))
        i = j + 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w = load()
    keys = ['cohort', 'method']
    assert w._merge.eq('both').all() and not w.duplicated(['stem', 'end_s', 'method']).any()
    raw = w[[f'opt{i}' for i in range(1, 6)]]
    w['raw_near'] = raw.sub(w.reference, axis=0).abs().min(axis=1).le(5)
    severe = w[w.err.gt(20) & w.hr.gt(0)].copy()
    # An empty processed list also has no candidate near the reference.
    severe['pattern'] = severe.pattern.replace('empty_pool', 'no_near_in_top3')
    severe.groupby(keys + ['pattern', 'raw_near']).size().rename('updates').to_csv(OUT/'candidate_counts.csv')
    jumps, conflicts = [], []
    for _, group in w.groupby(['cohort', 'stem', 'method']):
        scan(group, jumps, conflicts)
    j = pd.DataFrame(jumps)
    c = pd.DataFrame(conflicts)
    for name, events in [('jumps', j), ('conflicts', c)]:
        events.to_csv(OUT / f'{name}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    j.groupby(keys + ['category']).size().rename('events').to_csv(OUT/'jump_counts.csv')
    c.groupby(keys + ['stratum', 'state', 'quality']).size().rename('events').to_csv(OUT/'conflict_counts.csv')
    # Count the two specific holding patterns over all conflicts, independently of case selection.
    c['accurate_hold'] = c.held_all & c.old_accurate_all & c.quality.eq('accurate')
    c['severe_hold_near_peak'] = c.held_all & c.peak_near_all & c.quality.eq('severe')
    c.groupby(keys+['stratum']).agg(conflicts=('start','size'), accurate_hold=('accurate_hold','sum'),
                                     severe_hold_near_peak=('severe_hold_near_peak','sum')).to_csv(OUT/'holding_patterns.csv')
    # Choose non-extreme examples from the two established diagnostic cohorts.
    selected=[]
    for typ,frame,metric in [
        ('corrective',j[j.category.eq('corrective') & j.stable_prior],'delta'),
        ('harmful',j[j.category.eq('harmful') & j.stable_prior],'delta'),
        ('stable_hold',c[c.stratum.eq('single') & c.accurate_hold],'updates'),
        ('trapped_hold',c[c.updates.ge(3) & c.held_all & c.peak_near_all & c.quality.eq('severe')],'updates')]:
        a=frame[frame.cohort.isin(CASE_COHORTS)].copy()
        # Require six available grid readings on either side for figure context.
        options=[]
        for (stem,m),group in a.groupby(['stem','method']):
            g=w[(w.stem==stem)&(w.method==m)].set_index('end_s')
            good=set(g.index[g.hr.notna() & g.hr.gt(0)])
            for r in group.itertuples():
                last=getattr(r,'last',r.start+4)
                if set(range(r.start-12,last+13,2))<=good:
                    if typ == 'stable_hold':
                        next_tick = g.loc[r.start + 2]
                        if not abs(next_tick.peak1 - next_tick.reference) <= 5:
                            continue
                    options.append(r.Index)
        a=a.loc[options]
        if (a.method=='classic').any():a=a[a.method=='classic']
        values=a[metric].abs()
        z=a.assign(dist=(values-values.median()).abs()).sort_values(['dist','cohort','stem','start','method']).iloc[0]
        selected.append(dict(case=typ,cohort=z.cohort,stem=z.stem,method=z.method,start=z.start,last=z.get('last',z.start+4)))
    ss = pd.DataFrame(selected)
    ss.to_csv(OUT/'case_index.csv', index=False)
    traces=[]
    for r in ss.itertuples():
        a=w[(w.stem==r.stem)&w.method.eq(r.method)&w.end_s.between(r.start-12,r.last+12)].copy()
        comparator = w[w.stem.eq(r.stem) & w.method.eq('wfpv')].set_index('end_s').hr
        a['wfpv_output'] = a.end_s.map(comparator)
        a['case'] = r.case
        traces.append(a)
    pd.concat(traces).to_csv(OUT/'case_traces.csv',index=False)

if __name__=='__main__':main()

