"""Verify published diagnostic counts against source readings."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
a=root/'results/decision_audit'
w=pd.read_csv(root/'results/classical/observations/candidate_events.csv.gz')
raw=pd.read_csv(root/'results/classical/events.csv.gz',usecols=['stem','end_s']+['opt'+str(i) for i in range(1,6)])
k=['cohort','stem','method']
w=w.sort_values(k+['end_s'])
g=w.groupby(k)
e=(w.hr-w.reference).abs()
assert np.allclose(w.err,e,equal_nan=True)
severe=w[w.hr.gt(0)&(e>20)].merge(raw,on=['stem','end_s'],validate='many_to_one')
near=severe[['peak1','peak2','peak3']].sub(severe.reference,axis=0).abs()<=5
severe['check_rank']=np.select([near.peak1,near.any(axis=1)],['near_top','near_lower_rank'],default='no_near_in_top3')
severe['check_raw']=severe[['opt'+str(i) for i in range(1,6)]].sub(severe.reference,axis=0).abs().le(5).any(axis=1)
ca=pd.read_csv(a/'candidate_counts.csv')
assert severe.groupby(['cohort','method','check_rank','check_raw']).size().to_dict()==ca.set_index(['cohort','method','pattern','raw_near']).updates.to_dict()
jump=(g.hr.diff().abs()>=10)&g.end_s.diff().eq(2)&w.hr.gt(0)&g.hr.shift().gt(0)
complete=(g.end_s.shift(-2)-w.end_s).eq(4)&g.hr.shift(-1).gt(0)&g.hr.shift(-2).gt(0)
eg=e.groupby([w[x] for x in k])
errors=pd.concat([e,eg.shift(-1),eg.shift(-2)],axis=1)
conditions=[~complete,eg.shift().gt(20)&errors.le(10).all(axis=1),eg.shift().le(10)&errors.gt(20).all(axis=1)]
w['category']=np.select(conditions,['incomplete','corrective','harmful'],default='other')
j=pd.read_csv(a/'jumps.csv.gz')
assert w[jump].set_index(k+['end_s']).category.to_dict()==j.set_index(k+['start']).category.to_dict()
c=pd.read_csv(a/'conflicts.csv.gz').sort_values(k+['start'])
assert (c['last']-c.start).eq(2*(c.updates-1)).all()
assert (c.start>c.groupby(k)['last'].shift().fillna(-1)).all()
assert abs(c.first_peak-c.anchor).gt(20).all() and abs(c.end_peak-c.anchor).gt(20).all()
assert abs(c.first_peak-c.end_peak).le(10).all()
assert c.state.eq('held').equals(abs(c.end_hr-c.anchor).le(10))
assert c.state.eq('followed').equals(abs(c.end_hr-c.end_peak).le(10))
s=pd.read_csv(a/'case_index.csv')
assert s.start.tolist()==[58,4264,504,1076]
h=pd.read_csv(a/'holding_patterns.csv'); h=h[h.method.eq('classic')].groupby('stratum').sum(numeric_only=True)
assert h.loc['single','accurate_hold']==1916 and h.loc['repeated','severe_hold_near_peak']==164
print('Verified candidate counts, jump outcomes, conflict invariants and case times.')
