"""Independent reconciliation of the score audit and Fig. 1 frequency annotations."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'results/score_rivals'
w=pd.read_csv(out/'readings.csv.gz')
b=pd.read_csv(out/'blocks.csv')
assert len(w)==b.score_times.sum()==263363
assert not w.duplicated(['stem','end_s']).any()
assert w.loc[w.acc_qualified,'archive_motion_agrees'].all()
strong=w[w.rival_deficit.le(.45)].copy()
assert len(strong)==41595 and strong.strong_rival.all()
acc=strong.acc_peak.where(strong.acc_qualified)
motion=pd.concat([abs(strong.rival_rate-k*acc) for k in (.5,1,2)],axis=1).min(axis=1)<=5
pulse=pd.concat([abs(strong.rival_rate-k*strong.reference) for k in (.5,2)],axis=1).min(axis=1)<=5
assert strong.source.eq('both').equals(motion & pulse)
assert strong.source.eq('other').equals(~motion & ~pulse)
assert strong.source.eq('motion_only').equals(motion & ~pulse)
assert strong.source.eq('hr_multiple_only').equals(~motion & pulse)
assert (b.changes>=2).sum()==2169
g=strong[(strong.stem=='PPG-DaLiA__S1') & strong.end_s.between(61,120)].set_index('end_s')
assert g.loc[78:84].source.eq('other').sum()==7 and g.loc[78:84].raw_optical_match.sum()==4
assert g.loc[85,'source']=='motion_only'
assert g.loc[107:113].source.isin(['both','hr_multiple_only']).sum()==7
print('Verified strong rivals, source classifications, minute totals and figure annotations.')

