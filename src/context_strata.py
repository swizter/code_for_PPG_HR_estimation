"""Stratify the first-ten-second paired contrasts by the prespecified minute-level score pattern."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/temporal_context'
df=pd.read_csv(OUT/'paired_blocks.csv.gz')
df=df[df.horizon.eq(10) & df.paired.gt(0)]
rows=[]
for key,g in df.groupby(['cohort','contrast','landscape']):
    participant=g.groupby('person')[['left_error','right_error','delta']].mean()
    rows.append(dict(cohort=key[0],contrast=key[1],landscape=key[2],blocks=len(g),participants=len(participant),
                     **participant.mean().to_dict(),improved_over_1=(g.delta < -1).sum(),worsened_over_1=(g.delta > 1).sum()))
pd.DataFrame(rows).to_csv(OUT/'stratified.csv',index=False)

