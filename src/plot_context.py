"""Make monochrome decision figures from the released case traces and score arrays."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/temporal_context'
DEST=ROOT/'figures/temporal_context'
DEST.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelsize':8.5,'axes.titlesize':9,'axes.titleweight':'bold','xtick.labelsize':8,'ytick.labelsize':8,
    'legend.fontsize':8,'pdf.fonttype':42,'lines.linewidth':1.55})
traces=pd.read_csv(SRC/'context_traces.csv')

def save(fig,n):
    for ext in ['pdf','png']:
        fig.savefig(DEST/f'Figure_{n}.{ext}',dpi=360,facecolor='white')
    plt.close(fig)

from plot_score_rivals import draw as map_plot

def forks():
    f=pd.read_csv(SRC/'fork_traces.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.65))
    fig.subplots_adjust(left=.082,right=.98,top=.73,bottom=.21,wspace=.27)
    for ax,panel,title,loser in zip(axes,'AB',['A   Our tracker leaves the reference','B   JOSS leaves the reference'],['classic','joss']):
        a=f[(f.panel==panel)&(f.method==loser)];x=a.end_s-a.onset
        ax.fill_between(x,a.reference-5,a.reference+5,color='.89',lw=0)
        for rank in ([1,2,3] if panel=='A' else [1]):
            ax.scatter(x,a[f'peak{rank}'],s=14,facecolors='white',edgecolors='.42',linewidths=.7,zorder=2.5,
                       label='Candidate' if rank==1 else None)
        for name,ls,color in [('Reference','-','black'),('Our tracker','--','black'),('JOSS',':','.33')]:
            g=a if name=='Reference' else f[(f.panel==panel)&(f.method==('classic' if name=='Our tracker' else 'joss'))]
            ax.plot(g.end_s-g.onset,g['reference' if name=='Reference' else 'hr'],ls=ls,color=color,lw=1.6,label=name)
        ax.axvline(0,color='.45',lw=.85)
        ax.set_title(title,loc='left')
        ax.set(xlabel='Seconds from first severe reading',xlim=(-16,20),xticks=[-16,-8,0,8,16])
    axes[0].set_ylabel('Heart rate (bpm)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
    save(fig,2)

def history():
    per=pd.read_csv(SRC/'paired_blocks.csv.gz')
    g=per[(per.cohort=='PPG-DaLiA')&(per.contrast=='history')&(per.horizon==10)&(per.delta>=10)].copy()
    g['distance']=(g.delta-g.delta.median()).abs()
    less=g.sort_values(['distance','stem','start']).iloc[0]
    first=traces[traces['case']=='history']
    allw=pd.read_csv(SRC/'context_windows.csv.gz')
    second=allw[(allw.stem==less.stem)&(allw.start==less.start)]
    pd.concat([first.assign(panel='A'),second.assign(panel='B')],ignore_index=True).to_csv(SRC/'history_cases.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7,2.70))
    fig.subplots_adjust(left=.082,right=.98,top=.76,bottom=.21,wspace=.25)
    for ax,w,title in zip(axes,[first,second],['A   Continuity improves early accuracy','B   Restart improves early accuracy']):
        x=w.end_s-w.start
        ax.axvspan(-.5,9.5,color='.91')
        for col,ls,name in [('reference','-','Reference'),('warm','--','Continuous tracker'),('cold',':','Restarted tracker')]:
            ax.plot(x,w[col],color='black' if col=='reference' else '.28',ls=ls,label=name,lw=1.6)
        ax.set(xlabel='Seconds from block start',xlim=(-.5,59.5),xticks=[0,15,30,45,59])
        ax.set_title(title,loc='left')
    axes[0].set_ylabel('Heart rate (bpm)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
    save(fig,5)

def full_recording():
    case=pd.read_csv(SRC/'whole_session_case.csv').iloc[0]
    win=pd.read_csv(SRC/'whole_session_windows.csv.gz')
    w=win[win.stem==case.stem]
    zoom=w[w.end_s.between(case.start,case.start+59)]
    fig,axs=plt.subplots(2,2,figsize=(7,3.98),sharey='row')
    fig.subplots_adjust(left=.09,right=.98,top=.88,bottom=.12,wspace=.12,hspace=.48)
    for col,(arm,title) in enumerate([('causal_grid','A   Real-time path'),('retro_grid','B   Retrospective path')]):
        for row,(group,x,xlabel) in enumerate([(w,w.end_s/60,'Session time (min)'),(zoom,zoom.end_s,'Session time (s)')]):
            ax=axs[row,col]
            ax.plot(x,group.reference,color='.48',lw=1.30,label='Reference')
            ax.plot(x,group[arm],color='black',lw=.70 if row==0 else 1.35,ls='-' if row==0 else '--',label='Decoded rate')
            if row==0:
                ax.axvspan(case.start/60,(case.start+59)/60,color='.65',alpha=.45)
                ax.plot((case.start+29.5)/60,.97,marker='v',ms=4,color='.3',transform=ax.get_xaxis_transform())
                ax.set_title(title,loc='left');ax.set_ylim(min(w.reference.min(),w.causal_grid.min(),w.retro_grid.min())-6,max(w.reference.max(),w.causal_grid.max(),w.retro_grid.max())+6)
            ax.set(xlim=(x.min(),x.max()),xlabel=xlabel)
            if col==0:ax.set_ylabel('Heart rate (bpm)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    save(fig,6)
map_plot()
forks()
history()
full_recording()

# The unchanged jump and conflict panels are Figures 3 and 4 in the current manuscript.
from shutil import copyfile
for old,new in [(2,3),(3,4)]:
    for ext in ['pdf','png']:
        copyfile(ROOT/f'figures/decisions/Figure_{old}.{ext}', DEST/f'Figure_{new}.{ext}')
