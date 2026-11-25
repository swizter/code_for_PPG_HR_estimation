"""Render the paired case panels from the exported decision audit."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/decision_audit'
DEST = ROOT / 'figures/decisions'
DEST.mkdir(parents=True, exist_ok=True)
traces = pd.read_csv(SOURCE / 'case_traces.csv')
cases = pd.read_csv(SOURCE / 'case_index.csv').set_index('case')

def text(c, x, y, value, size=9, bold=False):
    c.setFillGray(0)
    c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
    c.drawString(x, y, value)

def line(c, x, y, xx, yy, gray=0, width=1, dash=()):
    c.setStrokeGray(gray)
    c.setLineWidth(width)
    c.setDash(list(dash))
    c.line(x, y, xx, yy)

def plot(number, panels):
    dest = DEST / f'Figure_{number}.pdf'
    c = Canvas(str(dest), pagesize=(490,191), invariant=1)
    c.setTitle('Changes in reported heart rate' if number==2 else 'Disagreement between the leading peak and the previous reading')
    legend = [(8,'Reference',0,()),(100,'Our tracker',0,(5,2)),(191,'WFPV',.50,(1.5,2))] if number==2 else [(8,'Reference',0,()),(100,'Our tracker',0,(5,2))]
    for x,name,g,dash in legend:
        line(c,x,181,x+14,181,g,1.5,dash)
        text(c,x+18,178,name)
    if number==3:
        c.setDash([]);c.setStrokeGray(.25);c.circle(197,181,2)
        text(c,205,178,'Leading candidate')
    c.setFillGray(.87);c.rect(326,177,12,8,stroke=0,fill=1)
    text(c,342,178,'Three scored readings' if number==2 else 'Candidate conflict')
    for idx,(key,title) in enumerate(panels):
        z=cases.loc[key]
        g=traces[traces['case'].eq(key)].sort_values('end_s')
        left=40+idx*245; right=239+idx*245; bottom=38; top=146
        text(c,left-30,158,title,10,True)
        values=g[['reference','hr','wfpv_output' if number==2 else 'peak1']].to_numpy()
        low=10*math.floor((np.nanmin(values)-3)/10)
        high=10*math.ceil((np.nanmax(values)+3)/10)
        step=10 if high-low<=70 else 20
        t0,t1=g.end_s.iloc[[0,-1]]
        def x(t):return left+(t-t0)/(t1-t0)*(right-left)
        def y(v):return bottom+(v-low)/(high-low)*(top-bottom)
        c.setFillGray(.9);c.rect(x(z.start-1),bottom,x(z['last']+1)-x(z.start-1),top-bottom,fill=1,stroke=0)
        for tick in range(low,high+1,step):
            line(c,left,y(tick),right,y(tick),.78,.4)
            c.setFillGray(0);c.setFont('Helvetica',8);c.drawRightString(left-4,y(tick)-2.5,str(tick))
        for col,gray,dash,width in [('wfpv_output',.50,(1.5,2),1.55),('reference',0,(),1.45),('hr',0,(5,2),1.55)]:
            if col=='wfpv_output' and number!=2:continue
            c.setDash(list(dash));c.setLineWidth(width);c.setStrokeGray(gray)
            p=c.beginPath()
            for i,(t,v) in enumerate(zip(g.end_s,g[col])):
                (p.lineTo if i else p.moveTo)(x(t),y(v))
            c.drawPath(p)
        if number==3:
            c.setDash([]);c.setStrokeGray(.23);c.setLineWidth(.8);c.setFillGray(1)
            for t,v in zip(g.end_s,g.peak1):
                if np.isfinite(v):c.circle(x(t),y(v),2,fill=1,stroke=1)
        line(c,left,bottom,right,bottom);line(c,left,bottom,left,top)
        for t in range(int(t0),int(t1)+1,6):
            line(c,x(t),bottom,x(t),bottom-3)
            c.setFont('Helvetica',8);c.setFillGray(0);c.drawCentredString(x(t),bottom-12,str(t))
        c.setFont('Helvetica',9);c.drawCentredString((left+right)/2,9,'Session time (s)')
        c.saveState();c.translate(left-28, (bottom+top)/2);c.rotate(90);c.drawCentredString(0,0,'Heart rate (bpm)');c.restoreState()
    c.save()
    doc=pdfium.PdfDocument(dest)
    doc[0].render(scale=5).to_pil().convert('L').save(dest.with_suffix('.png'),dpi=(360,360))
    doc.close()

plot(2,[('corrective','A   S15   Recovery after a downward jump'),('harmful','B   S2   Loss of accuracy after an upward jump')])
plot(3,[('stable_hold','A   S1   A competing peak for one update'),('trapped_hold','B   S1   A near-reference peak for three updates')])

