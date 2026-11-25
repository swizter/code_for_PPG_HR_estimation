"""Recreate optical, motion and algorithm-specific peaks on one session."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"algorithms/classical_tracker"))
sys.path.insert(0, str(ROOT/"algorithms/joss"))
sys.path.insert(0, str(ROOT/"algorithms/wfpv"))
from inference import HeartRateStream
from estimator import estimate_diagnostics
from wfpv import WFPV


def classic_observations(wave):
    stream = HeartRateStream()
    scores, weights = [], []
    step = stream.decoder.step
    def capture(z, quality):
        scores.append(np.array(z, dtype=np.float32, copy=True))
        weights.append(float(bool(quality)))
        return step(z, quality)
    stream.decoder.step = capture
    estimate = np.asarray(stream.push(wave))[:,1]
    return np.asarray(scores), np.asarray(weights), estimate, stream.config


def top_three(score, grid):
    if not np.isfinite(score).all() or np.ptp(score)==0:
        return np.full(3,np.nan)
    peaks=find_peaks(np.r_[-np.inf,score,-np.inf])[0]-1
    peaks=peaks[np.argsort(-score[peaks],kind="stable")][:3]
    out=np.full(3,np.nan)
    out[:len(peaks)]=grid[peaks]
    return out


def raw_spectrum(wave):
    grid=np.fft.rfftfreq(2048,1/20)*60
    within=(grid>=40)&(grid<=210)
    f=grid[within]
    fft=np.fft.rfft((wave-wave.mean(0))*np.hanning(160)[:,None],2048,axis=0)
    power=abs(fft[within])**2
    optical=power[:,0]
    peaks=find_peaks(np.r_[-np.inf,optical,-np.inf],distance=int(np.ceil(6/(f[1]-f[0]))))[0]-1
    ranked=peaks[np.argsort(-optical[peaks],kind="stable")][:5] if optical.max()>0 else []
    out=np.full(5,np.nan)
    out[:len(ranked)]=f[ranked]
    motion=power[:,1:].sum(1)
    return [*out,f[np.argmax(motion)] if motion.max()>0 else np.nan,np.sqrt(np.var(wave[:,1:],axis=0).sum())]


def wfpv_update(tracker,block):
    # Read the two retained local variables after the unmodified online update.
    peaks=np.full(3,np.nan)
    target=WFPV.update.__code__
    def tap(frame,event,arg):
        nonlocal peaks
        if frame.f_code is target:
            frame.f_trace_lines=False
            if event=="return" and "score" in frame.f_locals:
                peaks=top_three(frame.f_locals["score"],frame.f_locals["freq"]*60)
            return tap
        return None
    previous_trace=sys.gettrace()
    sys.settrace(tap)
    try:hr=tracker.update(block)
    finally:sys.settrace(previous_trace)
    return hr,peaks


def main(stem,out):
    with np.load(ROOT/"data/waves"/(stem+".npz")) as sensor:wave=sensor["sensors"]
    scores,_,classic_hr,_=classic_observations(wave)
    ends,joss_hr,joss=estimate_diagnostics(wave[:,0],wave[:,1:],fs=20)
    tracker=WFPV()
    diag,raw=[],[]
    for end_s in range(8,len(wave)//20+1):
        window=wave[20*end_s-160:20*end_s].astype(float)
        raw.append([end_s,*raw_spectrum(window)])
        if end_s%2:
            continue
        i=(end_s-8)//2
        assert ends[i]==end_s
        hr,peaks=wfpv_update(tracker,window)
        diag.append([end_s,"wfpv",hr,*peaks])
        diag.append([end_s,"classic",classic_hr[end_s-1],*top_three(scores[end_s-1],np.arange(40,211,2))])
        diag.append([end_s,"joss",joss_hr[i],*(joss[f"top{rank}"][i] for rank in (1,2,3))])
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(diag,columns=["end_s","method","hr","peak1","peak2","peak3"]).to_csv(out/"candidate_updates.csv",index=False)
    pd.DataFrame(raw,columns=["end_s","opt1","opt2","opt3","opt4","opt5","motion","acc_rms"]).to_csv(out/"optical_motion.csv",index=False)
    print(f"{len(diag)//3} two-second algorithm updates and {len(raw)} one-second optical windows")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("session")
    p.add_argument("out",type=Path)
    a=p.parse_args();main(a.session,a.out)
