"""Trailing time--frequency and beat evidence, independent of any HR estimate.

The only sensor inputs are PPG and acceleration in g at 20 Hz.  The feature
axis is fixed, so a missing peak does not remove a physiological hypothesis.
"""
import numpy as np
from scipy import fft, signal
from numpy.lib.stride_tricks import sliding_window_view

FS = 20
GRID = np.arange(40, 211, 2, dtype=np.float32)
WINDOWS = (6, 12, 20)
MAX_SAMPLES = FS * max(WINDOWS)
NFFT = 512
SPECTRUM = ("ppg", "clean", "imu", "harmonic_ppg", "harmonic_clean")
FEATURE_NAMES = tuple(f"{ch}_{sec}s" for sec in WINDOWS for ch in SPECTRUM) + (
    "half_ppg_12s", "half_clean_12s", "acf_ppg_12s", "acf_clean_12s",
    "beats_pos_short", "beats_neg_short", "beats_pos_long", "beats_neg_long")
CONTEXT_NAMES = tuple(f"{ch}_{sec}s" for sec in WINDOWS for ch in
    ("motion_log_level", "retained_energy", "spectral_concentration")) + ("observed_fraction",)
SOS = signal.butter(3, (0.46, 7.0), btype="bandpass", fs=FS, output="sos")
PULSE_SOS = signal.butter(2, (0.46, 3.8), btype="bandpass", fs=FS, output="sos")
D = len(FEATURE_NAMES)


def filter_series(samples, offsets, state, pulse_state, past_acc):
    """Carry filter and regression-reference delays between arbitrary input blocks."""
    raw = np.column_stack((samples, np.linalg.norm(samples[:, 1:4], axis=1)))
    filtered, state = signal.sosfilt(SOS, raw-offsets, axis=0, zi=state)
    pulses, pulse_state = signal.sosfilt(PULSE_SOS, raw[:, 0]-offsets[0], zi=pulse_state)
    motion = filtered[:, 1:].astype(np.float32)
    ref = np.concatenate((past_acc, motion))
    n = len(motion)
    delayed = [ref[4-lag:4-lag+n] for lag in (0, 2, 4)]
    fields = np.column_stack((filtered[:, 0], *delayed, pulses)).astype(np.float32)
    return fields, state, pulse_state, ref[-4:].copy()


def initialize(samples):
    offsets = np.r_[samples[0], np.linalg.norm(samples[0, 1:])]
    return offsets, np.zeros((len(SOS), 2, 5)), np.zeros((len(PULSE_SOS), 2)), np.zeros((4, 4), np.float32)


def interp_rows(arr, at):
    lo = np.floor(at).astype(int)
    fract = (at-lo).astype(np.float32)
    return arr[:, lo]*(1-fract) + arr[:, lo+1]*fract


def spectral_shape(power, bpm):
    normalized = power / np.maximum(power[:, 16:91].max(axis=1, keepdims=True), 1.e-16)
    return np.log1p(16*np.minimum(4, interp_rows(normalized, bpm*NFFT/(FS*60))))/np.log(17.)


def corr(rows):
    # Normalized correlation between each trailing window and a delayed copy.
    rows = rows - rows.mean(axis=1, keepdims=True)
    fourier = fft.rfft(rows, n=512)
    cov = fft.irfft(fourier.real**2 + fourier.imag**2, n=512)[:, :34]
    cum = np.column_stack((np.zeros(len(rows)), np.cumsum(rows.astype(np.float64)**2, axis=1)))
    lags = np.arange(34)
    denom = np.sqrt(np.maximum(cum[:, rows.shape[1]-lags]*(cum[:, -1:] - cum[:, lags]), 1.e-16))
    return np.clip(interp_rows(cov/denom, FS*60/GRID), -1, 1)


def beat_map(pulse, seconds):
    """Soft interval histogram from both independent pulse polarities."""
    out = np.zeros((len(pulse),len(GRID),2), np.float32)
    n = FS*seconds
    for b, row in enumerate(pulse[:, -n:]):
        scale = float(np.std(row))
        if scale < 1.e-8:
            continue
        for ch, polarity in enumerate((1,-1)):
            pos, props = signal.find_peaks(polarity*row, prominence=.35*scale, distance=5)
            if len(pos) < 2:
                continue
            # Parabolic interpolation suppresses 20 Hz beat-interval quantization.
            vals = polarity*row
            yprev, y, ynext = vals[pos-1], vals[pos], vals[pos+1]
            offsets = np.clip(.5*(ynext-yprev)/np.maximum(2*y-yprev-ynext,1.e-12),-.5,.5)
            bpm = 60*FS/np.diff(pos+offsets)
            amp = props["prominences"]
            w = np.minimum(3, np.sqrt(amp[1:]*amp[:-1])/scale)
            w *= np.exp((pos[1:]-n)/(.55*n))
            valid = (bpm>=35)&(bpm<=225)
            if valid.any():
                bw = 2.8 + .025*bpm[valid]
                kernel = np.exp(-.5*((GRID[:,None]-bpm[valid])/bw)**2)
                out[b,:,ch] = kernel@w[valid]/max(1.0, w.sum())
    return out


def describe(blocks, frame):
    """blocks [batch,400,14], all samples through the queried frame, inclusive."""
    x, ctx = [], []
    extras = []
    for sec in WINDOWS:
        size = sec*FS
        data = np.ascontiguousarray(blocks[:, -size:, :13])
        ppg, ref = data[:, :, 0], data[:, :, 1:]
        ref = ref-ref.mean(axis=1,keepdims=True)
        ppg = ppg-ppg.mean(axis=1,keepdims=True)
        # Window-local Tikhonov-regression projection. All fits end at this event.
        transpose = np.swapaxes(ref,1,2)
        gram = transpose@ref
        energy = np.trace(gram,axis1=1,axis2=2)/12
        gram[:, np.arange(12), np.arange(12)] += (.035*energy + 1.e-8)[:,None]
        coeff = np.linalg.solve(gram,(transpose@ppg[:,:,None]))
        clean = ppg-(ref@coeff)[:,:,0]
        window = np.hanning(size).astype(np.float32)
        spectra = fft.rfft(window[None,:,None]*np.concatenate(
            (ppg[:,:,None], clean[:,:,None],ref[:,:,:4]), axis=2), n=NFFT, axis=1)
        power = spectra.real**2+spectra.imag**2
        raw, reduced = power[:,:,0],power[:,:,1]
        imu = power[:,:,2:].sum(axis=2)
        x.extend([spectral_shape(raw,GRID), spectral_shape(reduced,GRID), spectral_shape(imu,GRID),
                  spectral_shape(raw,2*GRID), spectral_shape(reduced,2*GRID)])
        ctx.extend([np.log1p(50*np.sqrt(energy/size)), np.mean(clean**2,axis=1)/np.maximum(np.mean(ppg**2,axis=1),1.e-12),
                    reduced[:,16:91].max(axis=1)/np.maximum(reduced[:,16:91].sum(axis=1),1.e-12)])
        if sec==12:
            extras=[spectral_shape(raw,GRID/2),spectral_shape(reduced,GRID/2),corr(ppg),corr(clean)]
    beat_short = beat_map(blocks[:,:,-1],8)
    beat_long = beat_map(blocks[:,:,-1],18)
    features = np.concatenate((np.stack(x+extras,axis=2),beat_short,beat_long),axis=2)
    ctx.append(np.minimum(1,(frame+1)/MAX_SAMPLES))
    return features.astype(np.float32), np.stack(ctx,axis=1).astype(np.float32)


def extract(ppg, acc, frame, batch=64):
    """Batch implementation; each event has exactly the same receptive field as Stream."""
    frame = np.asarray(frame, dtype=np.int64)
    if frame.ndim!=1 or np.any(np.diff(frame)<=0) or np.any((frame<0)|(frame>=len(ppg))):
        raise ValueError("frames must be sorted valid sample indices")
    samples = np.column_stack((ppg,np.asarray(acc).T)).astype(np.float64)
    if samples.shape!=(len(ppg),4) or not np.isfinite(samples).all():
        raise ValueError("expected finite PPG[n], ACC[3,n]")
    fields,*_ = filter_series(samples,*initialize(samples))
    prefix = np.pad(fields,((MAX_SAMPLES-1,0),(0,0)))
    views = sliding_window_view(prefix,MAX_SAMPLES,axis=0).swapaxes(1,2)
    xs,cs=[],[]
    for start in range(0,len(frame),batch):
        idx=frame[start:start+batch]
        x,c=describe(views[idx],idx)
        xs.append(x);cs.append(c)
    return np.concatenate(xs),np.concatenate(cs)


class Stream:
    """Call push with N synchronized samples in frame order, then observe at desired cadence."""
    def __init__(self):
        self.n = 0
        self.history = np.zeros((MAX_SAMPLES,14),np.float32)

    def push(self, samples):
        samples=np.atleast_2d(np.asarray(samples,dtype=np.float64))
        if samples.shape[1]!=4 or not len(samples) or not np.isfinite(samples).all():
            raise ValueError("push expects finite [N,4] of PPG, ax, ay, az")
        if not self.n:
            self.offsets,self.state,self.pulse_state,self.past_acc=initialize(samples)
        fields,self.state,self.pulse_state,self.past_acc=filter_series(samples,self.offsets,self.state,self.pulse_state,self.past_acc)
        self.history=np.concatenate((self.history,fields))[-MAX_SAMPLES:].copy()
        self.n+=len(samples)

    def observe(self):
        if not self.n:
            raise ValueError("no samples")
        x,ctx=describe(self.history[None,:,:],np.array([self.n-1]))
        return x[0],ctx[0]

