"""Run the published optical integrity + two-layer GRU architecture on a single stream."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from frontend.evidence import GRID, Stream
from frontend.morphology import observe_v2
from integrity import OpticalIntegrity
from observer.adaptive import AdaptiveHead
from observer.stream import ObserverStream
from sequence.online import SequenceHead
from tracking.filter import HistogramTracker, Settings
from tracking.transient import TransientLimiter

ROOT = Path(__file__).resolve().parent


class HeartRateStream:
    def __init__(self, weights=ROOT / 'weights/fold0'):
        weights = Path(weights)
        cfg = json.loads((weights / 'config.json').read_text(encoding='utf8'))
        if set(cfg['v2_branches']) != {'sequence'} or not cfg['optical_integrity']:
            raise ValueError('Expected the frozen single-sequence model with optical protection')
        self.observer = ObserverStream.from_npz(weights / 'observer.npz')
        np.testing.assert_array_equal(self.observer.grid, GRID)
        calibration = cfg['correction_file']
        self.calibration = AdaptiveHead.load(weights / calibration) if calibration else None
        spec = cfg['v2_branches']['sequence']
        self.sequence = SequenceHead.load(weights / spec['file'])
        self.strength = np.float32(spec['strength'])
        self.guard = OpticalIntegrity(GRID)
        self.tracker = HistogramTracker(GRID, Settings(**cfg['settings']))
        self.limiter = TransientLimiter(cfg['window'])
        self.reset()

    def reset(self):
        self.front = Stream()
        self.second = np.empty((20, 4), dtype=np.float64)
        self.observer.reset()
        if self.calibration is not None:
            self.calibration.reset()
        self.sequence.reset()
        self.guard.reset()
        self.tracker.reset()
        self.limiter.reset()

    def push(self, samples):
        """Return (zero-based frame, BPM) pairs after ingesting one or more PPG/ax/ay/az frames."""
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim == 1:
            samples = samples[None, :]
        if samples.ndim != 2 or samples.shape[1] != 4 or not np.isfinite(samples).all():
            raise ValueError('Expected finite [N,4] PPG and acceleration samples')
        output = []
        start = 0
        while start < len(samples):
            phase = self.front.n % 20
            count = min(20 - phase, len(samples) - start)
            block = samples[start:start + count]
            self.second[phase:phase + count] = block
            self.front.push(block)
            start += count
            if self.front.n % 20:
                continue
            x, context = observe_v2(self.front)
            base = self.observer.step(x, context)
            if self.calibration is not None:
                base = self.calibration.step(base)
            logits = np.array(base, dtype=np.float32, copy=True)
            logits += self.strength * self.sequence.step(x, context, base)
            self.guard.push(self.second)
            mask, target = self.guard.step(base)
            if mask:
                logits = np.asarray(target, dtype=np.float32)
            hr = self.limiter.step(self.tracker.predict(logits))
            output.append((self.front.n - 1, hr))
        return output


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wave', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--weights', type=Path, default=ROOT / 'weights/fold0')
    a = ap.parse_args()
    with np.load(a.wave, allow_pickle=False) as wave:
        samples = np.column_stack((wave['ppg'], wave['acc'].T))
    stream = HeartRateStream(a.weights)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'hr_bpm'])
        for start in range(0, len(samples), 257):
            writer.writerows(stream.push(samples[start:start + 257]))

