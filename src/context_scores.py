"""Reconstruct the frozen decoder inputs once per session. Usage: python src/context_scores.py CACHE [--workers 6]."""
import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from observations import classic_observations

ROOT = Path(__file__).resolve().parents[1]

def capture(job):
    stem, cache = job
    target = cache / (stem + '.npz')
    if target.exists():
        return stem
    with np.load(ROOT / 'data/waves' / (stem + '.npz')) as data:
        score, weight, output, config = classic_observations(data['sensors'])
    assert config['track'] == 'path105' and config['display'] == 'guard'
    temp = target.with_suffix('.part.npz')
    np.savez_compressed(temp, score=score, weight=weight, output=output)
    os.replace(temp, target)
    return stem

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    stems = pd.read_csv(ROOT / 'data/manifest.csv').stem.tolist()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stem in pool.map(capture, [(s,args.cache) for s in stems]):
            print(stem, flush=True)

