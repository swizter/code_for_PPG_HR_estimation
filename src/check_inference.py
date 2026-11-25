"""Verify all reference keys, assets and four representative complete sensor-only replays."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy

from infer import ROOT, METHODS, checked_file

SESSIONS = ("BAMI2_1", "GalaxyPPG__P23_session_002", "PPG-DaLiA__S6", "WESAD_S9")
HR_ATOL = 0.001


def check_sources(table):
    manifest = pd.read_csv(ROOT / "data/manifest.csv").set_index("stem", verify_integrity=True)
    if set(manifest.index) != set(table.stem.unique()) or len(manifest) != 83:
        raise ValueError("Scoring table differs from the 83 recordings in the manifest")
    for stem, session in manifest.iterrows():
        checked_file(ROOT / "data/waves" / (stem + ".npz"), session.wave_sha256)
        label = checked_file(ROOT / "data/labels" / (stem + ".csv"), session.reference_sha256)
        reference = pd.read_csv(label, float_precision="round_trip")
        original = table[table.stem.eq(stem)]
        if len(reference) != session.targets or not original.person.eq(session.person).all() or not original.cohort.eq(session.cohort).all():
            raise ValueError(f"Source identity or count mismatch for {stem}")
        np.testing.assert_array_equal(reference.end_s, original.end_s)
        np.testing.assert_allclose(reference.reference, original.reference, rtol=1e-7, atol=1e-6)


def check_job(stem, method, tmp, table, env):
    out = Path(tmp) / (stem + "_" + method + ".csv")
    command = [sys.executable, str(ROOT / "src/infer.py"), "--session", stem, "--method", method, "--out", str(out)]
    subprocess.run(command, cwd=tmp, env=env, capture_output=True, text=True, check=True)
    observed = pd.read_csv(out, float_precision="round_trip")
    original = table[table.stem.eq(stem)].reset_index(drop=True)
    keys = ["cohort", "person", "stem", "end_s"]
    pd.testing.assert_frame_equal(observed[keys], original[keys], check_exact=True)
    np.testing.assert_array_equal(observed.hr.isna(), original[method].isna())
    np.testing.assert_allclose(observed.hr, original[method], rtol=0, atol=HR_ATOL, equal_nan=True)
    diff = (observed.hr - original[method]).abs()
    return dict(stem=stem, method=method, events=len(original), valid=int(observed.hr.gt(0).sum()),
                max_abs_reference_delta_bpm=float((observed.reference-original.reference).abs().max()),
                max_abs_output_delta_bpm=float(diff.max()), mean_abs_output_delta_bpm=float(diff.mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, default=ROOT / "results/classical/events.csv.gz")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.out.exists() or args.workers < 1:
        p.error("Provide a new output filename and at least one worker")
    table = pd.read_csv(args.events, usecols=["cohort", "person", "stem", "end_s", "reference", *METHODS],
                        float_precision="round_trip")
    if len(table) != 267268 or table.duplicated(["stem", "end_s"]).any():
        raise ValueError("Unexpected reference keys")
    check_sources(table)
    env = {**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "PYTHONDONTWRITEBYTECODE":"1"}
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(check_job, stem, method, tmp, table, env) for stem in SESSIONS for method in METHODS]
        records = [job.result() for job in jobs]
    with args.events.open("rb") as f:
        published_sha = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(outcome="pass", at_utc=datetime.now(timezone.utc).isoformat(),
                  machine=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, pandas=pd.__version__, events=267268, wave_assets_verified=83,
                  reference_assets_and_event_keys_verified=83, reference_rtol=1e-7, reference_atol_bpm=1e-6,
                  hr_rtol=0, hr_atol_bpm=HR_ATOL, identical_missing_masks=True,
                  published_event_sha256=published_sha, checked_recordings=list(SESSIONS), records=records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n", encoding="utf8")
    print("83 assets and reference axes verified; 16 complete replays within", HR_ATOL, "BPM")


if __name__ == "__main__":
    main()

