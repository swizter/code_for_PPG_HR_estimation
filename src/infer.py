"""Replay a frozen estimator on the complete sensor stream, then join reference events."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ROOT / "algorithms"
METHODS = ("gru", "classic", "joss", "wfpv")


def checked_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Input SHA-256 mismatch: {path.name}")
    return path


def estimate(method, sensors, fold):
    if method in ("gru", "classic"):
        folder = ALGORITHMS / ("model" if method == "gru" else "classical_tracker")
        sys.path.insert(0, str(folder))
        # Each CLI process loads one frozen implementation in its own module namespace.
        from inference import HeartRateStream
        stream = HeartRateStream(folder / "weights" / f"fold{fold}") if method == "gru" else HeartRateStream()
        output = np.asarray(stream.push(sensors))
        expected_frames = np.arange(19, len(sensors), 20)
        np.testing.assert_array_equal(output[:, 0], expected_frames)
        return (expected_frames + 1) // 20, output[:, 1]
    if method == "joss":
        sys.path.insert(0, str(ALGORITHMS / "joss"))
        from estimator import estimate as estimate_joss
        return estimate_joss(sensors[:, 0], sensors[:, 1:], fs=20)
    sys.path.insert(0, str(ALGORITHMS / "wfpv"))
    from wfpv import WFPV
    tracker = WFPV()
    ends = np.arange(160, len(sensors) + 1, 40)
    rates = [tracker.update(sensors[e - 160:e].astype(float)) for e in ends]
    return ends // 20, np.asarray(rates)


def replay(session, method):
    manifest = pd.read_csv(ROOT / "data/manifest.csv").set_index("stem", verify_integrity=True)
    if session not in manifest.index:
        raise ValueError(f"Unknown recording {session}; see data/manifest.csv")
    row = manifest.loc[session]
    wave = checked_file(ROOT / "data/waves" / (session + ".npz"), row.wave_sha256)
    with np.load(wave, allow_pickle=False) as archive:
        sensors = archive["sensors"]
    if sensors.shape != (row.frames, 4) or not np.isfinite(sensors).all():
        raise ValueError("Invalid four-channel sensor stream")
    ends, rates = estimate(method, sensors, int(row.fold))
    estimates = pd.Series(rates, index=ends)
    labels = checked_file(ROOT / "data/labels" / (session + ".csv"), row.reference_sha256)
    result = pd.read_csv(labels, usecols=["window", "end_s", "reference"], float_precision="round_trip")
    two_second = method in ("joss", "wfpv")
    source = result.end_s - result.end_s % 2 if two_second else result.end_s
    result["hr"] = estimates.reindex(source).to_numpy(float)
    result["age_s"] = (result.end_s - source).where(result.hr.gt(0))
    result.insert(0, "stem", session)
    result.insert(0, "person", row.person)
    result.insert(0, "cohort", row.cohort)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output filename")
    data = replay(args.session, args.method)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    print(f"{args.session} {args.method}: {len(data)} reference events; {data.hr.gt(0).sum()} valid estimates")

