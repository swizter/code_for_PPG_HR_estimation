"""Rebuild frozen GRU loss-of-lock results on the benchmark reference clock."""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from score_metrics import loss_of_lock

ROOT = Path(__file__).resolve().parents[1]

def write_gru_lock(events, output):
    keys = ["stem", "end_s"]
    if events.duplicated(keys).any():
        raise ValueError("Duplicate session and reference time")
    events = events.sort_values(keys)
    episodes, burden = loss_of_lock(events, ("gru",))
    output.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(output / "frozen_gru_episodes.csv", index=False)
    burden.to_csv(output / "frozen_gru_burden.csv", index=False)

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=ROOT/"results/classical/events.csv.gz")
    parser.add_argument("--out", type=Path, default=ROOT/"results/models")
    args = parser.parse_args()
    columns = ["cohort", "stem", "person", "end_s", "cadence", "reference", "gru"]
    write_gru_lock(pd.read_csv(args.events, usecols=columns), args.out)

