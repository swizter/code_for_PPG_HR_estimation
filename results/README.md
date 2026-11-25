# Released results

## Primary event records

- `classical/events.csv.gz`: one row per reference time, containing the reference, activity code, optical and motion peaks, and the outputs of the proposed classical tracker, reconstructed JOSS, online WFPV, and the frozen GRU.
- `classical/observations/candidate_events.csv.gz`: the three highest processed candidates exposed by each classical implementation on the common two-second grid.
- `classical/withhold/windows.csv.gz`: factual and one-update-withheld replays at loss-of-lock onsets.

These three files are the principal inputs to the released analysis scripts. Missing estimates are blank.

## Summary tables

- `classical/primary.csv`, `subjects.csv`, and `paired.csv`: participant-averaged accuracy, coverage, sensitivity metrics, and paired intervals.
- `classical/burden.csv` and `episodes.csv`: loss-of-lock incidence, duration, recovery, and censoring.
- `models/`: frozen-GRU participant results, loss-of-lock records, and the cross-study model table.

## Decision and temporal analyses

- `decision_audit/`: candidate availability at severe readings, output jumps, conflicts between the leading candidate and the previous output, and selected case traces.
- `temporal_context/`: minute-level score classification, continuous-versus-restarted comparisons, real-time-versus-retrospective paths, complete-record summaries, and figure traces.
- `score_rivals/`: strong competing peaks, frequency matches, sensitivity analyses, and the PPG-DaLiA S1 score arrays used for the score-map figures.

All timestamps are seconds from the start of a session. Dataset-specific scoring cadence is recorded in `data/manifest.csv` and repeated in the main event file.
