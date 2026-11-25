# Wrist PPG heart-rate tracking benchmark

This repository accompanies the manuscript *A reproducible benchmark and a frame-by-frame account of why wrist heart rate trackers follow the wrong rhythm during movement*. It contains the released inference implementations, trained GRU weights, harmonized inputs from four public datasets, timestamped predictions, and the analysis files used for the reported benchmark and decision audits.

## Contents

- `algorithms/`: the proposed classical tracker, the two-layer GRU and fold-specific weights, and the JOSS and WFPV comparator implementations used in the benchmark.
- `data/`: 83 harmonized sessions from BAMI-II, WESAD, PPG-DaLiA, and GalaxyPPG; labels; participant-disjoint splits; and a checksum manifest.
- `results/`: window-level predictions, candidate rankings, loss-of-lock records, restart and backtrace analyses, and summary tables.
- `src/`: inference, rescoring, analysis, plotting, and verification scripts.
- `figures/`: the released figure files generated from `results/`.
- `SHA256SUMS`: SHA-256 checksums for every distributed file except the checksum file itself.

The package contains 83 sessions from 76 dataset-specific participant entries and 267,268 reference times. PPG and triaxial acceleration are aligned at 20 Hz. Reference values are joined only after inference.

## Environment

Python 3.12 was used for the reported runs.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/verify_files.py
```

Figure regeneration additionally requires:

```bash
python -m pip install -r requirements-figures.txt
```

## Inference

Run commands from the repository root. Valid session identifiers are listed in `data/manifest.csv`; valid methods are `classic`, `gru`, `joss`, and `wfpv`.

```bash
python src/infer.py --session BAMI2_1 --method classic --out replay/BAMI2_1_classic.csv
python src/infer.py --session BAMI2_1 --method gru     --out replay/BAMI2_1_gru.csv
```

Each session starts from an empty state. The selected waveform is checked against the manifest before inference. `src/check_inference.py` reruns one recording from each dataset with all four methods and compares the outputs with the released event table.

```bash
python src/check_inference.py --out replay/inference_check.json
```

## Reproduce the analyses

Recompute the principal accuracy, coverage, paired-loss, candidate, and loss-of-lock tables from the released event records:

```bash
python src/rescore.py results/classical replay/rescored
```

Rebuild the candidate, jump, and history-conflict audit:

```bash
python src/decision_audit.py
python src/jump_direction.py
python src/verify_decisions.py
```

Rebuild the score-map, restart, and complete-record backtrace analyses. The score cache is an intermediate directory and may be placed outside the repository.

```bash
python src/context_scores.py replay/context_scores --workers 6
python src/context_forks.py
python src/temporal_context.py replay/context_scores
python src/context_strata.py
python src/context_full_session.py replay/context_scores --workers 6
python src/score_rivals.py replay/context_scores
python src/verify_temporal_context.py
python src/verify_score_rivals.py
```

Regenerate the released figures after the numerical analyses:

```bash
python src/plot_decisions.py
python src/plot_context.py
```

`src/pattern_regularities.py` prints the score-deficit calibration and the pre-onset lock-history summaries reported in the supplementary material.

## Data and result conventions

`data/waves/<stem>.npz` contains a single `float32` array named `sensors`, with columns `[PPG, ax, ay, az]`. Acceleration is expressed in g. `data/labels/<stem>.csv` contains the scoring times and reference heart rates. Details and source links are in `data/README.md`.

The main window-level file is `results/classical/events.csv.gz`. Missing estimates are blank. Ordinary MAE uses finite positive estimates; coverage uses all reference times. Participant scores pool all sessions belonging to the participant before averaging participants within a dataset.

## Citation

Please cite the accompanying manuscript and the original dataset publications. Dataset-specific citations and access links are listed in `data/README.md`. Repository citation metadata are provided in `CITATION.cff`.

## License and data terms

The project-authored software and model materials are released under the [PolyForm Noncommercial License 1.0.0](LICENSE). They may be used, modified, and redistributed for noncommercial purposes, including academic research and teaching. Commercial use requires separate written permission from the relevant copyright holders. See `NOTICE.md` for the scope of this license.

The included data remain subject to the terms of their source datasets and are not relicensed by the software license. In particular, WESAD is limited by its source page to scientific, non-commercial use with attribution, and BAMI-II states that the data are copyrighted and may be used for academic research with citation. PPG-DaLiA is distributed under CC BY 4.0. Check the GalaxyPPG record for its current terms.
