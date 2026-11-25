# Harmonized benchmark data

This directory contains the exact session-level inputs used for the reported inference runs. The files are derived from four public datasets and use the datasets' existing pseudonymous participant identifiers. Direct identifiers, questionnaires, demographic tables, raw ECG, and unused sensor channels are not included.

## Dataset summary

| Dataset | Participants | Sessions | Reference times | Source |
|---|---:|---:|---:|---|
| BAMI-II | 23 | 23 | 8,303 | [BAMI-II repository](https://github.com/hooseok/BAMI2) |
| WESAD | 15 | 15 | 43,385 | [WESAD source page](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) |
| PPG-DaLiA | 15 | 15 | 129,169 | [UCI record](https://doi.org/10.24432/C53890) |
| GalaxyPPG | 23 | 30 | 86,411 | [Zenodo record](https://doi.org/10.5281/zenodo.14635823) |

The participant count is within dataset. GalaxyPPG contains multiple sessions for some participants; all sessions from one participant use the same split.

## Files

### Waveforms

Each `waves/<stem>.npz` file contains one array:

- key: `sensors`
- dtype: `float32`
- shape: `N x 4`
- sampling rate: 20 Hz
- columns: wrist PPG, acceleration x, acceleration y, acceleration z
- acceleration unit: g

The arrays contain no object fields or direct identifiers. Sessions are processed continuously from frame zero.

### References

Each `labels/<stem>.csv` file contains:

- `window`: zero-based reference index within the session.
- `end_s`: scoring time in seconds from session start.
- `reference`: reference heart rate in beats per minute.
- `activity`: source activity code when available.
- `source_time_s`: retained source timestamp on the aligned session clock.
- `author`: BAMI-II publisher-model output when present; zero denotes no output.

For an integer end time `t`, the trailing 8-second sensor window is `sensors[20*t-160:20*t]`. The label is not part of the estimator input.

### Manifest and splits

`manifest.csv` records the dataset, session, participant, fold, scoring cadence, frame count, reference count, and source and distributed-file hashes. `splits/fold0.json` to `fold2.json` contain the participant-disjoint development splits. WESAD is a held-out transfer dataset and uses fold 0 deployment weights.

## Source-specific preparation

- BAMI-II: the first PPG channel was retained. Acceleration was converted from the stored digital scale to g with `(raw - 32768) / 4096`. The 50 Hz signals were aligned to 20 Hz. Reference windows end at 10, 12, ..., 730 seconds.
- WESAD: wrist BVP at 64 Hz and wrist acceleration at 32 Hz were synchronized and aligned to 20 Hz. The reference is computed from synchronized chest ECG over trailing 8-second windows at 2-second intervals, requiring at least three valid 300-2000 ms RR intervals.
- PPG-DaLiA: one wrist PPG channel and triaxial wrist acceleration were retained and aligned to the frozen 20 Hz session representation. The released scoring clock is one second.
- GalaxyPPG: Galaxy Watch PPG and acceleration were retained and aligned to 20 Hz. Polar H10 device heart rate supplies the reference on the released one-second clock.

No additional preprocessing was applied when assembling this repository.

## Dataset terms and attribution

The processed files do not replace the original datasets and remain subject to their source terms.

- BAMI-II is copyrighted; its repository permits academic research use with citation of Chung et al., *IEEE Access* 2020.
- WESAD may be used for scientific, non-commercial purposes with credit to the owners. Cite Schmidt et al., ICMI 2018.
- PPG-DaLiA is available under CC BY 4.0. Cite Reiss et al., *Sensors* 2019 and the UCI dataset record.
- GalaxyPPG is available from Zenodo. Cite Park, Zheng, and Lee, *Scientific Data* 2025 and check the record for current terms.

Anyone redistributing this directory should confirm that the intended repository and use comply with all four source terms.
