# Released estimators

| Method name | Implementation | Role in the study |
|---|---|---|
| `classic` | `classical_tracker/` and `classical_tracker/config/shipping.json` | Proposed classical tracker. It scores 86 rates from 40 to 210 bpm, accumulates paths with the released transition rule, interpolates the winning endpoint, and applies the display guard. |
| `gru` | `model/` and `model/weights/fold*/` | Proposed two-layer GRU. BAMI-II, PPG-DaLiA, and GalaxyPPG use participant-held-out fold weights; WESAD uses the fold 0 cross-dataset deployment. |
| `joss` | `joss/estimator.py` | Study reconstruction of JOSS for one PPG channel and triaxial acceleration at 20 Hz. It is a comparator implementation, not the authors' original code. |
| `wfpv` | `wfpv/wfpv.py` | Online single-channel 20 Hz adaptation of the WFPV implementation. The pinned upstream commit is recorded in `wfpv/commit.txt`. |

`origins.csv` records the file hashes and source identities for the included implementations and weights. Inference is routed through `src/infer.py`, which loads one method in an isolated module namespace and starts a new estimator for each session.

The JOSS reconstruction was checked on the 12 running records used in its original study and produced participant-averaged MAE of 1.437 bpm at 1,763 of 1,768 reference windows, compared with the published 1.28 bpm. WFPV is pinned to upstream commit `3caf4d370f38200b6ad738c9fc61df0bc22bb87a` from [andtem2000/PPG](https://github.com/andtem2000/PPG/tree/3caf4d370f38200b6ad738c9fc61df0bc22bb87a).

Run all methods from the repository root:

```bash
python src/infer.py --session BAMI2_1 --method classic --out replay/classic.csv
python src/infer.py --session BAMI2_1 --method gru     --out replay/gru.csv
python src/infer.py --session BAMI2_1 --method joss    --out replay/joss.csv
python src/infer.py --session BAMI2_1 --method wfpv    --out replay/wfpv.csv
```
