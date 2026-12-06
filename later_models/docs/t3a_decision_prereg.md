# T3A on decision models, in probability space (exploratory, prediction hashed)

Written 2026-12-05 before any run. Benjy asked (2026-12-05): "Can we use this [T3A] as well on the API and open
decision models?" after X5 found T3A ahead of kNN smoothing for the open embedders (hubness repo,
`research_notes/x5_baselines/`, `results/x5/summary.json`). Dev splits only, cached outputs, no API calls, no spend.
Hashed in `docs/t3a_decision.sha256` and committed before the run.

## Method

`hubopt/corrections_t3a.py`: template adjustment on the Hellinger embedding sqrt(p) (the geometry kNN smoothing uses
here). Option j's prototype = normalise(e_j + sum of sqrt(p) over the bank queries the base posterior assigns to j);
score = sqrt(p_q) · prototype_j. All supports (the X5 selection on CLINC150 validation; not re-tuned). Three variants,
each paired with the kNN-smoothing variant on the same base: `t3a` (inverted-softmax base) vs `knn_smooth`, `t3a_raw`
(model's own probabilities) vs `knn_smooth_raw`, `t3a+prior` (inverted softmax + train prior) vs `knn_smooth+prior`.

## Samples (`scripts/t3a_decision.py`)

- **open**: Kev-0.8B, OpenJev-1.7B, Kev-4B, Jeva-4B; full dev of CLINC150, BANKING77, HWU64, MASSIVE, WoS, LEDGAR;
  1,000-row bank (as `scripts/score_full_dev.py`).
- **hosted**: every cached hosted model with the 600-dev / 300-bank sample of the 4 intent datasets (as
  `scripts/arm_b_all_methods.py`).

raw and the kNN variants must reproduce the existing rows exactly, or the run is invalid.

## Predictions

| ID | Prediction |
|---|---|
| D1 | open: `t3a` mean gain over raw exceeds `knn_smooth`'s. |
| D2 | open: `t3a+prior` mean gain over raw is at least `knn_smooth+prior`'s. |
| D3 | hosted: `t3a_raw` is within ±1 point of raw on average (near the ceiling little helps). |
| D4 | hosted: `t3a` (inverted-softmax base) is below raw on average (inverted softmax hurts strong decision models). |

Reported: mean gain over raw per variant, pairs below raw, paired exact McNemar against the kNN partner (Holm within
sample × comparison). Whatever the outcome, the results are reported next to kNN smoothing's.

## Amendment (2026-12-05, after a crash, before any accuracy was seen)

The first run stopped at the validity check (`hosted: unmatched rows`) before writing any result: the model cache now
also holds open models with the 600/300 sample (added in W4, e.g. Kev-9B), which `arm_b_all_methods.csv` does not
have. The hosted sample is therefore restricted to the (dataset, model) pairs of that file, as originally intended.
Predictions unchanged.
