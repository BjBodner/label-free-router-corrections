# X5: kNN smoothing against three neighbourhood baselines (exploratory, pre-specified)

Written 2026-12-05, before any run of the code below, after review v9 (`paper/reviews/review_v9.md`, X5). Requested by
Benjy: "Add x5 experiments for those 3 approaches" (LAME, label spreading, T3A). Hashed in
`research_notes/x5_baselines/X5.sha256` before the selection run.

Tier: **exploratory, prediction hashed** (the paper's ◇). Not part of `prereg-v1` or the follow-up.

## Question

Reviewers asked whether kNN smoothing, the paper's best label-free correction, beats the established ways of using
the unlabelled neighbourhood of a query. kNN smoothing (`hubharness/corrections_ext.py::knn_smooth`, α = 0.5, k = 10)
mixes a query's centring + IS (cIS) posterior with the mean cIS posterior of its 10 nearest bank queries.

## Baselines (`hubharness/corrections_x5.py`)

All three are **inductive** like kNN smoothing: they read the unlabelled bank (5,000 training queries, seed 0), never
the other test queries, and never a label. All three start from the **same cIS posteriors** as kNN smoothing (centred
embeddings, c = 0.75), so the comparison isolates how the neighbourhood is used. The neighbour graph is cosine kNN in
the centred space, built on the bank and cached per bank.

| Name | Source | What it does here | Hyperparameter grid |
|---|---|---|---|
| `x5_lame` | LAME, Boudiaf et al. 2022 (CVPR) | Laplacian-regularised MLE: on the bank, iterate Z = softmax(log P + A Z) with A the binary kNN affinity (k neighbours, symmetrised), to convergence (≤ 100 iterations, tol 1e-6); a query gets softmax(log p_q + Σ_{j ∈ kNN_bank(q)} Z_j). | k ∈ {1, 3, 5, 10, 20} |
| `x5_label_spreading` | Zhou et al. 2004 (NeurIPS) | Label spreading on the bank graph with the bank's cIS posteriors as soft seeds: F ← α S F + (1 − α) P_bank, S = D^{-1/2} W D^{-1/2}, W the symmetrised kNN graph (k = 10, as kNN smoothing), 50 iterations; a query gets (1 − α) p_q + α · mean_{j ∈ kNN_bank(q)} F_j. α ∈ {0.25, 0.5, 0.75, 0.9, 0.99}. | α as listed |
| `x5_t3a` | T3A, Iwasawa & Matsuo 2021 (NeurIPS) | Template adjustment with the bank as support set: each option's support = its option embedding plus the bank queries pseudo-labelled to it by the cIS argmax, keeping the M lowest-entropy ones; prototype = normalised mean of the normalised supports; score = cosine of the centred query to each prototype. M = −1 keeps all. | M ∈ {1, 5, 20, 50, 100, −1} |

Secondary variants (reported only, same grids): `x5_lame_rawbase`, `x5_label_spreading_rawbase`, `x5_t3a_rawbase` start
from the raw-cosine softmax (β = 1/std(bank scores), as `inverted_softmax`'s scale) instead of cIS, as the methods were
published (they adapt a plain classifier).

## Selection (the frozen rule, as `scripts/ext_select.py`)

CLINC150 validation (3,000 in-scope), K = 150, `name` options, BGE-small + BGE-large, bank seed 0; the value with the
highest mean accuracy; ties to the more conservative value (the one closer to "no change": smaller k for LAME,
smaller α for label spreading, larger M for T3A). Script: `scripts/x5_select.py` → `results/x5/selection.json`.

## Test run

`scripts/x5_test.py`: the frozen Phase 1 grid restricted to K_max, `name_def`, the 5 open encoders × 4 datasets
(20 pairs), test split, bank as frozen. Corrections: raw (must equal Phase 1 exactly, or the run is invalid),
`x_knn_smooth` (α = 0.5; must equal `results/ext_test` exactly) and the six baselines. Output `results/x5/`.

Dedup check (as `scripts/ext_dedup.py`): each primary baseline also with the bank minus exact and near-duplicate
(cosine ≥ 0.95) copies of test queries.

## Scoring

Primary: the three cIS-base baselines, 20 open pairs at K_max.
- Mean accuracy gain over raw (points) and over kNN smoothing.
- Pairs where kNN smoothing ≥ the baseline.
- Exact McNemar per pair against kNN smoothing, Holm-adjusted over the 20 pairs per baseline; counts significantly
  better / worse.
- MASSIVE: encoders above raw (the skewed dataset).

## Predictions (hashed)

| ID | Prediction |
|---|---|
| X5-P1 | kNN smoothing's mean gain over raw exceeds T3A's by ≥ 1 point. |
| X5-P2 | Label spreading is within ±1 point of kNN smoothing (it generalises it: several propagation steps). |
| X5-P3 | LAME is within ±1.5 points of kNN smoothing. |
| X5-P4 | Each baseline gains over raw on average (> 0 points). |
| X5-P5 | No baseline is significantly better than kNN smoothing (McNemar, Holm) in more than 5 of 20 pairs. |

Whatever the outcome, the paper reports all three baselines next to kNN smoothing, with this tier.
