# Extension: more corrections and larger-K datasets (EXPLORATORY)

Written 2026-12-01, before any run of the methods below. Nothing here is confirmatory: `prereg-v1` stays as frozen.
No frozen file is edited. The new corrections live in `hubharness/corrections_ext.py` and are added to the
correction registry at run time. Only validation data is used until section 5's freeze step.

## 1. Why

Phase 1 (test) found three corrections near +1.7 points at K_max: centring + inverted softmax (cIS), centring and
Sinkhorn. Sinkhorn is the riskiest of the three (significantly worse than raw in 6 of 32 cells). CSLS loses on average.

Corrections already tried in exploratory notes, and not repeated here:
- hierarchical / soft-routed cIS;
- per-option temperatures;
- Gaussian mutual-proximity z-scores;
- inductive Sinkhorn;
- the cIS + Sinkhorn mixture.

Their outcome: cIS's residual errors are sibling confusions, not hubness (`research_notes/hierarchical/FINDINGS.md`).

So this extension covers two families:
- **(a)** the remaining standard hubness reductions from the retrieval literature, for completeness of the comparison;
- **(b)** methods that use the unlabelled bank's cluster structure, the only lever left against sibling confusions.

## 2. New corrections (one hyperparameter each at most)

β = c / σ_bank as in the frozen code. "cIS" means the frozen centring + IS (c = 0.75).

| Name | Source | Definition | Grid |
|---|---|---|---|
| `abtt` | Mu & Viswanath 2018, all-but-the-top | Modality-wise centring (as `centring`), then project out the top-D principal directions of the centred bank from queries and options; cosine. | D ∈ {1, 2, 5, 10, 20} |
| `csls_k` | Conneau et al. 2018 (re-tuned) | CSLS with a larger neighbourhood (backlog T5). | k ∈ {10, 25, 50, 100} |
| `nicdm` | Jégou et al. 2007, local scaling | Distance d = 1 − s divided by √(μ_q μ_j). μ_j = mean distance of option j to its k nearest bank queries; μ_q = mean distance of q to its k nearest options. | k ∈ {5, 10, 25, 50, 100} |
| `mutual_proximity` | Schnitzer et al. 2012, empirical | Empirical CDF of s_qj within option j's bank column × its CDF within q's row. | none |
| `dual_softmax` | Cheng et al. 2021, DSL | s_qj × softmax over (bank ∪ {q}) of β s_·j (column prior). | c ∈ {0.5, 0.75, 1, 1.5, 2} |
| `dis` | Bogolin et al. 2022, QB-Norm dynamic IS | Options that are raw top-1 for ≥ t × n_bank / K bank queries form the activation set. IS is applied when q's raw top-1 is in that set; otherwise raw (both as row log-softmax). | t ∈ {1, 1.5, 2, 3} |
| `softmax_prior` | Zhou et al. 2024, batch calibration (bank version) | log softmax_row(β S) − log mean_bank softmax_row(β B). | c ∈ {0.5, 0.75, 1, 1.5, 2} |
| `ot_unbalanced` | Chizat et al. 2018, KL-relaxed OT | Inductive: fit Sinkhorn scalings on the bank only, with a KL-relaxed column marginal (strength λ; λ → ∞ is balanced OT). Apply the option scalings to each query. c = 1.5 (frozen Sinkhorn). | λ ∈ {0.1, 0.3, 1, 3, 10} |
| `proto_refine` | Liu et al. 2020, prototype rectification | Soft-assign the centred bank with cIS posteriors. Option j ← normalise(õ_j + λ × posterior-weighted mean of the bank), then cIS. One step. | λ ∈ {0.25, 0.5, 1, 2} |
| `knn_smooth` | Kalantidis et al. 2024, ZLaP-style label propagation | p(·\|q) = (1 − α) p_cIS(·\|q) + α × mean of p_cIS over q's 10 nearest bank queries; score log p. | α ∈ {0.1, 0.25, 0.5, 0.75} |

## 3. Selection (same rule as the frozen grid, `scripts/select_hparams.py`)

- Selection uses CLINC150 validation (3,000 in-scope queries) at K = 150, with name options, BGE-small + BGE-large and bank seed 0.
- The grid value with the highest mean accuracy is chosen. Ties go to the more conservative value: the smaller c, D, t, α or λ, and the larger k.
- Script: `scripts/ext_select.py` → `results/ext/selection.json`.

## 4. Screen on validation (rehearsal split; not results)

- Grid: `hubharness.run` in rehearsal mode, 4 datasets × 5 open encoders, name_def, K ∈ {8, 32, K_max}, with the 7 frozen and 10 new corrections.
- Output: `results/ext_rehearsal/`.
- A new correction is **promising** if, at K_max:
  - its mean gain over cIS across the 20 cells is ≥ +0.5 points;
  - it is ≥ cIS in ≥ 12 of 20 cells;
  - its mean OOS AUROC on CLINC150 is ≥ cIS's minus 0.01.
- A correction that matches Sinkhorn's accuracy while being worse than raw in fewer cells is also reported as promising.

## 5. Test (exploratory addendum)

- The promising corrections, their selected values and the new datasets are written into a dated addendum (`prereg/EXTENSION.md`).
- The addendum is hashed before any test run.
- They are then run once on test, reported in the paper as exploratory.

## 6. Datasets

Survey: `datasets_survey.md`. Candidates are O\*NET (K = 1,016), plus one or two intent- or tool-like sets at K ≈ 100–300.
- The K-curve is traced with K-subsets inside each new dataset (K ∈ {8, 16, …, K_max}), like the frozen grid.
- Embedding with the 5 open encoders is local and free.
- API encoders cost money, so Benjy is asked before any API call.

## 7. Log

- **2026-12-01, selection** (`results/ext/selection.json`; CLINC150 validation, mean of BGE-small and BGE-large, K = 150, name options).

  | Correction | Value | Accuracy (%) |
  |---|---|---|
  | raw (reference) | – | 72.48 |
  | cIS (reference) | – | 77.45 |
  | Sinkhorn (reference) | – | 79.15 |
  | kNN smoothing | α = 0.5 | 80.70 |
  | prototype refinement | λ = 2 | 80.23 |
  | unbalanced OT | λ = 10 | 78.42 |
  | softmax prior | c = 1.5 | 78.10 |
  | NICDM | k = 100 | 77.30 |
  | dual softmax | c = 1 | 77.13 |
  | CSLS | k = 100 | 77.07 |
  | DIS | t = 1 | 76.88 |
  | ABTT | D = 1 | 75.45 |
  | mutual proximity | – | 74.68 |

  Five values sit at a grid edge:
  - CSLS k, NICDM k and proto λ were still rising.
  - Unbalanced-OT λ approaches balanced OT.
  - ABTT D falls monotonically.

  As pre-declared, the grids were **not** extended after seeing these numbers. That is a caveat for CSLS, NICDM and
  proto_refine, whose best values may lie beyond the grid.

## 8. Datasets added (2026-12-01, before any embedding or scoring of them)

Loaders are in `hubharness/data_ext.py` (sources pinned to a revision), installed at run time.

| Dataset | K | Bank pool | Labelled val | Test | Test imbalance (CV of class counts; max ÷ mean) |
|---|---|---|---|---|---|
| `mtop_en` (MTOP English) | 113 | 15,667 | 2,235 | 4,386 (102 options have test queries) | 2.19; 12.2× |
| `jobbert_esco` (vacancy title → ESCO occupation) | 1,554 | 13,114 | 2,349 | 15,463 (1,369 options have test queries) | 3.35; 65× |

For comparison, the confirmatory test sets: CLINC150 and BANKING77 are 0 (balanced), HWU64 is 0.24, and MASSIVE is 0.95 with a 4.2× maximum.

The survey's K = 2,675 for JobBERT was not confirmed: the released files have 1,554 distinct ESCO titles, and no title maps to more than one URI.

tldr (K ≈ 1,300) is deferred. Its command descriptions need the tldr-pages repository.

### Predictions, written before any run on these datasets

The basis is the MASSIVE result in the confirmatory grid (`reports/Confirmatory results and recommendations.md`).

- **P1. Gain grows with K.** On both datasets the best correction's gain over raw grows with K, as in H1.
- **P2. Balance-assuming corrections hurt.** The corrections that assume balanced option traffic (IS, cIS and Sinkhorn) lose to raw at K_max on both datasets, for a majority of the 5 open encoders. Centring gains over raw on both.
- **P3. The JobBERT balanced variant reverses P2.** The test and the bank are capped at m queries per option (m = 3 for test, 5 for the bank, seed 20261201), so traffic is close to balanced. On that variant, IS, cIS and Sinkhorn beat raw, and Sinkhorn is again the most accurate. Same options, same encoders: only the traffic balance changes.

Option texts:
- **mtop_en:** name, plus short and long definitions written under `definitions/PROTOCOL.md`. The same writer instructions are used and the writer sees train utterances only.
- **jobbert_esco:** the ESCO title, plus the first sentence of the official ESCO description (name_def). Fetched once from the public ESCO API and frozen in `definitions/jobbert_esco.json`.

K-subsets: K ∈ {8, 16, 32, 64, K_max} for mtop_en, and K ∈ {8, 32, 128, 512, K_max} for jobbert_esco. 30 subsets per K up to 128, 10 above.
