# Test addendum: the two new corrections that passed the validation screen

Written 2026-12-01 after the validation screen (`results/ext_rehearsal/screen.csv`) and before any test run of
these corrections. Hashed in `prereg/EXTENSION.sha256`.

These results are a **pre-specified follow-up**: exploratory, not part of `prereg-v1`.

## What passed (DESIGN.md section 4)

| Correction | Setting | Validation gain over raw (20 open cells) | Over cIS | Cells ≥ cIS | Cells below raw | CLINC OOS AUROC (cIS 0.953) | Route |
|---|---|---|---|---|---|---|---|
| `x_proto_refine` | λ = 2 | +3.82 | +1.64 | 15/20 | 5/20 | 0.968 | the main bar |
| `x_knn_smooth` | α = 0.5, k = 10 | +5.39 | +3.21 | 20/20 | 0/20 | 0.881 | the alternative Sinkhorn route: it fails the OOS clause |

## Test run

- **Grid:**
  - the frozen Phase 1 grid (`configs/phase1.yaml`): 4 datasets, all 8 encoders, test split, K-subsets as frozen;
  - `name_def` only;
  - corrections: raw plus the two above.
- **No new spend:** every embedding is already cached, so no API calls are made.
- **Comparisons with the frozen corrections** use the Phase 1 rows (`results/phase1/rows.csv`). The subsets are
  identical and the code is deterministic. Raw is recomputed and must match Phase 1 exactly, or the run is invalid.
- **Script:** `scripts/ext_test.py`, output to `results/ext_test/`.

## Scoring

- Verdicts use the 5 open encoders; the API encoders are reported only.
- K_max, point estimates. Exact McNemar is reported against cIS and against raw, Holm-adjusted across the 20 open
  cells per correction.

**R1, beats cIS.**
- Rule: mean accuracy gain over cIS across the 20 open cells > 0, **and** ≥ cIS in at least 12 of 20 cells.
- Scored per correction.

**R2, no harm on skewed traffic.**
- Rule: on MASSIVE, gain over raw > 0 for a majority of the 5 open encoders.
- Scored per correction.

**R3, OOS detection.** CLINC150 OOS AUROC (mean over open encoders) against cIS's. Reported only.

**R4, grows with K.** The frozen H1 rule (non-decreasing in K with 0.3-point tolerance, and gain(K_max) > gain(8)),
for each correction on its own, as k / 5 per dataset. Reported only.

## Predictions (from validation)

| Correction | R1 | R2 | R3 |
|---|---|---|---|
| `x_knn_smooth` | met | met | about 0.07 below cIS |
| `x_proto_refine` | met | **not** met (validation: −1.0 on MASSIVE) | at least cIS |

## Caveat to report whatever the outcome

kNN smoothing uses the bank queries' nearest neighbours. If the bank holds near-duplicates of test queries, it
gains more than it would on fresh traffic.
- The exploratory dedup study (`research_notes/transfer/`) measures that overlap.
- The paper must report the test result next to a dedup check: the gain with exact and near-duplicate bank rows
  removed.
