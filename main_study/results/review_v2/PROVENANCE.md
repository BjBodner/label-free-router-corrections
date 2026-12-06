# Provenance: results/review_v2/

Second batch of review experiments (items 1, 2, 3 and 5), relayed by the "Paper reviewer scoring" session on
2026-12-04. EXPLORATORY, post hoc with respect to `prereg-v1`. Item 4, the paid LEDGAR and WoS test, lives in
`C:\repos\hub-options` (`docs/ledgar_test_prereg.md`, `docs/wos_rescore_prereg.md`).

- **Design and predictions:** `research_notes/review_v2/DESIGN.md`. **Script:** `research_notes/review_v2/experiments.py`.
  - Both were hashed in `research_notes/review_v2/FROZEN.sha256` and committed in 4d26c9f before any run.
  - `experiments.py` still matches its hash.
  - `DESIGN.md` changed only by the appended "Dated notes" (`git diff 4d26c9f -- research_notes/review_v2/DESIGN.md`).
- **Run:** once each on 2026-12-04, in this order:

  | analysis | start |
  |---|---|
  | label | 06:20 |
  | placebo | 06:55 |
  | plant | 06:58 |
  | banks | 07:01 |
  | prior | 07:04 |

  All five finished at 07:50. Command: `python research_notes/review_v2/experiments.py run <name>`. Log:
  `results/review_v2.log`. Cached embeddings only (the review_v1 cache-only patch raises on a miss); HF offline; no
  API calls; $0.
- **Scoring:** `python research_notes/review_v2/experiments.py score` → `verdicts.json` and `label/m_star.csv`.
- **Post hoc:** `python research_notes/review_v2/posthoc.py` → `label/summary_kmax_all.csv` (fixes a descriptive-table
  bug; see the dated note) and `prior/em_diagnostic.csv`.
- **Reproduction checks:** all with max abs diff 0.0:
  - label raw, centring and cIS against `results/phase1/rows.csv`;
  - banks `e_frozen` against `rows.csv`;
  - kNN smoothing against `results/review_v1/hubs/balanced.csv`;
  - prior raw and Sinkhorn + oracle against review_v1 `skew/skew.csv` and `prior/jobbert.csv`.
- **Summary and readings:** `research_notes/review_v2/RESULTS.md`.

| File | Contents | Feeds |
|---|---|---|
| `verdicts.json` | All verdicts and summary numbers. Its K_max entries of `stacking_mean_gain_over_proto_pts` and `proto_mean_acc_pts` are CLINC150 only; use `label/summary_kmax_all.csv`. | every ID |
| `label/label.csv` | Accuracy per dataset × encoder × K (8, K_max) × subset × variant × m × seed × method (raw, centring, cIS, kNN smoothing) | L1–L3 |
| `label/m_star.csv` | m\* per cell, variant, K and reference, with prototype accuracy at each m | L2 |
| `label/summary_kmax_all.csv` | Post hoc: mean prototype accuracy and correction gains over all 4 datasets | L-tables in RESULTS |
| `label/knn_fast_check.csv` | Argmax agreement of the fast kNN smoothing with the frozen function | check |
| `placebo/placebo.csv` | Accuracy per subset of raw, real centring and 20 placebo directions, full grid | Pa-1, Pa-2 |
| `plant/plant.csv` | Planted-hub runs: δ, validation busiest-ratio rise, test accuracy and busiest ratio per method, m ∈ {1, 5}, 5 seeds | Pb-1 |
| `banks/banks.csv` | Accuracy and busiest ratio per dataset × encoder × bank (a, a′, b, c, d × 3 seeds, e) × method | B1–B3 |
| `prior/prior.csv` | E3 skew cells and JobBERT NB/NT: accuracy per method (calprior and Sinkhorn × oracle, EM, est), with the fitted T | F1–F3 |
| `prior/em_diagnostic.csv` | Post hoc: total-variation distance of the EM and est priors to the truth; EM and true mass on raw's top 10 options | F2 reading |
