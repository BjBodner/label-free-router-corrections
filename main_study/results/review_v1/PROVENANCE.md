# Provenance: results/review_v1/

Exploratory analyses requested by `paper/reviews/review_v1.md` (§5, ranks 1–7). Post hoc with respect to `prereg-v1`.

- **Design and predictions:** `research_notes/review_v1/DESIGN.md`. **Script:** `research_notes/review_v1/experiments.py`.
  Both hashed in `research_notes/review_v1/FROZEN.sha256` and committed in 86380a9 before any run; hashes unchanged.
- **Run:** once each, 2026-12-03 23:15 → 2026-12-04 01:04, in the order held, h5, an3, null, hubs, batch, skew, jobbert
  (`python research_notes/review_v1/experiments.py run <name>`), log `results/review_v1.log`. Cached embeddings only
  (the embed functions are patched to raise on a cache miss); HF offline; no API calls; $0.
- **Scoring:** `python research_notes/review_v1/experiments.py score` → `verdicts.json`.
- **Reproduction checks:** V0 reproduces the frozen H1 (5/5 open, H8 holds); skew reproduces
  `results/credibility/e3/clinc150.csv` raw and oracle-Sinkhorn accuracies exactly (max abs diff 0.0).
- **Summary and readings:** `research_notes/review_v1/RESULTS.md`.

| File | Contents | Feeds |
|---|---|---|
| `verdicts.json` | All verdicts and summary numbers | every ID below |
| `held/val_kmax.csv` | Validation accuracy at K_max, 8 encoders × 4 datasets × raw + 7 corrections | E-held |
| `held/choices.csv` | Chosen correction, h1_cell, gap(8), gap(K_max) per variant × encoder × dataset | E-held-1/2 |
| `batch/batch.csv` | Sinkhorn and cIS accuracy per dataset × encoder × b | E-batch-1/2/3 |
| `null/null_rows.csv` | Per subset: observed and null busiest ratio, excess, skew(N_5) | E-null-1/2/3 |
| `null/nk_null.csv` | Random-top-5 null for skew(N_5) (200 simulations), per dataset × encoder | E-null-3 |
| `hubs/balanced.csv` | Accuracy and busiest ratio, test K_max, 4 datasets × 5 encoders × 6 methods | E-hubs-1 |
| `skew/skew.csv` | E3 design: accuracy per dataset × encoder × s × seed × method | E-hubs-2, E-prior-1/3 |
| `prior/jobbert.csv` | JobBERT NB/NT accuracy per encoder × method | E-prior-2 |
| `h5/h5.csv` | OOS absorption by validation-chosen hubs, Wilson CI, 8 encoders | E-H5-1 |
| `an3/an3.csv` | Hub vs non-hub error confidence, AUROC, selective-coverage shares, 20 cells × 2 hub sources | An3-1/2 |

Note for E-prior: the frozen tempered control uses β = IS_C / std(bank scores), which is 3.0–4.3× smaller than the
validation-calibrated 1/T; see RESULTS.md. The verdicts stand as pre-registered.
