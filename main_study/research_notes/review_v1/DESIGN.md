# review_v1 experiments: E-held, E-batch, E-null, E-hubs, E-H5, E-prior, An3

EXPLORATORY. Designed 2026-12-03, before any of these analyses is run. Post hoc with respect to `prereg-v1`.

**Why.** These are the free re-analyses (§5, ranks 1–7) asked for by the paper review
`paper/reviews/review_v1.md`. E-held is one of its posting blockers (§8.4).

**Split of work** (agreed with the "Paper reviewer scoring" session, 2026-12-03):
- This session runs these analyses. It writes only to `research_notes/review_v1/` and `results/review_v1/`.
- The reviewer session owns `paper/`; it writes the results into the paper.
- Paid items (E-fewshot, E-loglike, E-seeds, E-real, E-defs) wait for Benjy.

**Commitments.**
- This file and `experiments.py` are hashed in `FROZEN.sha256` and committed before any run.
- Each analysis is run once.
- Every prediction is reported as supported or not, with all values.
- There is no multiplicity correction. A code bug found after a run is fixed in a dated note below, and the
  rerun is reported next to the first.

**Common settings** (unless stated):
- `name_def` options, the 5 open encoders (bge-small, bge-large, e5-large, gte-large, modernbert).
- The frozen bank: 5,000 training utterances, seed 0.
- The 7 frozen corrections at their frozen hyperparameters.
- Cached embeddings only: no API calls, no new embedding.
- "Majority" means at least 3 of 5 open encoders. An encoder passes H1 if it passes on at least 3 of 4 datasets.
  The reviewer's stronger bar (≥ 4/5) is reported beside it.

## E-held. H1 with held-out selection and without Sinkhorn (blocker)

**Problem.** The frozen H1 picks the best of the 7 corrections on test, at K_max. Sinkhorn wins 13 of 20 pairs.

**Validation scores.**
- Every correction is scored at K_max on each dataset's full in-scope validation split.
- The validation OOS queries are scored too where the dataset has them (CLINC150), in the same batch, as the
  frozen runner does on test.
- This covers all 8 encoders × 4 datasets, with the frozen bank and the frozen `evaluate_subset`.
- The three API encoders have no cached validation OOS embeddings (checked in a cache-only preflight). Their
  validation batch is therefore in-scope only. This matters only for Sinkhorn, and only for H8.

**Variants.** Per (encoder, dataset):

| Variant | Candidates | Chosen on |
|---|---|---|
| V0 | 7 | test, K_max (the frozen H1; must reproduce `verdicts.json`) |
| V1 | 7 | validation, K_max |
| V2 | 6 (Sinkhorn excluded) | test, K_max |
| V3 | 6 (Sinkhorn excluded) | validation, K_max |

- Ties go to the alphabetically first correction, as the frozen rule does.
- The test gaps gap(K) for the chosen correction come from `results/phase1/analysis/scaling.csv`.
- They are judged with the frozen `h1_cell` rule: non-decreasing with a 0.3-point tolerance, and
  gap(K_max) > gap(8).
- H8 (all 3 Arm A encoders pass) is reported for each variant.

| ID | Prediction |
|---|---|
| E-held-1 | H1 is supported (≥ 3 of 5 open encoders) under each of V1, V2 and V3. |
| E-held-2 | Reported, not predicted: the number of encoders passing under each variant against the reviewer's ≥ 4/5 bar, and how often the validation choice differs from the test choice. |

## E-batch. Does Sinkhorn's edge need large, balanced test batches?

**Setting.**
- Datasets: CLINC150 and BANKING77. Their test sets are exactly balanced.
- K_max, frozen bank.
- OOS queries are excluded from every batch.

**Batches.**
- Each batch of size b ∈ {16, 64, 256, 1024} is drawn uniformly with replacement from the in-scope test
  queries, so its label counts are multinomial rather than balanced.
- R = ceil(2·n_test / b) batches per (dataset, b).
- Batches are seeded by (dataset, b) and are the same for every encoder.
- "full" = every in-scope test query in one batch, OOS excluded.

**Measure.**
- Sinkhorn accuracy is pooled over all scored batch queries.
- cIS scores each query on its own, so it is scored once on the full in-scope set.
- gap_b = acc(Sinkhorn, b) − acc(cIS), in points, per (dataset, encoder).

**Note.** The frozen Sinkhorn transports over the batch and the 5,000 bank rows together. A small batch therefore
still sees a large, near-balanced bank in the transport.

| ID | Prediction |
|---|---|
| E-batch-1 | The open-encoder mean gap at b = 16 is below 0.5 points on both datasets (the reviewer's hypothesis). |
| E-batch-2 | The mean gap does not fall as b grows (16 → 64 → 256 → 1024 → full), on both datasets. |
| E-batch-3 | Reported: the full-batch gap with OOS excluded, against the frozen K_max gap with OOS in the batch (CLINC150). |

## E-null. Concentration against a confusion-structure-preserving null

**Problem.** The paper's chance model (An2) spreads errors uniformly over the wrong options.

**Null.**
- Here the null keeps every confusable pair but removes direction. With C the gold × predicted count matrix of
  raw picks in one subset, the null pick count of option j is
  n_j^null = C_jj + ½ Σ_{i≠j} (C_ij + C_ji),
  i.e. correct picks plus the mean of errors received and errors given.
- Under semantic confusion alone, C is roughly symmetric and the null matches the data. A hub receives far more
  than it gives.
- excess = busiest_ratio(observed) ÷ busiest_ratio(null).

**k-occurrence.**
- N_5(j) is the number of in-scope queries that rank option j among their raw top 5 (the standard hubness
  measure, with k = 5 so that it is defined at K = 8).
- skew(N_5) is compared with 200 simulations in which each query's top 5 is a random 5-subset.

**Data.** Raw scores, CLINC150 and BANKING77, every frozen subset (30 per K below K_max, 1 at K_max), open
encoders, in-scope test queries.

| ID | Prediction |
|---|---|
| E-null-1 | At K_max, excess > 1 for at least 4 of 5 encoders on both datasets. |
| E-null-2 | The mean excess at K_max is above the mean at K = 8 for at least 4 of 5 encoders on both datasets. |
| E-null-3 | At K_max, skew(N_5) exceeds the 95th percentile of its random-top-5 null for all 5 encoders on both datasets, and its mean rises from K = 8 to K_max for at least 4 of 5 encoders on both. |

## E-hubs. Classic hub reductions on the frozen grid and under skew

**Corrections.**
- Mutual proximity, NICDM (k = 100) and DIS (t = 1.0), at the values the extension chose once on CLINC150
  validation (`results/ext/selection.json`; not re-tuned).
- References: cIS, and kNN smoothing (α = 0.5, the extension's choice).

**Balanced data.**
- Test split, K_max, all 4 datasets, 5 open encoders (20 cells).
- The frozen `evaluate_subset` is used, with OOS in the batch as frozen.

**Skew.**
- The E3 design exactly (`research_notes/credibility/DESIGN.md`): CLINC150 and BANKING77, Zipf
  s ∈ {0, 0.5, 1.0, 1.5}, 3 seeds, the same seeded banks of 2,000 and the same test resamples.
- Methods: raw, inverted softmax and the five above.

| ID | Prediction |
|---|---|
| E-hubs-1 | Balanced: averaged over the 20 cells, none of mutual proximity, NICDM or DIS beats the better of cIS and kNN smoothing. |
| E-hubs-2 | Skew: at s = 1.0 and 1.5, DIS's mean gain over raw is negative on both datasets, like inverted softmax. Mutual proximity's and NICDM's are ≥ 0 on both. |

## E-H5. OOS absorption with hubs identified on held-out picks

**Problem.** The frozen H5 picks the top-10 busiest options from the same test picks it then scores. Its null of
10/150 therefore ignores that selection.

**Here.**
- CLINC150, K_max, raw.
- The 10 busiest options are taken from the picks on the in-scope validation queries (3,000).
- Ties go to the lower option index.
- Share = the fraction of the 1,000 OOS test queries whose raw argmax is one of those 10, with a Wilson 95% CI.
- Without selection, the null is exactly 10/150 = 6.7%.
- The 3 Arm A encoders are reported too.

| ID | Prediction |
|---|---|
| E-H5-1 | The CI lower bound is above 6.7% for at least 3 of 5 open encoders (the frozen majority). The count against ≥ 4/5 is reported. |

## E-prior. A tempered prior-alone control

**Problem.** The post hoc control `results/credibility/posthoc_prior_control.json` added log π to raw cosine. Cosine
spans a fraction of a unit, so log π swamped it. That is why it lost up to 16 points.

**Tempered control.**
- raw+prior(T) = log_softmax(β·cos) + log π.
- β = `scale_free_beta(bank scores, IS_C)` is the same temperature inverted softmax uses.

**Settings.**
- The E3 design as in E-hubs, with π = the oracle traffic prior or the label-free estimate.
- E4's natural cell NB/NT (JobBERT → ESCO, K = 1,554), with π = the natural bank-pool label frequencies.
- Compared with: raw, untempered raw+prior, Sinkhorn with the same π.

| ID | Prediction |
|---|---|
| E-prior-1 | At s = 1.0 and 1.5, on both datasets, tempered raw+prior (oracle) recovers ≥ 50% of oracle-prior Sinkhorn's mean gain over raw, wherever that gain is > 0. |
| E-prior-2 | On JobBERT NB/NT, tempered raw+prior recovers ≥ 50% of prior Sinkhorn's mean gain over raw. |
| E-prior-3 | Tempered raw+prior is ≥ untempered at every s > 0, on both datasets. |

## An3. Hub errors against other errors (the paper's App. M placeholder)

**Data.**
- Raw scores, K_max, test split, 20 open cells (dataset × encoder).
- Confidence is the temperature-scaled max probability. T is fitted on the labelled validation scores
  (`metrics.fit_temperature`), as in H4.

**Hubs.** The top-10 busiest options by test picks (as H4). As a robustness check, the top 10 by validation
picks.

**Measures.**
- AUROC = P(conf of a hub error > conf of a non-hub error).
- Median confidence ratio = hub ÷ non-hub errors.
- Selective prediction: keep the most confident 90% and 80% of queries. Report the hub errors' share of the
  retained errors against their share of all errors.

**Exclusions.** A cell needs at least 20 hub errors and 20 non-hub errors; excluded cells are listed.

| ID | Prediction |
|---|---|
| An3-1 | Hub errors are less confident than other errors: AUROC < 0.5 in a majority of the eligible cells. |
| An3-2 | Abstention removes hub errors preferentially: at 80% coverage the hub share of retained errors is below its share of all errors in a majority of eligible cells. |

## Outputs

- `results/review_v1/<analysis>/*.csv` and `results/review_v1/verdicts.json`.
- Summary in `research_notes/review_v1/RESULTS.md`.
- A provenance note for the reviewer session: `results/review_v1/PROVENANCE.md`.

## Preflight (before the freeze)

A cache-only check loaded every embedding these analyses need: the 8 encoders × 4 datasets, the CLINC150 and
BANKING77 training pools, and JobBERT. All are cached. It computed no score or accuracy.

## Dated notes (after the freeze)

None yet.
