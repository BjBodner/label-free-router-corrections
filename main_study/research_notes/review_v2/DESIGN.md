# review_v2 experiments: labelled baseline, placebo and planted hubs, other banks, calibrated prior control

EXPLORATORY. Designed 2026-12-04, before any of these analyses is run. Post hoc with respect to `prereg-v1`.

**Why.** This is the second batch of review experiments. Benjy approved them; the "Paper reviewer scoring" session
relayed his approval and the item list on 2026-12-04.
- Items 1, 2, 3 and 5 are here. They cost $0.
- Item 4 is the paid confirmatory test on decision models. It gets its own pre-registration in `hub-options` and
  waits for Benjy's spend go-ahead and sign-off.

**Split of work.** As in review_v1:
- This session writes only to `research_notes/review_v2/` and `results/review_v2/`.
- The reviewer session owns `paper/`.

**Commitments.**
- This file and `experiments.py` are hashed in `FROZEN.sha256` and committed before any run.
- `experiments.py` imports the frozen review_v1 script for loading and the cache-only embedding patch. That script
  is hashed in `research_notes/review_v1/FROZEN.sha256`.
- Each analysis is run once.
- Every choice is made on validation (or fixed here), never on test.
- Each prediction is reported as supported or not, with all its values. There is no multiplicity correction.
- A code bug found after a run is fixed in a dated note below, and the rerun is reported next to the first.

**Common settings** (unless stated):
- `name_def` options, the 5 open encoders, and the 4 datasets (CLINC150, BANKING77, HWU64, MASSIVE).
- The frozen bank (5,000 training utterances, seed 0).
- The frozen corrections at their frozen hyperparameters.
- kNN smoothing at α = 0.5, the extension's validation choice.
- "cIS" means centring + inverted softmax.
- Cached embeddings only.
- K_max means all options.

## 1. Labelled baseline and label budget

**Labelled pool.**
- Training utterances outside the frozen bank, so the bank stays unlabelled.
- For each seed s ∈ {0…4} and intent j, the pool is shuffled once (seeded by dataset and s; the same for every
  encoder). The first m utterances are taken, so draws are nested in m ∈ {1, 2, 5, 10}.
- Where an intent has fewer than m utterances outside the bank, all of them are used. Preflight found this for
  MASSIVE (2 intents below 10, the minimum is 1) and HWU64 (1 intent with 9).

**Routers.** Score cos(q, prototype). Two variants:
- `utt`: the normalised mean of the m utterances.
- `opt+utt`: the normalised mean of the option embedding and the m utterances, all weighted equally.

**Where.**
- Test, K_max, and K = 8 (the 30 frozen subsets, accuracy averaged over them).
- All 4 datasets, 5 encoders, 5 seeds (accuracy averaged over seeds).

**Label-free references,** on the same subsets:
- raw;
- cIS;
- kNN smoothing;
- best-of-7: the frozen correction chosen on validation at K_max (review_v1 E-held V1), also used at K = 8. Its
  per-subset test accuracy is read from the frozen `results/phase1/rows.csv`.
- My recomputed raw, centring and cIS must reproduce that file.

**m\*.**
- m\* is the smallest m whose prototype accuracy is at least the reference's. It is ">10" if none is.
- It is reported per cell and as the median over encoders, per dataset, variant, K and reference.

**Stacking.** Centring, cIS and kNN smoothing are applied with the prototypes as options. The gain over the
prototype alone is compared with each correction's gain over raw.

| ID | Prediction |
|---|---|
| L1 | At K_max, the `opt+utt` router at m = 1 is at least as accurate as raw + cIS in ≥ 15 of 20 cells. |
| L2 | Reported: m\* for each variant, K and reference ("a correction is worth about m labels per intent"). |
| L3 | At K_max with m = 10 (`opt+utt`), cIS on top of the prototypes still gains over the prototypes alone in ≥ 15/20 cells, and that gain is smaller than cIS's gain on raw in ≥ 15/20 cells (sub-additive). |

## 3. Placebo and planted hubs

**(a) Placebo centring.**
- Real centring subtracts the bank mean μ_q from the queries and the option-set mean μ_o from the options, then
  re-normalises.
- The placebo subtracts ‖μ_q‖·r_q and ‖μ_o‖·r_o instead. r_q and r_o are independent random unit directions,
  with 20 seeded pairs per encoder.
- It runs on the full frozen grid: all K, all subsets, 4 datasets, 5 encoders.
- gap(K) = placebo − raw, averaged over subsets and directions.
- It is judged with the frozen `h1_cell` rule. An encoder passes if ≥ 3 of 4 datasets pass.
- Real centring is run through the same code as a check.

| ID | Prediction |
|---|---|
| Pa-1 | The placebo passes H1 for at most 1 of 5 open encoders. |
| Pa-2 | Its mean gain at K_max over the 20 cells is ≤ 0.3 points. |

Reported, not predicted: the share of single directions whose gaps pass `h1_cell`.

**(b) Planted hub.**
- Setting: K_max, 4 datasets, 5 encoders.
- Planting:
  - u is the unit vector along the frozen bank's mean, the shared direction along which queries lean.
  - m ∈ {1, 5} options are chosen at random (5 seeds, the same for every encoder).
  - Each chosen option o becomes normalise(o + δu).
- Choosing δ, on validation only:
  - δ is the smallest value in {0.02, 0.04, …, 2.0} for which raw's busiest ratio on the in-scope validation
    queries rises by ≥ 1.0 over the unplanted options.
  - If none does, δ = 2.0 and this is reported.
- Scoring:
  - On test, raw, centring, CSLS, cIS and Sinkhorn are scored with the frozen `evaluate_subset`, planted and
    unplanted.
  - The planted loss is L = raw(unplanted) − raw(planted).
  - Recovery of correction c = 1 − [c(unplanted) − c(planted)] / L. It is 1 if c neutralises the plant fully and
    0 if c loses as much as raw does.
  - Only (cell, seed) pairs with L ≥ 1 point count. Recovery is averaged over seeds, then the median is taken
    over cells.

| ID | Prediction |
|---|---|
| Pb-1 | For both m, centring, cIS and Sinkhorn each have median recovery ≥ 0.8, and CSLS ≥ 0.5. |

## 2. A bank that is not the training set

K_max, 4 datasets, 5 encoders. Centring, cIS, Sinkhorn and kNN smoothing are scored with the frozen
`evaluate_subset`. All row choices are seeded and the same for every encoder.

| Bank | Contents |
|---|---|
| (a) `a_disjoint` | Training utterances outside the frozen bank: min(5,000, all) of them, drawn at random (CLINC150 5,000; BANKING77 4,000; HWU64 3,048; MASSIVE 5,000). |
| (a′) `a_val` | The in-scope validation split (secondary; it is small for HWU64 at 906 rows). |
| (b) `b_wrong` | 5,000 training utterances of another dataset: CLINC150 ← BANKING77 (it overlaps CLINC150's banking and credit-card domains, about 30 of 150 intents); BANKING77 ← MASSIVE; HWU64 ← BANKING77; MASSIVE ← BANKING77. |
| (c) `c_contam` | 3,500 frozen-bank rows, 1,000 out-of-scope rows (20%) and 500 near-duplicates (10%). The out-of-scope rows are: CLINC150, its 192 training OOS utterances not already among the kept rows, its 100 validation OOS utterances, and 708 BANKING77 utterances; the other datasets, 1,000 utterances of the (b) source. The near-duplicates are 50 kept rows × 10 copies with Gaussian jitter, at cosine ≈ 0.95 to the source. |
| (d) `d_zipf0.5`, `d_zipf1.0` | 5,000 training utterances whose intents follow Zipf with s = 0.5 or 1 (random rank order), 3 seeds, averaged. The test set is unchanged. |
| (e) `e_frozen` | The frozen bank (reference). It must reproduce the frozen K_max accuracies, and kNN smoothing must reproduce review_v1's balanced run. |

**Retention.**
- Retention = gain over raw with this bank ÷ gain with the frozen bank.
- It is computed only in cells where the frozen gain is ≥ 0.5 points; the eligible counts are reported.
- The median is taken over cells.

| ID | Prediction |
|---|---|
| B1 | Centring and cIS keep ≥ 80% of their frozen-bank gain (median retention ≥ 0.8) under (a) and under (c). |
| B2 | Under (d) at s = 1 (R1's X9), Sinkhorn's median retention is below centring's, and kNN smoothing keeps ≥ 50%. |
| B3 | Under (b), centring keeps ≥ 50% (the transfer study found that geometry transfers); Sinkhorn keeps < 50%. |

## 5. A fair prior-only control (closes E-prior's caveat)

**Settings.**
- The E3 design exactly, with the same RNG sequence as review_v1 `run_skew`: CLINC150 and BANKING77,
  s ∈ {0, 0.5, 1, 1.5}, 3 seeds, banks of 2,000.
- Also the JobBERT natural cell NB/NT, with the bank of 3,000 and π = the natural training-label frequencies.

**Calibration.** β_cal = 1/T, where T is fitted on the labelled in-scope validation raw scores at K_max
(`metrics.fit_temperature`, as in H4 and An3). It is fitted once per dataset × encoder.

**Priors.**
- `oracle`: π itself.
- `em`: EM / MLLS (Saerens et al. 2002) on the calibrated bank posteriors softmax(β_cal·B·Oᵀ), starting from
  uniform.
- `est`: E3 only; the label-free centring-picks estimate used before.

**Methods.**
- `calprior+<prior>` = β_cal·cos + log π.
- `sinkhorn+<prior>` = the frozen Sinkhorn with that column marginal.
- raw.

**Reproduction.** raw and `sinkhorn+oracle` must equal review_v1's skew and JobBERT runs.

| ID | Prediction |
|---|---|
| F1 | At s = 1, Sinkhorn + oracle prior beats calibrated prior-only (oracle) by ≥ 2 points for ≥ 4 of 5 encoders on both datasets (the reviewer's statement). |
| F2 | Sinkhorn + EM prior beats Sinkhorn + centring-picks prior (mean gain over encoders) at s = 1 and 1.5 on both datasets. |
| F3 | On JobBERT NB/NT, Sinkhorn + prior beats calibrated prior-only by ≥ 2 points (mean over encoders). |

## Outputs

- `results/review_v2/{label,placebo,plant,banks,prior}/*.csv` and `results/review_v2/verdicts.json`.
- Summary: `research_notes/review_v2/RESULTS.md`. Provenance: `results/review_v2/PROVENANCE.md`.

## Preflight (before the freeze)

**Cache-only load check.** It loaded every embedding these analyses need, and all are cached:
- the 4 datasets' frozen banks, training pools, test and validation splits, including CLINC150's 100 validation
  OOS queries;
- the wrong-domain training pools;
- JobBERT's bank, test and validation splits.

**Self-tests on random data.**
- The fast kNN smoothing (neighbours computed once) matches the frozen function. The run also asserts ≥ 99.9%
  argmax agreement on every real K_max cell.
- EM / MLLS recovers a known prior: [0.701, 0.200, 0.099] against [0.7, 0.2, 0.1].
- The near-duplicates sit at cosine 0.947 to their source.

No score or accuracy on real data was computed.

## Dated notes (after the freeze)

**2026-12-04, after the run (scoring bug in a descriptive table; no verdict affected).**
- In `score_label`, the tables `stacking_mean_gain_over_proto_pts` and `proto_mean_acc_pts` group by K and key every K
  other than 8 as "K_max". Each dataset's K_max row overwrites the previous one, so their "K_max" entries in
  `verdicts.json` are CLINC150 only.
- L1, L3 and m\* are not affected: they look up each dataset's own K_max.
- The run itself is not affected, so nothing was rerun. `posthoc.py` recomputes the two tables over all 4 datasets
  from `label.csv` (`results/review_v2/label/summary_kmax_all.csv`). `RESULTS.md` quotes that file, not the
  "K_max" entries of `verdicts.json`.
- `experiments.py` is left unchanged, so it still matches `FROZEN.sha256`. This note is the only change to this file
  since the freeze (`git diff 4d26c9f -- research_notes/review_v2/DESIGN.md`).

**2026-12-04, post hoc diagnostic (not a prediction).** `posthoc.py` also re-draws the E3 banks with the frozen RNG
sequence. It measures how far the EM prior is from the true prior, and how much of its mass sits on raw's 10 busiest
options (`results/review_v2/prior/em_diagnostic.csv`).
