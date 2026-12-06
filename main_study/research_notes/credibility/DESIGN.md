# Credibility analyses E1–E4 (EXPLORATORY; designed 2026-12-03, before any of them is run)

**Why.** These follow the credibility review (`paper/reviews/credibility_review_2026-12-03.md`). That review found
three things about the scaling result H1:
- it is mostly headroom;
- its growth rule is not specific to hubs;
- every K subset is scored against the full-option bank.

It also found that the traffic-prior explanation of the reversal rests on contrasts that change several things at
once.

**Commitments.**
- This file and the scripts are hashed in `FROZEN.sha256` before any run.
- Each analysis is run once.
- Results are reported whatever they show, as exploratory: they are post hoc with respect to `prereg-v1`.

**Common settings.**
- Test split, `name_def`, the 5 open encoders.
- The 7 frozen corrections at their frozen hyperparameters.
- Embeddings are cached; no API calls and no new embedding of test text.

## E1. Does over-picking beyond chance predict the gain, beyond headroom? (free re-analysis)

**Data.**
- Source: `results/phase1/rows.csv`, CLINC150 and BANKING77, every K below the full set, 30 subsets.
- These are the two balanced test sets, where the chance model is well defined. The chance model is the paper's
  An2: same accuracy, errors uniform over the other K − 1 options, 200 simulations per subset.

**Measures.**
- excess = raw busiest_ratio ÷ chance busiest_ratio.
- gain = correction accuracy − raw accuracy, in points.

**Model.** Per dataset × correction (centring, cIS, Sinkhorn), OLS:
`gain ~ raw_err + log2K + excess + C(encoder)`.

**Prediction E1.** The excess coefficient is positive with p < 0.05 in at least 4 of the 6 cells. Otherwise,
over-picking adds nothing beyond headroom, and the paper says so.

## E2. K grid with a subset-matched bank (`research_notes/credibility/e2_matched_bank.py`)

**Grid.** For each dataset, K below the full set, frozen subset (30 per K), encoder:

| Variant | Bank (fixed size N_b = 500) |
|---|---|
| matched | N_b training utterances drawn only from the subset's intents |
| unmatched | N_b drawn from the whole training pool (as the frozen bank, but the same size) |

**Draws.**
- Both variants are drawn without replacement, with a seed fixed per (dataset, K, subset).
- If a subset's intents have fewer than N_b training utterances, both variants use that smaller size.

**Full set.** At K_max the two coincide, so one draw of N_b from all intents serves both.

**Scoring.**
- Queries are the subset's in-scope test queries only. OOS queries are left out of every batch in both variants.
- All 7 corrections are scored.

**H1 rule.** Applied as pre-registered. The best of 7 is chosen at K_max for each (encoder, dataset), and the
0.3-point tolerance is used.

**Prediction E2.**
1. The open-encoder mean best-correction gain at K = 8 is higher with the matched bank than with the unmatched
   bank on at least 3 of 4 datasets.
2. The H1 rule passes, on at least 3 of 4 datasets, for fewer encoders with the matched bank than with the
   unmatched bank.
3. In the E1-style regression (`gain ~ raw_err + log2K + C(encoder)`, best-of-7 gain), the log2K coefficient is
   lower (more negative) with the matched bank on at least 3 of 4 datasets.

## E3. Controlled traffic skew with prior-aware corrections (`research_notes/credibility/e3_zipf.py`)

**Datasets.** CLINC150 and BANKING77 at the full option set. These are balanced, so the skew is the only thing
manipulated.

**Traffic.**
- Zipf exponent s ∈ {0, 0.5, 1.0, 1.5}.
- Intent ranks come from a seeded random permutation of the options.
- Traffic prior: π_j ∝ rank_j^(−s).

**Bank and queries.**
- Bank: 2,000 training utterances, drawn with replacement under π. The training pool has about 100 per intent, so
  strong skew repeats utterances.
- Evaluation batch: the in-scope test queries resampled with replacement under π, at the original test size.
- Seeds: 3 per s. The bank, batch and permutation are seeded by (dataset, s, seed).

**Corrections.**
- raw, centring, inverted softmax, cIS, Sinkhorn, kNN smoothing (exploratory, α = 0.5).
- Prior-aware versions of inverted softmax, cIS and Sinkhorn:
  - inverted softmax and cIS add log(π_j·K) to the log-scores;
  - Sinkhorn uses π as its column marginal.
- π comes in two kinds:
  - **oracle**: the true traffic prior;
  - **label-free estimate**: centring's argmax pick distribution over the bank, plus-one smoothed.

**Predictions E3.** All are open-encoder means unless stated.

| ID | Prediction |
|---|---|
| E3a | At s = 0, Sinkhorn, inverted softmax and cIS gain over raw on both datasets. |
| E3b | Sinkhorn's gain falls at each step of s, on both datasets. At s = 1.0 it is below raw on both datasets, for at least 4 of 5 encoders. |
| E3c | Centring's gain is ≥ 0 at every s on both datasets. |
| E3d | With the oracle prior, prior-aware Sinkhorn, inverted softmax and cIS gain ≥ 0 at every s, and are ≥ their uniform versions at every s > 0, on both datasets. |
| E3e | At s = 1.0, the label-free prior recovers at least half of the gap between each uniform version and its oracle prior-aware version, on both datasets. |
| E3f | kNN smoothing's gain at s = 1.0 is > 0 on both datasets. |

## E4. Decomposing the JobBERT → ESCO contrast (`research_notes/credibility/e4_jobbert.py`)

**What changes and what doesn't.**
- The paper's contrast compares natural traffic with capped traffic (at most 5 bank-pool and 3 test queries per
  option).
- The bank size is 3,000 in both, so the cap changes two things: the bank prior and the test composition.

**Grid.** All four combinations at K = 1,554:

| | Natural test | Capped test |
|---|---|---|
| Natural bank | NB/NT | NB/CT |
| Capped bank | CB/NT | CB/CT |

- The frozen bank and test embeddings of the two variants are used; they are cached.
- Corrections: raw, centring, inverted softmax, cIS, Sinkhorn.
- Prior-aware inverted softmax, cIS and Sinkhorn on the natural cells, with π = the natural bank-pool label
  frequencies (plus-one smoothed). This is a label count, as in the decision-API study.

**Predictions E4.** All are open-encoder means.

| ID | Prediction |
|---|---|
| E4a | For each of inverted softmax, cIS and Sinkhorn, changing only the bank (NB/NT → CB/NT) moves the gain over raw up by at least half of the full contrast (NB/NT → CB/CT). |
| E4b | With the natural bank, changing only the test set (NB/NT → NB/CT) moves it by less than half. |
| E4c | On NB/NT, the prior-aware versions of inverted softmax, cIS and Sinkhorn are at or above raw for at least 4 of 5 encoders. |

## Reporting

- Each prediction is reported as supported or not supported, with all values.
- There is no multiplicity correction; these analyses are exploratory.
- Outputs go to `results/credibility/` and the summary to `research_notes/credibility/RESULTS.md`.
