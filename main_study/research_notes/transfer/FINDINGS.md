# How well do hubness corrections transfer between datasets?

> **EXPLORATORY: not part of the pre-registration (`prereg-v1`).** Validation data only: the
> rehearsal eval half of each dataset's in-scope validation split (`hubharness/splits.py`). No test
> embedding was read. No embedding was computed and no paid API was called; every array came from
> `HUBNESS_CACHE`. Nothing in `hubharness/` was edited. Thresholds in the draft hypotheses
> (section 8) were set **after** seeing these validation numbers, so any confirmatory test needs
> fresh data (the test split under a new pre-registration, or new datasets).
> Session date 2026-12-01. Code and outputs: `research_notes/transfer/`.

## TL;DR

1. **Usually, a bank from another dataset is worse than the target's own bank, but often still better than no correction.**
   Over the 9 single-source pairs whose target is CLINC150, BANKING77 or HWU64, the foreign bank costs, on
   average, 0.7 points (whitening), 1.0 (option prior), 1.5 (centring), 2.8 (inverted softmax),
   3.2 (Sinkhorn) and 3.3 (centring+IS) against the in-domain bank. Between 76% and 93% of the
   45 encoder × pair cells per correction are worse than in-domain. The worst pair is a BANKING77
   bank applied to CLINC150. Centring+IS falls from +3.6 over raw to −3.0, and every one of the 5 encoders
   loses 5.5 to 7.7 points.
2. **What transfers is geometry; what fails to transfer is traffic.** Statistics that ignore the
   option set (the query mean, the covariance) carry over almost free. Inside centring+IS, a foreign
   mean with the target's own inverted-softmax bank is **+0.2** points against in-domain on average,
   while the target's mean with a foreign IS bank is **−1.3**. For whitening, a foreign covariance is
   +0.2 and a foreign mean −0.4. The loss comes from the per-option column statistics, which estimate
   *how much traffic each target option gets*. A foreign bank estimates that for a different traffic mix.
3. **The mechanism is visible option by option.** If a foreign bank sends more of its utterances to
   option j (under raw argmax) than the target's own bank does, option j loses accuracy. If it sends
   fewer, option j gains. The Spearman ρ is negative in **100%** of the 60 encoder × pair cells for inverted
   softmax, Sinkhorn, CSLS and centring+IS (mean ρ −0.33 to −0.39). Gold options in the foreign
   bank's over-covered tercile lose 8.8 points under centring+IS; those in the under-covered tercile gain 3.5.
4. **MASSIVE-en inverts the matrix, and it shows what the corrections really do.** MASSIVE is the only
   strongly imbalanced dataset: the largest validation class is 3.9× the mean share, against at most 1.5× for the others.
   With its own bank, the option-tied corrections *lose* accuracy (inverted softmax −2.7, Sinkhorn −3.3,
   CSLS −4.5 points vs raw) and push concentration *up* (max_vs_true 3.20 raw → 4.47 with IS).
   With HWU64's bank or the "other 3" bank, inverted softmax, Sinkhorn and centring+IS *gain* +1.0 to +2.7 points. An in-domain bank penalises
   options that are popular because users really want them, not just hub options. The corrections cannot tell
   genuine popularity from hubness.
5. **Hyperparameters transfer, except to MASSIVE.** The CLINC150-selected c values sit at or next to
   the per-dataset optimum on BANKING77 and HWU64 (choosing c on half A instead of using the frozen value
   changes half-B accuracy by −0.75 to +0.24 points). On MASSIVE every temperature wants to be
   lower: the regret of the frozen value is 2.0 to 2.9 points. CSLS k = 10 (taken from the literature, never
   tuned) is too small everywhere: k = 50 to 100 gives 1.2 to 2.0 points more. The whitening ε = 100 sits at its
   grid edge; ε ≥ 1,000 (≈ plain centring) is equal or slightly better.
6. **Predicting transfer without labels.** Distances between the banks in embedding space predict
   transfer only weakly: ρ for MMD² and for the bank-mean distance is between −0.07 and −0.35. The best predictor is
   the KL divergence between the pick distributions that the two banks induce over the target's options: ρ −0.40 to −0.67,
   or −0.54 to −0.80 when the imbalanced MASSIVE target is left out (CSLS excepted: −0.19 and −0.20). Intent-name overlap and
   embedding option coverage come second. All of this rests on 12 pairs per encoder.
7. **Mixing helps.** A 5,000-row bank with one quarter from each of the four datasets ("all 4") recovers most of
   the in-domain result. On the three balanced targets it costs only −0.2 to −0.6 points for whitening, inverted softmax, centring
   and centring+IS, and it beats in-domain for CSLS (+0.9). Sinkhorn is the exception (−1.5). Without the target's own quarter ("other 3"),
   the cost is −0.3 to −2.4 points.

## 1. What "transfer" means here

Every correction maps (queries Q, the target's options O_B, a bank) to a score matrix. Transfer can enter
at three levels.

| Level | What comes from the source A | What stays from the target B | Question |
|---|---|---|---|
| (a) bank transfer | the 5,000 unlabelled utterances in the bank (A's frozen bank, `bank5000s0`) | B's queries, B's options, frozen c / ε / k | Does a bank of another domain's past traffic still correct B? |
| (b) hyperparameter transfer | c_IS, c_cIS, c_OT, ε, CSLS k (selected on CLINC150) | B's own bank | Are the frozen values near-optimal for B? |
| (c) learned-statistic transfer | a statistic computed from A's bank: query mean μ, covariance Σ, or the bank used for IS columns | the rest of the correction | Which component of a correction carries the loss? |

**Which corrections can transfer at which level?**

| Correction | Statistic it learns from the bank | Indexed by B's options? | Level (a) | Level (c) |
|---|---|---|---|---|
| Centring | query-side mean μ_q (d-vector); options are centred on B's option mean, always in-domain | no | yes | yes; identical to (a), since μ_q is the only bank statistic |
| Whitening | μ and Σ (d × d) | no | yes | yes; tested as foreign μ vs foreign Σ |
| Option prior | mean bank score of each B option, mean_b s(b, o_j) | **yes** | yes | no; the statistic does not exist until the bank is scored against B's options |
| CSLS | r(o_j) = mean of the top-k bank scores of each B option | **yes** | yes | no |
| Inverted softmax | column normaliser logsumexp_b β s(b, o_j); β = c / σ(bank × O_B) | **yes** | yes | no |
| Sinkhorn | dual variables v_j from balancing bank + queries to uniform option marginals | **yes** | yes | no |
| Centring + IS | μ_q (option-free) + IS column normaliser (option-tied) | partly | yes | yes; tested as foreign μ vs foreign IS bank |

**Why a foreign bank still works through B's options.** The option-tied corrections never store anything
about A's options. They take the raw utterances of A's bank, score them against **B's** options, and compute
their per-option statistic from that score matrix. So a foreign bank is still a valid input. What changes is what the
statistic measures. In-domain, the column statistic of option j answers "how often does B's real traffic land near j?".
With A's bank it answers "how often would A's traffic land near j?". Hubness is a property of the
geometry of the encoder and the options, and part of it is shared across traffic sources. That part transfers. The
traffic part does not. Two cases make this concrete:

- A BANKING77 bank scored against CLINC150's 150 options piles onto the 30 options of CLINC's banking and
  credit-card domains. Those options then look like hubs and are penalised, and CLINC's real banking queries are misrouted.
- Sinkhorn makes this worse: it forces the 5,000 foreign utterances to spread evenly over B's options, so its duals encode
  A's traffic mix almost entirely.

Option-tied statistics could transfer at level (c) only when A and B share options. HWU64 and MASSIVE
share 56 intent names. This was not tested here (follow-up in section 8).

**Hyperparameters are already scale-free.** β = c / σ(bank × O_B) and ε is a multiple of the bank's mean
eigenvalue. So "transferring c" means transferring a dimensionless sharpness, and σ is re-estimated from
whichever bank is used.

## 2. Setup

- **Encoders:** the 5 open encoders: bge-small, bge-large, e5-large, gte-large, modernbert.
- **Targets:** each of the 4 datasets, scored on its rehearsal eval half: CLINC150 1,500 queries, BANKING77 501,
  HWU64 453, MASSIVE-en 1,016. Options are the target's K_max option set with `name_def` text.
- **Sources:** each dataset's frozen 5,000-utterance bank (seed 0), plus two pooled banks of 5,000 rows each
  (`POOL_SEED = 20261201`): "other 3" draws equal shares from the three non-target banks, and "all 4" draws 1,250 rows
  from each of the four, the target's own bank included.
- **Corrections:** all 7 grid corrections with the frozen hyperparameters.
- **Sanity check:** the in-domain diagonal reproduces `results/phase1_rehearsal` (bge-small, name_def, K_max)
  exactly for every correction except Sinkhorn on CLINC150 (−0.07 points). That one differs because the 100 validation OOS queries are not in
  the transductive batch here.
- **Metrics:**
  - Accuracy change against the in-domain bank, and gain over raw (points).
  - Change in the pre-registered concentration metric: busiest_ratio for CLINC150/BANKING77, max_vs_true for HWU64/MASSIVE.
  - Paired bootstrap 95% intervals: 1,000 resamples of the eval queries, the same resample for all 5 encoders, applied to the encoder mean.

## 3. Level (a): the bank-transfer matrix

![Seven heatmaps of accuracy change against the in-domain bank](figures/transfer_dacc.png)

*Alt text: Seven small heatmaps, one per correction. Rows are the target datasets (CLINC, BANK, HWU,
MASSIVE); columns are the bank source (CLINC, BANK, HWU, MASSIVE, other 3 pooled, all 4 pooled). Each cell is
labelled with the accuracy change in points against the target's own bank. The bold diagonal reads 0, with the
in-domain gain over raw in brackets. Vermillion cells are worse than in-domain, blue cells better.
The BANK column is vermillion for CLINC and HWU in every panel. The MASSIVE row is blue in most panels.*

Companion figures in the same layout: `figures/transfer_gain.png` (gain over raw; alt text in
`transfer_gain.alt.txt`) and `figures/transfer_dconc.png` (concentration change; `transfer_dconc.alt.txt`).
All numbers are in `results/tables/matrix_tables.md` (encoder means) and `matrix_per_encoder.csv`.

**Per correction, encoder means (points):**

| Correction | In-domain gain over raw | Foreign gain (12 single pairs) | Worst pair | "Other 3" gain | "All 4" gain | Δ concentration, foreign vs in-domain | Foreign encoder × pair cells with gain > 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Centring | +2.18 | +0.95 | −0.83 | +1.44 | +1.97 | +0.16 | 63% |
| Whitening | +0.72 | +0.52 | −0.72 | +0.91 | +0.94 | +0.24 | 60% |
| Option prior | +0.72 | +0.09 | −1.96 | +0.82 | +1.01 | +0.23 | 55% |
| CSLS | −0.61 | −0.89 | −2.73 | −0.38 | +0.56 | −0.07 | 27% |
| Inverted softmax | +1.19 | −0.26 | −2.89 | +1.09 | +1.75 | +0.08 | 42% |
| Sinkhorn | +1.99 | +0.44 | −1.81 | +1.26 | +1.81 | +0.29 | 60% |
| Centring+IS | +2.18 | +0.30 | −3.01 | +1.81 | +2.61 | +0.30 | 53% |

The in-domain column averages over all four targets, so it includes MASSIVE, where the option-tied corrections lose
accuracy (section 6). That is why the pooled banks can show a larger gain than the in-domain bank.

**Excluding MASSIVE targets** (accuracy against in-domain, encoder mean):

| Correction | Single foreign bank (9 pairs) | "Other 3" | "All 4" |
|---|---:|---:|---:|
| Centring | −1.48 | −1.07 | −0.43 |
| Whitening | −0.66 | −0.28 | −0.16 |
| Option prior | −0.97 | −0.30 | +0.05 |
| CSLS | −1.37 | −0.74 | +0.86 |
| Inverted softmax | −2.77 | −1.42 | −0.37 |
| Sinkhorn | −3.17 | −2.39 | −1.45 |
| Centring+IS | −3.29 | −1.92 | −0.59 |

Bootstrap intervals (`results/tables/dacc_bootstrap.csv`, 140 off-diagonal cells, not
multiplicity-adjusted):

- All 14 CLINC150 pooled cells exclude zero. 13 are worse than in-domain; "all 4" CSLS is better.
- All 14 MASSIVE pooled cells are better than in-domain except centring.
- Most BANKING77 cells include zero, because its eval half has only 501 queries.

Reading the matrix:

- **Robust transfer:**
  - Whitening and option prior lose least (≤ 1 point on balanced targets).
  - HWU64 ↔ MASSIVE is the closest pair: same scenario taxonomy and 56 shared intent names. CLINC150 → HWU64 and CLINC150 → MASSIVE are good too, since CLINC covers many of their everyday scenarios.
- **Fragile transfer:**
  - Any bank from BANKING77, the most specialised domain, applied to the others: centring+IS −6.6 on CLINC, −6.8 on HWU.
  - Banks from everyday-assistant traffic (HWU64, MASSIVE) applied to CLINC150: −3.4 to −4.0 for the IS family and Sinkhorn.
- **Concentration** moves with accuracy. A foreign bank raises the concentration metric on the balanced targets: centring+IS
  on HWU with BANK's bank goes 1.75 → 3.13 max_vs_true, close to raw (3.06). On MASSIVE, concentration falls.
- **Verbatim text overlap check.** HWU64 and MASSIVE share a text source: 19% of HWU64's eval utterances occur
  verbatim in MASSIVE's bank and 18% the other way round (in-domain banks: 0 to 0.2%). Removing those rows
  (`run_dedup.py`) changes accuracy by at most 0.13 points, the same as removing as many random rows. The
  HWU64 ↔ MASSIVE transfer is therefore not driven by the copies.

## 4. Level (c): which learned statistic carries the loss?

Encoder mean over the 3 foreign sources per target. Accuracy against in-domain in points; "src" = foreign component.

| Variant | BANK | CLINC | HWU | MASSIVE | mean |
|---|---:|---:|---:|---:|---:|
| centring+IS, mean = src, IS bank = src (full foreign) | −1.95 | −4.59 | −3.33 | +2.37 | −1.87 |
| centring+IS, mean = **src**, IS bank = tgt | +0.19 | −0.17 | +0.13 | +0.66 | **+0.20** |
| centring+IS, mean = tgt, IS bank = **src** | −0.84 | −4.00 | −2.83 | +2.48 | **−1.29** |
| whitening, μ = src, Σ = src (full foreign) | −0.33 | −1.22 | −0.44 | +1.19 | −0.20 |
| whitening, μ = **src**, Σ = tgt | −0.92 | −0.78 | −0.81 | +0.76 | −0.44 |
| whitening, μ = tgt, Σ = **src** | +0.03 | −0.10 | +0.34 | +0.55 | +0.20 |

- **The covariance transfers.** A foreign Σ is harmless. This is expected at ε = 100, where the ridge dominates and Σ only tilts the metric slightly.
- **The query mean transfers partly.** Alone it costs 0.4 to 1.5 points: plain centring −1.48 on balanced targets; whitening with a foreign μ −0.44.
  Inside centring+IS a foreign mean costs nothing, because the in-domain IS column normaliser absorbs the per-option
  offsets that a wrong mean creates.
- **The per-option traffic statistic does not transfer.** The IS bank is where centring+IS loses its accuracy.
- **Consequence for "fit once" designs:** a global (per-encoder) mean or covariance could be shared across deployments,
  but the option-tied part has to come from the deployment's own traffic. (The sibling folder
  `research_notes/global_correction/` had no outputs yet when this was written; see the hand-over note in the shared notes.)

## 5. Level (b): are the CLINC150-selected hyperparameters near-optimal elsewhere?

For each encoder × dataset with the in-domain bank, the value is chosen on half A (same rule as
`scripts/select_hparams.py`: argmax, ties to the smaller value) and scored on half B. Regret =
acc_B(chosen) − acc_B(frozen), in points, mean over the 5 encoders. Negative means picking per dataset on half A did *worse* than the frozen value
(selection noise). Full table: `results/tables/hparam_regret.md`.

| Correction (frozen) | CLINC | BANK | HWU | MASSIVE |
|---|---:|---:|---:|---:|
| Inverted softmax (c = 1.0), pre-registered grid 0.5 to 1.5 | −0.09 | +0.24 | −0.66 | **+1.95** (median pick c = 0.5) |
| Centring+IS (c = 0.75), pre-registered grid | +0.07 | −0.28 | −0.35 | **+1.95** (c = 0.5) |
| Sinkhorn (c = 1.5), pre-registered grid | 0.00 | −0.04 | −0.75 | **+2.93** (c = 0.5) |
| Sinkhorn, extended grid 0.25 to 3 | +0.67 (c = 3) | −0.20 | −0.49 | +2.99 |
| Whitening (ε = 100), extended grid to 10⁴ | +0.03 | −0.12 | +0.79 | +0.90 (ε = 1,000) |
| CSLS (k = 10; literature value, never tuned), grid 1 to 100 | **+1.97** (k = 50) | **+1.16** (k = 100) | **+1.68** (k = 100) | **+1.75** (k = 100) |

![Hyperparameter curves per dataset](figures/hparam_curves.png)

*Alt text: Five line charts, one per tunable correction (inverted softmax c, centring+IS c, Sinkhorn c,
whitening ε, CSLS k). Each has one line per dataset (CLINC150 blue, BANKING77 orange, HWU64 bluish green,
MASSIVE reddish purple, labelled at the line end) showing the encoder-mean accuracy gain over raw on the
rehearsal eval half. A dashed grey line marks the frozen value and a star marks each dataset's best value. For CLINC,
BANK and HWU the frozen value is at or next to the star. For MASSIVE the curve falls steadily as c rises, and
its best value is the smallest c.*

- **The temperatures transfer between balanced datasets.** The scale-free design works: CLINC's c is within
  selection noise of the best value on BANKING77 and HWU64.
- **MASSIVE wants less correction.** As c → 0, inverted softmax tends to the option prior, and even that is barely
  positive there. This is the imbalance effect of section 6, not a temperature problem.
- **CSLS k = 10 is the clearest case of a hyperparameter that does not suit these datasets.** Larger k averages r(o) over more
  of the bank, so it acts more like a smoothed option prior.
- **Sinkhorn c on CLINC** is still at the edge of the pre-registered grid, and c = 2 to 3 is better by about 0.7 points, as the pre-registration
  anticipated.

## 6. Mechanism: per-option traffic mismatch, and why MASSIVE inverts

**Per-option test** (`mechanism.py`):

- For target B and foreign source A, option j's excess foreign mass is
  x_j = log(share of A's bank whose raw argmax is j) − log(same share for B's bank), with add-1/n smoothing.
- Spearman ρ between x_j and the per-gold-option accuracy change (foreign − in-domain), over the 60 encoder × pair cells:

| Correction | mean ρ | cells with ρ < 0 | Δacc, gold in over-covered third | Δacc, under-covered third |
|---|---:|---:|---:|---:|
| Centring | −0.24 | 97% | −4.4 | +1.6 |
| Whitening | −0.26 | 98% | −2.8 | +1.8 |
| Option prior | −0.24 | 98% | −3.5 | +1.9 |
| CSLS | −0.33 | 100% | −6.2 | +4.6 |
| Inverted softmax | −0.36 | 100% | −7.2 | +3.1 |
| Sinkhorn | −0.37 | 100% | −7.6 | +3.2 |
| Centring+IS | −0.39 | 100% | −8.8 | +3.5 |

A bank works as an estimate of how much traffic each option gets, and each correction discounts options in
proportion to that estimate. A foreign bank misestimates it, and the options it over-covers pay the price.

**Class imbalance** (labels used only for this diagnosis):

| Dataset | Validation max share / mean share | min / mean | normalised entropy |
|---|---:|---:|---:|
| CLINC150 | 1.00 | 1.00 | 1.000 |
| BANKING77 | 1.46 | 0.31 | 0.992 |
| HWU64 | 1.13 | 0.21 | 0.992 |
| MASSIVE-en | **3.87** | **0.00** | **0.907** |

- **Popularity is not hubness.** On MASSIVE, part of what the in-domain bank measures is real popularity, which the corrections then penalise. Accuracy
  rewards popular options, so the correction backfires: inverted softmax −2.7 points with its own bank. The over-penalised popular options
  push picks onto rare ones, so max_vs_true *rises* from 3.20 to 4.47.
- **Why foreign banks help MASSIVE.** HWU64's bank covers the same scenarios with a flatter mix. It corrects the geometric hubs
  without removing the popularity prior, so it does better than MASSIVE's own bank (+4.4 points against in-domain for centring+IS).
- **Implication for the main study.** The bank-based corrections assume that, without hubness, each option's share of bank traffic would be roughly equal. This
  holds for CLINC150, BANKING77 and HWU64 but not for MASSIVE. It may matter for the confirmatory H1/H6 results on MASSIVE.

## 7. What predicts transfer?

Within-encoder Spearman ρ between a pair descriptor and the accuracy change against in-domain, averaged
over the 5 encoders. There are 12 ordered pairs per encoder, or 9 without the MASSIVE target. All descriptors are label-free except
name/text overlap. Definitions are in `predictors.py`; the KL descriptors are in `analyse.py`.

| Descriptor | Centring | Whitening | Option prior | CSLS | IS | Sinkhorn | Centring+IS | Centring+IS, no MASSIVE target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bank-mean distance ‖μ_A − μ_B‖² / tr Σ_B | −0.34 | −0.11 | −0.25 | −0.08 | −0.22 | −0.25 | −0.28 | −0.20 |
| MMD² (RBF) between the banks | −0.35 | −0.11 | −0.26 | −0.07 | −0.21 | −0.24 | −0.28 | −0.19 |
| option coverage (mean max cos of B's options to A's) | +0.58 | +0.31 | +0.51 | +0.13 | +0.45 | +0.47 | +0.52 | +0.57 |
| query coverage (top-10 cos of B's queries to A's bank, relative) | +0.40 | +0.24 | +0.36 | +0.24 | +0.38 | +0.42 | +0.44 | n/a |
| option-prior correlation | +0.34 | +0.16 | +0.28 | +0.23 | +0.30 | +0.36 | +0.38 | +0.18 |
| support (share of B's options with ≥ 10 picks from A's bank) | +0.67 | +0.47 | +0.65 | +0.25 | +0.65 | +0.64 | +0.69 | +0.84 |
| **pick KL** KL(A-picks ‖ B-picks) on B's options | **−0.67** | **−0.40** | **−0.63** | −0.19 | **−0.54** | **−0.55** | **−0.59** | **−0.80** |
| intent-name overlap (labels) | +0.53 | +0.30 | +0.44 | +0.17 | +0.45 | +0.47 | +0.53 | n/a |
| verbatim text overlap | +0.38 | +0.16 | +0.34 | +0.11 | +0.26 | +0.32 | +0.33 | n/a |

![Scatter of transfer loss against MMD and pick KL](figures/predictors.png)

*Alt text: Two rows of four scatter plots (centring, inverted softmax, Sinkhorn, centring+IS). Each dot is
one ordered source → target pair, averaged over the five encoders. Its colour gives the target (CLINC blue,
BANK orange, HWU bluish green, MASSIVE reddish purple) and a small letter gives the source. The y-axis is the accuracy change
against the in-domain bank. Top row: x = MMD² between the two banks; the dots scatter with no clear trend
(ρ −0.13 to −0.63). Bottom row: x = KL between the pick distributions that the foreign and own banks induce on the target's
options; the dots fall roughly along a downward line (ρ −0.52 to −0.86), except the MASSIVE
points, which sit above it.*

- **Embedding-space distribution distance (bank means, MMD) is a weak predictor.** The HWU64 and MASSIVE banks are the closest
  to CLINC150's bank in MMD² (0.012 to 0.013), yet on CLINC150 they lose 3.1 to 4.0 points under inverted softmax, Sinkhorn and centring+IS.
  Overall distance does not reach the part of the distribution that matters.
- **What matters is how the two banks spread over the target's options.** Pick KL and support measure exactly
  that, without labels, at deployment time. This lines up with the per-option mechanism in section 6.
- **Domain overlap matters as far as it changes the pick distribution.**
  - CLINC150 contains banking and credit-card intents, so BANKING77's bank is one-sided for CLINC: it covers those options densely and most of the rest barely (support 0.30: only 30% of CLINC's options get ≥ 10 of its 5,000 rows).
  - In the other direction, CLINC's bank covers BANKING's options broadly (support 0.84), and its loss is small.
  - HWU64 and MASSIVE share scenarios (support 0.95 to 1.00), and transfer between them is the best.
- **The MASSIVE target breaks every descriptor**, because its own bank is the wrong reference (section 6).

## 8. Caveats

- **Validation only, and small.**
  - The rehearsal eval halves have 453 to 1,500 queries.
  - BANKING77 and HWU64 cells have bootstrap 95% intervals about ±1.5 points wide.
  - The bootstrap resamples queries, not encoders.
  - The 140 interval checks are not adjusted for multiplicity.
- **Twelve pairs.** The predictor correlations rest on 12 ordered pairs of 4 datasets. They are not independent: each bank appears 3
  times as a source. Treat the ranking of descriptors as a hypothesis, not a result.
- **Option text.** Everything is `name_def` at K_max. The frozen hyperparameters were selected with `name` options on the full CLINC150
  validation split, so the CLINC150 regret here is not exactly the selection setting.
- **Hyperparameters picked after the fact.** The extended grids and the pooled-bank design were chosen by me in this session. They are not frozen.
- **Sinkhorn batch.** Here Sinkhorn decides only in-scope queries with the bank (no OOS queries in the batch), which differs from the confirmatory batch on CLINC150.
- **Concentration with skewed classes.** On MASSIVE, max_vs_true is driven by rare options with 5 to 10 true queries, so its changes are noisy.
- **Bank size.** Every bank has exactly 5,000 rows, so the pooled banks hold only 1,250 to 1,667 rows per source. Part of the "all 4" result may simply be
  that 1,250 in-domain rows already give most of the gain (compare the pre-registered H7a pool curve).

## 9. Draft pre-registerable hypotheses for a follow-up

All thresholds were set after seeing the validation numbers above. A confirmatory test must use data that has not
been looked at for transfer: the test split under a new pre-registration, and ideally 2 to 4 new intent datasets
(for example SNIPS, ATIS and a new domain-specific set) to break the 12-pair dependence.

- **HT1 (traffic, not geometry, limits transfer).** For centring+IS at K_max (name_def), replacing only the IS
  bank with a foreign bank lowers accuracy against in-domain more than replacing only the centring mean does.
  Measure: mean over the foreign sources per target. Supported if this holds on ≥ 3 of 4 datasets for a majority of open encoders,
  with the difference > 0.5 points on average.
- **HT2 (pick-KL predicts transfer).** Across ordered (source, target) pairs, the label-free KL between the
  pick distributions of the source and target banks over the target's options correlates negatively with
  the centring+IS accuracy change against in-domain. Supported if, for a majority of open encoders, the
  within-encoder Spearman ρ ≤ −0.4 **and** |ρ(pick KL)| > |ρ(MMD²)|. Primary analysis: targets with
  validation max/mean class share < 2. All targets are reported as a secondary analysis.
- **HT3 (popularity confound).** On a balanced dataset (CLINC150), draw the bank and the eval queries from the
  same class distribution with Zipf exponent s ∈ {0, 0.5, 1, 1.5}. Labels are used only to build the samples.
  The in-domain accuracy gain of inverted softmax, Sinkhorn and centring+IS over raw decreases monotonically in s
  (0.3-point tolerance) and is lower at s = 1.5 than at s = 0 for a majority of open encoders. Planned
  exploratory companion: a "de-popularised" bank, reweighted to equal mass per pseudo-label from its raw argmax.
- **HT4 (a small in-domain share suffices).** A 5,000-row bank of which 25% is in-domain and 75% comes from
  other datasets ("all 4") is within 1 point of the full in-domain bank for centring, whitening, option prior and
  centring+IS on ≥ 2 of the 3 balanced datasets, for a majority of open encoders. (Validation: met for
  all four corrections on BANKING77 and HWU64, not on CLINC150, where centring+IS is −1.75.)

Not tested and worth a look: transferring the per-option statistics between datasets that share intents
(HWU64 ↔ MASSIVE, 56 shared names) with a name map, and larger CSLS k in the main grid.

## 10. Files and how to reproduce

```powershell
cd C:\Users\user\OneDrive\Papers\hubness\research_notes\transfer
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe run_matrix.py
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe run_hparams.py
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe predictors.py
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe run_dedup.py
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe mechanism.py
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe analyse.py
```

Under the CPU load of 2026-12-01 (confirmatory run in parallel), `run_matrix.py` took about 40 minutes and `run_hparams.py` about 27 minutes. The rest take a few minutes each.

| File | Contents |
|---|---|
| `common.py` | cache-only loading (`MissingCache` instead of computing), rehearsal halves, pooled banks |
| `run_matrix.py` | level (a) matrix and level (c) decompositions → `results/matrix_rows.csv`, `matrix_correct.npz` |
| `run_hparams.py` | level (b) grids on both halves → `results/hparam_rows.csv` |
| `predictors.py` | label-free pair descriptors → `results/predictors.csv` |
| `run_dedup.py` | HWU64 ↔ MASSIVE verbatim-overlap robustness → `results/dedup_rows.csv` |
| `mechanism.py` | class imbalance and per-option mechanism → `results/tables/mechanism_*.csv` |
| `analyse.py` | all tables in `results/tables/` and figures in `figures/` (with `.alt.txt`) |
| `results/missing_cache.csv` | empty: no cached embedding was missing |
