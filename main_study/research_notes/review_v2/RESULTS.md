# review_v2 results: labelled baseline, placebo and planted hubs, other banks, calibrated prior control

EXPLORATORY, post hoc with respect to `prereg-v1`.
- **Design and predictions** were hashed and committed in 4d26c9f before any run (`DESIGN.md`, `experiments.py`,
  `FROZEN.sha256`). The hashes still match.
- **Run:** once, on 2026-12-04 from 06:20 to 07:50. Cached embeddings only, no API calls, $0.
- **Verdicts:** `results/review_v2/verdicts.json`. Provenance: `results/review_v2/PROVENANCE.md`.
- **Reproduction checks:** all exact (max abs diff 0.0).
  - Label: raw, centring and cIS against `results/phase1/rows.csv`.
  - Banks: the frozen bank against `rows.csv`, and kNN smoothing against review_v1 `hubs/balanced.csv`.
  - Prior: raw and Sinkhorn + oracle against review_v1 `skew/skew.csv` and `prior/jobbert.csv`.
  - The fast kNN smoothing agreed with the frozen function on ≥ 99.9% of argmaxes in every cell (`label/knn_fast_check.csv`).
- **One scoring bug, in a descriptive table only:** see `DESIGN.md` "Dated notes". The K_max means below come from
  `label/summary_kmax_all.csv`, not `verdicts.json`.
- **Correction, 2026-12-04 (after f8fdbf3):** the F2 row and the EM bullet in §5 first said EM was worse "in every
  case". `verdicts.json` shows one exception, BANKING77 at s = 1.5, now stated. The verdict is unchanged. The
  "Paper reviewer scoring" session found it.

Points are accuracy points. "Cells" are dataset × encoder (4 × 5 = 20) at K_max unless stated.

## Scorecard

| ID | Prediction (short) | Result | Verdict |
|---|---|---|---|
| L1 | 1 label per intent (`opt+utt`) ≥ raw + cIS in ≥ 15/20 cells | 6/20 | not supported |
| L2 | m\* reported | median m\* (`opt+utt`, K_max): raw 1, cIS 2, best-of-7 2, kNN smoothing 5 | reported |
| L3 | cIS still gains on 10-label prototypes (≥ 15/20) and is sub-additive (≥ 15/20) | gains in 10/20; sub-additive in 20/20 | not supported |
| Pa-1 | placebo centring passes H1 for ≤ 1/5 open encoders | 0/5 (real centring, same code: 4/5) | supported |
| Pa-2 | placebo mean K_max gain ≤ 0.3 points | −3.90 (cells −10.25 to −0.57) | supported |
| Pb-1 | planted-hub recovery: centring, cIS, Sinkhorn ≥ 0.8; CSLS ≥ 0.5 | 0.98–1.01; CSLS 0.62 | supported |
| B1 | centring and cIS keep ≥ 80% of their gain with a disjoint or a contaminated bank | 0.93–1.04 | supported |
| B2 | Zipf s = 1 bank: Sinkhorn retains less than centring, kNN smoothing ≥ 50% | Sinkhorn 0.48 < centring 1.01, but kNN smoothing 0.42 | not supported |
| B3 | wrong-domain bank: centring keeps ≥ 50%, Sinkhorn < 50% | centring −0.09, Sinkhorn 0.20 | not supported |
| F1 | at s = 1, Sinkhorn + true prior beats calibrated prior-only by ≥ 2 points for ≥ 4/5 encoders, both datasets | 0/5 on both | not supported |
| F2 | Sinkhorn + EM prior beats Sinkhorn + centring-picks prior at s = 1 and 1.5 | EM is worse in 7 of 8 dataset × s cells (both methods); the exception is BANKING77 at s = 1.5 (Sinkhorn 7.27 vs 1.63) | not supported |
| F3 | JobBERT: Sinkhorn + prior beats calibrated prior-only by ≥ 2 points | +1.76 (10.95 vs 9.19) | not supported |

## 1. Labelled baseline and label budget (L1–L3)

Mean accuracy over 20 cells (`label/summary_kmax_all.csv`). The prototype's accuracy is shown; the correction
columns give each one's gain over that prototype.

| K_max | accuracy | + centring | + cIS | + kNN smoothing |
|---|---|---|---|---|
| options only (no labels) | 71.91 | +2.25 | +2.33 | +5.89 |
| `opt+utt`, m = 1 | 72.89 | +0.49 | +1.37 | +4.44 |
| `opt+utt`, m = 2 | 76.54 | −0.11 | +0.40 | +2.80 |
| `opt+utt`, m = 5 | 81.95 | −0.79 | −0.53 | +0.63 |
| `opt+utt`, m = 10 | 84.75 | −0.92 | −0.98 | −0.61 |
| `utt`, m = 1 | 54.53 | +2.21 | +3.77 | +8.62 |
| `utt`, m = 10 | 84.27 | −0.99 | −0.97 | −0.52 |

**Reading.**
- One labelled utterance per intent, averaged into the option embedding, lifts raw by about a point. That is less
  than cIS (L1: 6/20 cells).
- Two labels per intent beat cIS in the median cell, and five beat kNN smoothing.
- Median m\* is the smallest label budget that reaches each reference (`label/m_star.csv`):
  - at K_max: raw 1, cIS 2, best-of-7 2, kNN smoothing 5;
  - at K = 8: 1, 1.5, 1 and 2.
- So, measured in labels, a label-free correction is worth about 2 labels per intent. kNN smoothing is worth about 5.
- The utterance-only prototype needs about 5 labels to reach any reference.
- The corrections fix what labels also fix. Their gain shrinks as m grows and turns negative at m = 2 (centring),
  m = 5 (cIS) or m = 10 (kNN smoothing).
- On 10-label prototypes, cIS gains in only 10/20 cells. It is smaller than on raw in all 20 (sub-additive), so L3
  fails on its first half.
- **Practical rule the data support:** use a correction when there are no labels or one per intent. With five or more
  labels per intent, use the prototypes alone.

## 3. Placebo and planted hubs (Pa, Pb)

**(a) Placebo.**
- Subtracting a random direction of the same length as the bank mean never produces the H1 pattern: 0/5 open
  encoders, against 4/5 for real centring run through the same code.
- Only 9.8% of single (cell, direction) pairs pass `h1_cell`.
- At K_max the placebo costs 3.90 points on average. Its range is −10.25 to −0.57 by cell and −29.94 to +1.12 by
  single direction.
- **Reading:** the gain comes from removing the shared direction itself, not from any perturbation of that size.

**(b) Planted hub.**
- Setting:
  - δ was chosen on validation: 0.04–0.64. Every cell reached a busiest-ratio rise of ≥ 1.0.
  - Planting one option cost raw 1.19 points on average (17/20 cells qualify). Planting five
    cost 3.76 points (20/20 qualify). A cell qualifies if at least one seed lost ≥ 1 point.
- Median recovery:

  | | centring | cIS | Sinkhorn | CSLS |
  |---|---|---|---|---|
  | m = 1 | 0.990 | 0.989 | 1.012 | 0.622 |
  | m = 5 | 0.981 | 0.989 | 0.956 | 0.620 |

- **Reading:**
  - Centring, cIS and Sinkhorn undo a hub created along the shared direction almost fully.
  - CSLS undoes about 60% of it. Its local correction does not see a global shift.
  - The caveat is that the plant moves options along u, the direction centring removes, so the test favours
    centring by construction. It shows the mechanism works as described; it does not show that real hubs are made
    this way.

## 2. A bank that is not the training set (B1–B3)

Median retention (gain with this bank ÷ gain with the frozen bank). Eligible cells: those where the frozen gain is
≥ 0.5 points (centring 17, cIS 15, Sinkhorn 15, kNN smoothing 20).

| bank | centring | cIS | Sinkhorn | kNN smoothing |
|---|---|---|---|---|
| (a) disjoint training rows | 1.01 | 1.04 | 1.04 | 1.08 |
| (a′) validation split | 1.00 | 0.97 | 1.02 | 0.90 |
| (c) 20% out-of-scope + 10% near-duplicates | 1.03 | 0.93 | 0.89 | 0.97 |
| (d) Zipf s = 0.5 | 1.08 | 0.94 | 0.94 | 0.95 |
| (d) Zipf s = 1 | 1.01 | 0.51 | 0.48 | 0.42 |
| (b) another dataset | −0.09 | −0.75 | 0.20 | −0.31 |

Mean gain over raw (points) by dataset, for the wrong-domain and Zipf s = 1 banks against the frozen bank:

| dataset | frozen: centring / cIS / kNN / Sinkhorn | wrong domain: same order | Zipf s = 1: same order |
|---|---|---|---|
| CLINC150 (← BANKING77) | +1.83 / +3.20 / +4.73 / +3.90 | −1.46 / −3.48 / −3.13 / +0.61 | +1.87 / +1.68 / +1.14 / +2.56 |
| BANKING77 (← MASSIVE) | +1.16 / +2.44 / +5.29 / +3.36 | −0.81 / −0.92 / −1.54 / +1.48 | +0.65 / +0.42 / +2.24 / +1.19 |
| HWU64 (← BANKING77) | +4.00 / +4.68 / +8.77 / +4.74 | +0.59 / −1.26 / −0.06 / −0.00 | +3.47 / +3.15 / +5.28 / +2.12 |
| MASSIVE (← BANKING77) | +2.03 / −1.02 / +4.75 / −2.31 | +0.75 / +0.09 / −0.46 / −0.07 | +2.30 / +1.35 / +2.69 / −0.31 |

**Reading.**
- Any bank from the right domain works:
  - unseen training rows;
  - the validation split;
  - a bank with 20% out-of-scope rows and 10% near-duplicates;
  - a mildly skewed bank.
- The corrections do not need the exact frozen bank (B1).
- A heavily skewed bank (s = 1) halves cIS, Sinkhorn and kNN smoothing. Centring keeps all of its gain, because a mean
  is insensitive to which intents dominate. B2 fails only because kNN smoothing keeps 42%, not 50%.
- A bank from another dataset removes the gain or reverses it. That holds even for CLINC150 ← BANKING77, where about
  30 of 150 intents share the domain.
- B3 predicted that centring would transfer, and it does not. The bank must come from the deployment's own query
  distribution.
- This qualifies the earlier transfer finding. That finding was about the shared direction transferring across
  *encoders* or settings on the same data, not about using another dataset's queries.

## 5. A fair prior-only control (F1–F3)

Calibration: β_cal = 1/T, with T = 0.0064–0.042 fitted on validation, so β_cal is about 24–156.

Mean gain over raw (points), mean over 5 encoders × 3 seeds:

| | s | calprior + true π | Sinkhorn + true π | calprior + EM | Sinkhorn + EM | calprior + est | Sinkhorn + est |
|---|---|---|---|---|---|---|---|
| CLINC150 | 0 | 0.00 | +4.18 | −4.94 | −7.61 | −1.52 | −0.77 |
| | 0.5 | +1.57 | +5.30 | −4.19 | −6.76 | −0.77 | −0.26 |
| | 1 | +6.45 | +4.65 | +0.94 | −2.79 | +3.79 | +3.40 |
| | 1.5 | +6.04 | +4.22 | +2.37 | +0.20 | +4.16 | +2.34 |
| BANKING77 | 0 | 0.00 | +3.58 | −10.28 | −15.98 | −2.25 | −2.35 |
| | 0.5 | +2.12 | +4.25 | −8.64 | −14.16 | −0.96 | −0.96 |
| | 1 | +6.12 | +5.26 | −4.40 | −8.84 | +0.90 | +1.79 |
| | 1.5 | +17.45 | +15.99 | +8.03 | +7.27 | +7.03 | +1.63 |

**F1 at s = 1, Sinkhorn + true π minus calprior + true π, by encoder** (bge-small, bge-large, e5-large, gte-large, ModernBERT):
- CLINC150: −1.30, −0.87, −6.36, −1.15, +0.66.
- BANKING77: −1.27, −1.77, −0.38, −1.02, +0.13.

**JobBERT NB/NT:** calprior + true π +9.19, Sinkhorn + true π +10.95, calprior + EM −11.66, Sinkhorn + EM −12.74.

**Reading.**
- This closes E-prior's caveat, and against the paper's framing.
- With a properly calibrated temperature, adding log π to the raw score does as well as Sinkhorn with the same prior
  under skew, or better:
  - At s = 1 it is ahead for 8 of 10 encoder-dataset pairs (by 0.38–6.36 points); ModernBERT is the exception on both
    datasets (Sinkhorn ahead by 0.66 and 0.13).
  - At s = 1.5 it is ahead by 1.82 (CLINC150) and 1.46 (BANKING77) points on average.
  - On JobBERT it is 1.8 points behind, which is under the 2-point bar.
- So under label shift, Sinkhorn's gain is a prior effect. A calibrated prior-only baseline captures it.
- What Sinkhorn adds beyond a prior is its hubness gain at s = 0 and 0.5 (+3.6 to +5.3), where the prior term adds
  nothing or little.
- The earlier E-prior verdict (prior-only recovers 36% on JobBERT) came from the frozen β, which was 3–4× too warm.
- **EM / MLLS mostly makes things worse (F2).** In 7 of 8 dataset × s cells it is worse than the centring-picks
  estimate, for Sinkhorn and for calprior alike. The exception is BANKING77 at s = 1.5, where it is better:
  Sinkhorn 7.27 against 1.63, and calprior 8.03 against 7.03. At s ≤ 0.5 its prior is further from the truth than the centring-picks
  estimate (total variation 0.23–0.30 against 0.14–0.17), and at every s it over-weights hubs
  (`prior/em_diagnostic.csv`). On BANKING77 at s = 0, EM puts 32.5% of
  its mass on raw's 10 busiest options; the truth there is 13.0%. On CLINC150 it is 16.3% against 6.7%.
- EM takes miscalibrated, hub-biased posteriors at face value. It reads hubness as label shift and amplifies it. This
  is a concrete reason why label-shift estimators should not be run on raw embedding scores.

## What this changes for the paper (for the reviewer session, which owns `paper/`)

1. **Labels.** Each correction is worth roughly 2 labelled utterances per intent (kNN smoothing about 5). With five or
   more labels per intent, the prototypes alone are best and the corrections hurt slightly. This is a useful,
   bounded claim for practitioners.
2. **Mechanism.** The placebo and the planted hub both support "removing the shared direction is what helps": a
   matched random shift hurts, and a hub planted along the shared direction is undone by centring, cIS and Sinkhorn
   almost fully.
3. **Bank requirement.** Any unlabelled sample from the deployment's own distribution works, including noisy or mildly
   skewed ones. A bank from another dataset does not work. Strong skew in the bank halves the gain of everything
   except plain centring.
4. **Skew.** Sinkhorn's advantage under label shift should not be credited to hubness correction: a calibrated
   log-prior baseline matches or beats it. The paper should drop or soften any statement that Sinkhorn beats a
   prior-only control under skew (F1 and F3 not supported). Its balanced-setting gain is unaffected.
