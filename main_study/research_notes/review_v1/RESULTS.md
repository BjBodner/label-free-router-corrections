# review_v1 results: E-held, E-batch, E-null, E-hubs, E-H5, E-prior, An3

EXPLORATORY. These analyses are post hoc with respect to `prereg-v1`. Design and script were hashed and committed before
any run (commit 86380a9, `FROZEN.sha256`; the hashes still match). Each analysis was run once, on 2026-12-03/04,
on cached embeddings only. Verdicts are in `results/review_v1/verdicts.json`. There is no multiplicity correction.

## Scorecard

| ID | Prediction (short) | Verdict |
|---|---|---|
| E-held-1 | H1 holds with held-out selection / without Sinkhorn (V1, V2, V3) | **Supported** (4/5 under each) |
| E-batch-1 | Sinkhorn − cIS gap at b = 16 below 0.5 points on both datasets | Not supported |
| E-batch-2 | The gap does not fall as b grows | Not supported |
| E-null-1 | Excess over the symmetrised null > 1 at K_max, ≥ 4/5 on both | **Supported** (5/5 on both) |
| E-null-2 | Excess rises from K = 8 to K_max, ≥ 4/5 on both | **Supported** (5/5 on both) |
| E-null-3 | skew(N_5) above its random null for 5/5 and rising, on both | Not supported (BANKING77 2/5) |
| E-hubs-1 | MP, NICDM, DIS do not beat max(cIS, kNN smoothing) on balanced data | **Supported** |
| E-hubs-2 | Under skew, DIS loses while MP and NICDM do not | Not supported (all three lose) |
| E-H5-1 | OOS absorption by validation-chosen hubs: lower bound > 6.7%, ≥ 3/5 | **Supported** (4/5) |
| E-prior-1 | Tempered prior-alone recovers ≥ 50% of oracle Sinkhorn's gain under skew | Not supported |
| E-prior-2 | The same on JobBERT NB/NT | Not supported (36%) |
| E-prior-3 | Tempered ≥ untempered at every s > 0 | **Supported** |
| An3-1 | Hub errors are less confident (AUROC < 0.5 in a majority) | Not supported (2/20; opposite direction) |
| An3-2 | Abstention removes hub errors preferentially at 80% coverage | Not supported (1/20; opposite direction) |

Reproduction checks: V0 reproduces the frozen H1 (5/5 open encoders, H8 holds); the skew run reproduces E3's raw and
oracle-Sinkhorn accuracies exactly (max abs difference 0.0).

## E-held (the posting blocker)

- V0 (frozen: best of 7 on test) 5/5. V1 (best of 7 chosen on validation) 4/5. V2 (best of 6 without Sinkhorn, on test)
  4/5. V3 (best of 6 chosen on validation) 4/5. Each meets the reviewer's ≥ 4/5 bar.
- ModernBERT is the encoder that fails in V1, V2 and V3. H8 (all 3 API encoders) holds under every variant.
- The validation choice differs from the test choice in 3 of 20 open cells (V1 vs V0) and 4 of 20 (V3 vs V2).
- Per-cell choices and gaps: `results/review_v1/held/choices.csv`; validation scores: `held/val_kmax.csv`.

**Reading.** The scaling claim does not depend on choosing the correction on test, nor on Sinkhorn.

## E-batch

Mean Sinkhorn − cIS gap over the 5 open encoders, in points (OOS excluded, multinomial batches drawn with replacement):

| Dataset | b = 16 | 64 | 256 | 1024 | full |
|---|---|---|---|---|---|
| CLINC150 | +0.35 | +0.17 | +0.37 | +0.38 | +0.96 |
| BANKING77 | +0.70 | −0.06 | +0.55 | +0.28 | +0.92 |

- E-batch-1 fails on BANKING77 (+0.70 at b = 16). E-batch-2 fails: the gap is not monotone in b.
- Each per-encoder small-batch gap carries resampling noise of roughly ±0.4 points (about 2n scored queries,
  against cIS on the fixed full set), so the ordering among b = 16…1024 is not informative.
- The full-batch gap (≈ 0.9 points) is about twice the small-batch gaps (≈ 0.2–0.7), and the small-batch gaps stay
  positive on average. So much of Sinkhorn's edge over cIS needs the full balanced test batch, but not all of it
  (the frozen 5,000-row bank keeps the transport near-balanced even at b = 16).
- E-batch-3: CLINC150 full-batch gap without OOS +0.96, against +0.70 with OOS in the batch (frozen K_max).
- Per encoder: `results/review_v1/batch/batch.csv`.

## E-null

- Excess of the busiest-option ratio over the symmetrised-confusion null at K_max: CLINC150 1.35–1.52,
  BANKING77 1.28–1.69, against 1.04–1.11 at K = 8; above 1 and above its K = 8 value for 5/5 on both.
- Mean excess rises monotonically with K: CLINC150 1.055 → 1.100 → 1.208 → 1.305 → 1.319 (K = 75) → 1.446;
  BANKING77 1.095 → 1.181 → 1.256 → 1.359 → 1.389.
- skew(N_5) at K_max exceeds the random-top-5 null's 95th percentile for 5/5 on CLINC150 but only 2/5 on BANKING77
  (e5-large 3.70 and ModernBERT 0.98 pass; bge-small 0.28 vs 0.47, bge-large 0.36 vs 0.56, gte-large 0.17 vs 0.49
  fail). It rises from K = 8 (all negative) for 5/5 on both.
- `results/review_v1/null/null_rows.csv` (per subset), `null/nk_null.csv` (random-top-5 null).

**Reading.** Concentration is directional (hubs receive more errors than they give) beyond what symmetric semantic
confusion explains, and the directional excess grows with K. The classic k-occurrence skew is a weaker signal on
BANKING77.

## E-hubs

Balanced (test, K_max, 4 datasets × 5 open encoders, mean accuracy): kNN smoothing 77.79, cIS 74.23, DIS 72.88,
NICDM 72.72, mutual proximity 72.62, raw 71.91. Each of MP, NICDM, DIS beats raw in 15 of 20 cells (kNN smoothing 20).

Skew (E3 design), mean gain over raw in points:

| | CLINC150 s = 1.0 | 1.5 | BANKING77 s = 1.0 | 1.5 |
|---|---|---|---|---|
| inverted softmax | −12.85 | −32.58 | −12.13 | −26.99 |
| cIS | −14.17 | −43.92 | −11.43 | −27.77 |
| DIS | −13.31 | −32.82 | −12.26 | −26.70 |
| mutual proximity | −14.74 | −43.21 | −15.08 | −25.89 |
| NICDM | −9.08 | −11.80 | −8.12 | −22.11 |
| kNN smoothing | −5.80 | −35.72 | −6.23 | −23.16 |
| Sinkhorn + oracle prior | +4.65 | +4.22 | +5.26 | +15.99 |
| Sinkhorn + estimated prior | +3.40 | +2.34 | +1.79 | +1.63 |

**Reading.** Every classic hub reduction assumes balanced option use and loses badly under skew; this is not
specific to inverted softmax or DIS. Only prior-aware Sinkhorn gains.

## E-H5

Share of the 1,000 CLINC150 OOS queries absorbed by the 10 busiest options on validation picks (Wilson 95% CI):
bge-small 10.3% [8.6, 12.3], bge-large 7.8% [6.3, 9.6], e5-large 13.5% [11.5, 15.8], gte-large 9.8% [8.1, 11.8],
ModernBERT 12.7% [10.8, 14.9]; API: openai-large 10.8% [9.0, 12.9], openai-small 9.6% [7.9, 11.6],
gemini 9.2% [7.6, 11.2]. Null 6.7%. bge-large's lower bound is below it. Validation and test top-10 sets share 4–8
options. `results/review_v1/h5/h5.csv`.

## E-prior

- E3 skew, mean gain over raw (oracle π): tempered raw+prior −15.66 / −8.40 (CLINC150 s = 1.0 / 1.5) and
  −16.41 / +1.25 (BANKING77), against oracle Sinkhorn +4.65 / +4.22 / +5.26 / +15.99. Recovery: −3.37, −1.99,
  −3.12, +0.08. Even at s = 0.5 the tempered prior loses 5.4–5.6 points.
- Untempered raw+prior is far worse (−28.6 to −74.4 at s > 0), so E-prior-3 holds.
- JobBERT NB/NT, mean gain over raw: Sinkhorn + prior +10.95, tempered raw+prior +3.96 (36% recovery), untempered −18.91.
- **Diagnosis (after the run).** The pre-registered temperature β = IS_C / std(bank scores) is 3.0–4.3× smaller than
  the validation-calibrated inverse temperature 1/T (e.g. CLINC150 bge-small 14.2 vs 51.4; e5-large 36.5 vs 155.6).
  The log-softmax is therefore too flat and log π still dominates it. This is a choice in the frozen design, not a
  code bug, so the verdicts stand as above. A prior-alone control with the calibrated 1/T would be a separate,
  post hoc check; it has not been run.
- **Correction (2026-12-04, found by the paper reviewer session).** DESIGN.md's E-prior "Problem" paragraph is wrong,
  and DESIGN.md stays as frozen (FROZEN.sha256). The earlier post hoc control was already tempered:
  `research_notes/credibility/posthoc_prior_control.py` line 22 scores β·cos + log π with
  β = `scale_free_beta(B@O.T, IS_C)`. That has the same argmax as log_softmax(β·cos) + log π, because log_softmax only
  subtracts a per-row constant.
  - Its values in `results/credibility/posthoc_prior_control.json` equal this run's tempered arm exactly: CLINC150
    −15.66 / −8.40, BANKING77 −16.41 / +1.25 (s = 1.0 / 1.5), −5.38 / −5.60 at s = 0.5, and JobBERT NB/NT +3.96.
  - So the tempered arm reproduces the post hoc control; only the untempered arm is new.
  - The premise "log π was added to raw cosine and swamped it" does not describe the earlier control.
  - The verdicts above are unchanged. E-prior-1 and E-prior-2 score the tempered arm, and E-prior-3 compares it with the
    new untempered arm.
  - The paper's App. F was corrected to match (reviewer session, 2026-12-04).

## An3 (App. M placeholder)

Raw, K_max, test, 20 open cells, temperature fitted on validation; no cell excluded.

- AUROC(hub-error confidence > non-hub-error confidence): median 0.565, mean 0.575, range 0.469–0.705; below 0.5 in
  only 2 of 20 cells (HWU64/gte-large, MASSIVE/bge-large). Per dataset: CLINC150 0.628, BANKING77 0.601,
  HWU64 0.539, MASSIVE 0.531.
- Median confidence, hub ÷ non-hub errors: median 1.14 (0.89–1.43).
- Hub share of errors: 37.6% of all errors → 40.5% of retained errors at 90% coverage → 42.7% at 80% (cell means);
  it falls at 80% in only 1 of 20 cells.
- Hubs from validation picks: AUROC median 0.566 (5/20 below 0.5); share 32.9% → 35.5% → 37.1% (falls in 4/20).

**Reading.** Hub errors are confident errors. Confidence-based abstention keeps them preferentially, so it is not a
substitute for correcting hubs.
