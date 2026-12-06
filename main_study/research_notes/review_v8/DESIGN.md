# review_v8: split-half headroom regression (D9) and standard prior estimators under skew (S6)

EXPLORATORY. Designed 2026-12-04, before either analysis is run. Post hoc with respect to `prereg-v1`.

**Why.** Backlog items D9 and S6 (`research_notes/BACKLOG.md`, end of the section-2 table), both approved by Benjy
on 2026-12-04 and relayed by the coordinating session. Both are free: cached embeddings and cached results only, no
API calls, no GPU, $0.

**Split of work.** This session writes only to `research_notes/review_v8/` and `results/review_v8/`. It does not
touch `paper/`, the backlog, any frozen file, or anything in `review_v1/` or `review_v2/`.

**Commitments** (the review_v2 protocol).
- This file and `experiments.py` are hashed in `FROZEN.sha256` (with an ISO timestamp) before any run. The user has
  not asked for a commit, so the freeze is the hash file, not a commit. `RESULTS.md` quotes the hashes and confirms
  the files did not change before the run.
- `experiments.py` imports the frozen review_v1 script for loading and the cache-only embedding patch (hashed in
  `research_notes/review_v1/FROZEN.sha256`; re-checked 2026-12-04: both hashes match). It also uses the credibility
  helper `sinkhorn_prior` (`research_notes/credibility/common.py`, hash dab620f4…, unchanged since its freeze).
- Each analysis is run once (`run d9`, `run s6`, then `score` once).
- Every prediction is reported as supported or not, with all its values. No multiplicity correction.
- A code bug found after a run is fixed in a dated note below, and both runs are reported.
- The predictions below were set by the coordinator before any result was seen and are copied verbatim. Implementation
  detail is added under each; thresholds are unchanged.

---

## D9. Split-half headroom regression

**Question (verbatim).** Does "the gain does not grow at matched raw error" survive without shared noise?

**Setup (verbatim from the coordinator).** Mirror the existing matched-error regression (same corrections: centring,
centring + inverted softmax, Sinkhorn; same 4 datasets; 5 open encoders; every K below the full set; same subsets and
option texts as its source). For each encoder × dataset × K × subset, split the scored test queries into two halves by
a fixed seeded hash of the query id (seed 0). Cross-fit: raw error measured on half A with the gain (correction
accuracy − raw accuracy, points) measured on half B, and vice versa; the unit's outcome and regressor are the averages
over the two directions' pairs (record each direction too). Note that Sinkhorn decides a batch jointly: run it on the
full subset as frozen and only score the halves; say so. Per correction × dataset (12 cells), regress gain on raw
error (points) and log2 K with encoder fixed effects. Intervals: 2,000-rep cluster bootstrap resampling subsets (all K
of a subset together) within encoder, percentile 95%.

**Predictions (verbatim).**
- D9-1: the log2 K coefficient is ≤ 0 in at least 9 of 12 cells.
- D9-2: the 95% CI upper bound of the log2 K coefficient is below +0.25 points per doubling of K in at least 9 of 12 cells.
- D9-3: the raw-error coefficient's 95% CI lies above 0 in at least 9 of 12 cells.
- Also report the original (same-half) estimates beside the split-half ones.

**Source being mirrored.** `crv_hk_*` in `paper/scripts/make_paper_numbers.py` read
`research_notes/api_unsat/headroom_vs_k.csv`, made by `research_notes/api_unsat/headroom_vs_k.py`: Phase 1 test rows
(`results/phase1/rows.csv`), `name_def`, the 5 open encoders, every K below the full set present in `rows.csv`, the
30 frozen subsets per K; per dataset and correction, OLS `gain_pts ~ raw_err + log2 K + C(encoder)`.

**Implementation detail.**
- *Units.* The K values are those in `rows.csv` below K_max: CLINC150 and BANKING77 {8, 16, 32, 64}, HWU64 and MASSIVE
  {8, 16, 32}. (CLINC150 also has K = 75 subsets in `subsets/`, but Phase 1 did not score them and the source
  regression does not use them; they are excluded.) 30 subsets per K. Units per cell: 600, 600, 450, 450.
- *Scoring.* Each subset is scored with the frozen `hubharness.run.evaluate_subset` (frozen bank, frozen
  hyperparameters, `name_def`), which returns the per-query correctness of the scored in-scope test queries. For
  CLINC150 the 1,000 test OOS queries are in the batch, as frozen. **Sinkhorn decides a batch jointly; it is run once on
  the full subset batch as frozen, and only its scoring is split into halves.** The other three methods score each
  query independently, so their split is exact. The recomputed full-subset accuracies must equal `rows.csv`
  (max abs diff ≤ 1e-12; the run asserts it).
- *Halves.* Query id = `"<dataset>:test_in:<i>"`, i the query's index in the dataset's test in-scope split. Half =
  `int(sha256("0|" + id).hexdigest(), 16) mod 2` (0 → A, 1 → B; "0" is the seed). A query is in the same half for every
  encoder, K, subset and correction. Half sizes are recorded per unit.
- *Variables (points).* raw error = 100 × (1 − raw accuracy); gain = 100 × (correction accuracy − raw accuracy), each
  on the stated half. log2 K ∈ {3, 4, 5, 6}.
- *Estimators,* all OLS `y ~ 1 + x + log2 K + encoder dummies` per correction × dataset:
  - `same_half`: x and y on the full subset (the original). It must reproduce `headroom_vs_k.csv`
    (`slope_logK_given_err`, `pts_per_pt_raw_err`, within 1e-4, the file's rounding).
  - `dir_AB`: x = raw error on A, y = gain on B. `dir_BA`: x = raw error on B, y = gain on A.
  - **`crossfit` (primary, used for the verdicts):** each coefficient is the mean of the `dir_AB` and `dir_BA`
    coefficients.
  - `avg_unit` (the setup's literal wording, reported with its own verdict counts): x = (err_A + err_B)/2,
    y = (gain_B + gain_A)/2, one row per unit.
- *Why `crossfit`, not `avg_unit`, is primary (pre-run deviation, made from algebra only, before any outcome).* With
  a = raw accuracy and c = correction accuracy on each half, `avg_unit` has x = 1 − (a_A + a_B)/2 and
  y = (c_A + c_B)/2 − (a_A + a_B)/2. With halves of equal size these are exactly the full-subset raw error and gain, so
  the noise in raw accuracy enters x and y together again: `avg_unit` reproduces the shared-noise structure the analysis
  is meant to remove (up to half-size imbalance). Each direction alone has x and y on disjoint queries. Averaging the
  two direction estimates (standard cross-fitting) keeps that property and uses all the data. The coordinator's
  predictions and thresholds are applied unchanged to `crossfit`; the same counts are also reported for `avg_unit`,
  `same_half`, `dir_AB` and `dir_BA`.
- *Known limitation, stated in advance.* Measuring x on a disjoint half removes the shared noise but adds classical
  measurement error to x. That attenuates the raw-error coefficient toward 0 and lets log2 K (correlated with raw
  error) absorb part of the headroom effect, which pushes the log2 K coefficient up. The split-half estimate is
  therefore conservative for D9-1/D9-2 and for D9-3.
- *Bootstrap.* 2,000 reps, rng `default_rng(20261208)`. In each rep, for each encoder independently, 30 subset indices
  are drawn with replacement from {0…29}; a drawn index brings all K rows of that subset index for that encoder. The
  same draws are used for every cell and every estimator in a rep (paired). For `crossfit` each rep fits both
  directions and averages. 95% interval = 2.5th and 97.5th percentiles.
- *Verdict counts.* D9-1: `crossfit` point estimate of log2 K ≤ 0. D9-2: its bootstrap 97.5th percentile < +0.25.
  D9-3: the raw-error coefficient's bootstrap 2.5th percentile > 0. Each needs ≥ 9 of 12 cells.

---

## S6. Standard prior estimators under skew

**Question (verbatim).** Is the weak label-free result an artefact of a weak estimator?

**Setup (verbatim from the coordinator).** The E3 controlled-skew grid exactly as used in the paper (CLINC150 and
BANKING77 at the full option set; Zipf s ∈ {0, 0.5, 1, 1.5}; its 3 seeds; 5 open encoders; its resampled bank and
scored test queries). Estimators of the traffic prior π, each from the resampled bank (unlabelled) plus, where stated,
the labelled validation split of the dataset (the same split the calibrated control uses):
- (a) centring-picks (the paper's existing estimate; reproduce it and assert equality with the paper's values);
- (b) BBSE (Lipton et al. 2018): confusion matrix of raw-cosine argmax on validation, applied to the bank's
  predicted-label distribution; solve with least squares, clip negatives to 0 and renormalise;
- (c) MLLS + BCTS (Alexandari et al. 2020): fit bias-corrected temperature scaling (one temperature, per-class biases)
  on validation raw-cosine scores; then EM (Saerens et al. 2002) on the bank's calibrated posteriors to convergence
  (tol 1e-6, max 1,000 iterations);
- (d) the true resampling prior (oracle).

Plug each π̂ into (i) Sinkhorn as its column marginal (frozen settings) and (ii) the calibrated log-prior control (raw
cosine at the validation-calibrated inverse temperature plus log π̂), both as in the paper. Metrics per dataset × s,
averaged over encoders and seeds (report per encoder too): total variation TV(π̂, π); accuracy gain over raw (points);
keep share = gain with π̂ ÷ gain with the true π (same correction).

**Predictions (verbatim).**
- S6-1: TV of MLLS+BCTS is below TV of centring-picks in at least 6 of 8 dataset × s cells.
- S6-2: TV of BBSE is below TV of centring-picks in at least 6 of 8 dataset × s cells.
- S6-3: at s ∈ {1, 1.5}, Sinkhorn with the MLLS+BCTS π̂ keeps at least 50% of true-prior Sinkhorn's gain over raw in
  at least 3 of 4 dataset × s cells.
- S6-4: at s = 0, Sinkhorn with the MLLS+BCTS π̂ is within 1.0 point of uniform Sinkhorn on both datasets.
- Also report the same for BBSE and for the calibrated log-prior control (descriptive, no prediction).

**Sources being mirrored.** `crv_e3_*` read `results/credibility/e3/<dataset>.csv`, made by
`research_notes/credibility/e3_zipf.py`; `rv2_prior_*` read `results/review_v2/verdicts.json` → `prior`, made by
`research_notes/review_v2/experiments.py run prior`.

**Implementation detail.**
- *Grid.* The RNG sequence of `e3_zipf.py` / review_v1 `run_skew` / review_v2 `run_prior`, unchanged:
  `default_rng([20261203, dataset index, int(10 s), seed])` → π (Zipf over a random rank order) → 2,000 bank labels →
  bank rows from the training pool → as many test labels as the test split (CLINC150 4,500; BANKING77 3,080) → test
  rows. Options are `name_def` at K_max (150, 77). Scored queries contain no OOS.
- *Validation split.* `hubharness.splits.val_in` (in-scope validation; CLINC150 3,000 rows, 20 per intent; BANKING77
  1,003 rows, 4–19 per intent, none empty). π_s = its empirical label frequencies.
- *(a) centring-picks:* `est = (bincount(argmax centring(B, O, B)) + 1)`, normalised, as in E3.
- *(b) BBSE:* ŷ = argmax of raw cosine on validation; joint confusion C[i, j] = P̂(ŷ = i, y = j) on validation;
  μ̂[i] = share of the bank whose raw-cosine argmax is i; w = `numpy.linalg.lstsq(C, μ̂)`; π̂ = clip(w ⊙ π_s, 0),
  renormalised (Lipton et al.'s weight form; equivalent to solving for π directly when C is invertible). The number
  of clipped entries is recorded.
- *(c) MLLS + BCTS:* calibrated log-posterior = a·s + b with a > 0 (one inverse temperature) and b ∈ R^K (per-class
  biases), fitted by minimising mean NLL on the validation raw-cosine scores (L-BFGS-B, analytic gradient, start
  a = 1/T from `metrics.fit_temperature`, b = 0, gtol 1e-9, maxiter 10,000). No regulariser (the biases' common shift is
  unidentified and harmless). EM (Saerens et al. 2002): start π = π_s; each step reweights the bank's calibrated
  posteriors by π/π_s, renormalises rows and sets π to their mean; stop when max |Δπ| < 1e-6 or after 1,000 iterations.
  Iterations and convergence are recorded.
- *(d) oracle:* π.
- *Use of π̂.* For both methods π̂ is floored at 1e-12 and renormalised before use (only BBSE can produce exact zeros;
  the run asserts the floor leaves (a) and (d) unchanged). TV uses the unfloored π̂: TV = ½ Σ |π̂ − π|.
  - Sinkhorn + π̂: `credibility/common.sinkhorn_prior(q, O, B, π̂)` (frozen c = 1.5, 100 iterations, the resampled bank
    plus the scored queries as the batch), as in E3.
  - Calibrated log-prior + π̂: `(q·Oᵀ)/T + log π̂`, T = `metrics.fit_temperature` on validation raw scores at K_max, as
    in review_v2 item 5.
  - References: raw, and uniform Sinkhorn (`corrections.sinkhorn`), as in E3.
- *Reproduction asserts (exact, ≤ 1e-12).* raw, uniform Sinkhorn, Sinkhorn + centring-picks and Sinkhorn + oracle
  against `results/credibility/e3/<dataset>.csv`; raw, Sinkhorn + {oracle, centring-picks} and calibrated log-prior +
  {oracle, centring-picks} and T against `results/review_v2/prior/prior.csv`.
- *Metrics.* gain = 100 × (accuracy − raw accuracy) on the same draw. Per dataset × s: means over the 15 encoder × seed
  draws. Keep share (cell) = mean gain with π̂ ÷ mean gain with π (same correction; undefined if the oracle mean gain
  ≤ 0, which counts as not meeting S6-3). Per encoder: the same with means over the 3 seeds.
- *Verdict counts.* S6-1/S6-2: cell-mean TV strictly below the centring-picks cell-mean TV, ≥ 6 of 8. S6-3: keep share
  ≥ 0.5 in ≥ 3 of the 4 cells at s ∈ {1, 1.5}. S6-4: |mean acc(Sinkhorn + MLLS) − mean acc(uniform Sinkhorn)| ≤ 1.0
  point at s = 0 on both datasets.

---

## Outputs

- `results/review_v8/d9/units.csv`: one row per dataset × encoder × K × subset × correction (half sizes, raw and
  correction accuracy on full, A, B; the derived raw error and gain for every estimator).
- `results/review_v8/d9/coefs.csv`: per correction × dataset × estimator × term, the point estimate and bootstrap
  2.5/97.5 percentiles; `results/review_v8/d9/repro.csv`: the `same_half` reproduction against `headroom_vs_k.csv`.
- `results/review_v8/s6/runs.csv`: one row per dataset × encoder × s × seed × method (accuracy, gain);
  `s6/priors.csv`: TV and fit diagnostics per draw and estimator; `s6/cells.csv`, `s6/per_encoder.csv`: summaries.
- `results/review_v8/verdicts.json`; `results/review_v8/PROVENANCE.md` (sha256 of each output); `RESULTS.md` here.

## Preflight (before the freeze; shapes and availability only)

`research_notes/review_v8/preflight.py`, run 2026-12-04. No accuracy, gain or estimate was computed.
- `results/phase1/rows.csv` (`name_def`, open 5): K below the full set and 30 subsets per K as listed above. Scored
  in-scope queries per subset (K < K_max): CLINC150 240–1,920; BANKING77 320–2,560; HWU64 107–582; MASSIVE 174–2,111.
- Cached for every open encoder: frozen bank (5,000), options, test in-scope (4,500 / 3,080 / 1,076 / 2,974); CLINC150's
  1,000 test OOS queries (the other three datasets have none).
- E3 datasets: training pools (15,250 / 9,000), validation in-scope (3,000 / 1,003, every class present) cached for all
  5 encoders.
- `results/credibility/e3/{clinc150,banking77}.csv` (720 rows each; methods include raw, sinkhorn, sinkhorn+est,
  sinkhorn+oracle) and `results/review_v2/prior/prior.csv` (865 rows; calprior+{oracle,est,em}, sinkhorn+{…}, raw, with
  T) are present.
- Self-tests of `experiments.py` on synthetic data only (`experiments.py selftest`): BBSE and MLLS + BCTS recover a
  known shifted prior; BCTS recovers a known temperature and biases; the hash split is close to 50/50; the numpy OLS
  matches statsmodels.

## Dated notes (after the freeze)

**2026-12-05 (UTC), after the runs, before any verdict was computed: over-strict reproduction assert in `score_s6`.**
- `run d9` and `run s6` each ran once and completed (D9's recomputed accuracies equal `rows.csv` exactly).
- The first `score` (04:08 UTC, `results/review_v8/score_run.log`) wrote `d9/coefs.csv` and `d9/repro.csv`, then stopped
  in `score_s6` at `assert rep <= 1e-12` (rep = 1.1985e-09) before writing `verdicts.json`. No verdict was produced.
- Diagnosis: `rep` combined accuracy differences with the difference in the fitted temperature T against
  `results/review_v2/prior/prior.csv`. All 1,080 accuracy comparisons (480 against the E3 CSVs, 600 against review_v2)
  are exact (0.0). T differs by at most 1.2e-9 absolute, 8.1e-8 relative. T is the output of a bounded scalar optimiser
  (`metrics.fit_temperature`), so refitting it in a new process moves it within the optimiser's tolerance. A 1e-12
  absolute tolerance was wrong for a fitted continuous parameter. The bug is in the assert, not in the reproduction.
- Fix: `score_fix.py` loads `experiments.py` unchanged (so it still matches `FROZEN.sha256`), replaces only that block
  of `score_s6` (accuracies still exact at 1e-12; T with a relative tolerance of 1e-6; both diffs reported), and runs
  `score` again. Nothing was re-run. The rerun repeats the D9 scoring with the same bootstrap seed. `RESULTS.md` reports
  that it rewrote `d9/coefs.csv` and `d9/repro.csv` byte-identically (hashes from the first attempt are in
  `results/review_v8/score_attempt1_hashes.txt`).
- This note and `score_fix.py` are the only changes since the freeze.
