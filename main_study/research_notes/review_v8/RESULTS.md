# review_v8 results: split-half headroom regression (D9) and standard prior estimators under skew (S6)

EXPLORATORY, post hoc with respect to `prereg-v1`. Design: `DESIGN.md`. Every value is in `results/review_v8/`
(`verdicts.json`, CSVs; sha256 in `results/review_v8/PROVENANCE.md`).

## Freeze and run record

- **Hashes frozen before any run** (`FROZEN.sha256`, written 2026-12-05T03:30:27Z; no commit, as instructed):
  - `DESIGN.md` `6555d77c40e24f18c39639ca0e5912dc996a1c63d2d0a469b1de3a2f2a08add3`
  - `experiments.py` `21defd9d91c054b0cda6e5192ef0939db6f32e1d5e848d9a5f13729c6cfa0366`
- **The files did not change before the runs.** Each run command began with `sha256sum -c` against `FROZEN.sha256`, and
  both files were OK at 03:30:34Z for D9 and for S6. `score` checked them again at 04:08:02Z (OK) and again before the
  fixed scoring at 04:10Z: `experiments.py` OK; `DESIGN.md` had changed by then, because the dated note was added after
  the runs.
- **Changes since the freeze:** `experiments.py` none (it still hashes to 21defd9d…). `DESIGN.md` has one dated note
  added after the runs, its only change (current hash `baed81b7…`). `score_fix.py` is new (`fb081ebe…`). Before the
  freeze there were only `preflight.py` (shapes only) and synthetic self-tests, plus a dry run of the scoring code on
  fabricated data in a scratch folder.
- **Runs, once each, cached data only, no API calls, no GPU, $0:** `run d9` from 03:30:34 to 03:39:50Z (9 min 16 s);
  `run s6` in parallel, from 03:30:34 to 04:07:58Z (37 min 24 s). Logs: `results/review_v8/{d9,s6,score}_run.log`.
- **Scoring:** the first `score` (04:08:02Z, 1 min 14 s) stopped at an over-strict reproduction assert in `score_s6`,
  before writing any verdict. It is documented in `DESIGN.md` "Dated notes". The fixed scoring (`score_fix.py`,
  04:10:01–04:11:15Z) produced every verdict. It rewrote `d9/coefs.csv` and `d9/repro.csv` byte-identically, so the
  D9 bootstrap is deterministic. The only change to `s6/runs.csv` is the new `gain_pts` column (by design). The
  first attempt's hashes are in `results/review_v8/score_attempt1_hashes.txt`.
- **Reproduction checks:**
  - D9: all 25,200 recomputed per-subset accuracies equal `results/phase1/rows.csv` exactly (max abs diff 0.0). The
    same-half regression reproduces `research_notes/api_unsat/headroom_vs_k.csv` (max diff 4.9e-5, within the file's
    4-dp rounding) and statsmodels (4.9e-15).
  - S6: all 1,080 accuracy comparisons are exact (0.0): 480 against `results/credibility/e3/*.csv` (raw, uniform
    Sinkhorn, Sinkhorn + centring-picks, Sinkhorn + true prior) and 600 against `results/review_v2/prior/prior.csv`
    (raw, Sinkhorn and the calibrated log-prior with centring-picks and the true prior). The fitted temperature T
    matches to 1.2e-9 absolute (8.1e-8 relative). Estimator (a) therefore reproduces the paper's values.

## Verdicts

| ID | Prediction (short) | Result | Verdict |
|---|---|---|---|
| D9-1 | split-half log2 K coefficient ≤ 0 in ≥ 9/12 cells | 8/12 (cross-fit) | **not supported** |
| D9-2 | its 95% CI upper bound < +0.25 points per doubling in ≥ 9/12 | 9/12 | **supported** |
| D9-3 | raw-error coefficient's 95% CI above 0 in ≥ 9/12 | 12/12 | **supported** |
| S6-1 | TV(MLLS + BCTS) < TV(centring-picks) in ≥ 6/8 dataset × s cells | 7/8 | **supported** |
| S6-2 | TV(BBSE) < TV(centring-picks) in ≥ 6/8 | 1/8 | **not supported** |
| S6-3 | at s ∈ {1, 1.5}, Sinkhorn + MLLS keeps ≥ 50% of true-prior Sinkhorn's gain in ≥ 3/4 | 2/4 (keep 0.17, 0.64, 0.42, 0.76) | **not supported** |
| S6-4 | at s = 0, Sinkhorn + MLLS within 1.0 point of uniform Sinkhorn on both datasets | −3.70 (CLINC150), −4.34 (BANKING77) | **not supported** |

**D9 primary estimator (pre-run deviation, see `DESIGN.md`).** The verdicts use `crossfit`: the mean of the two
direction-specific estimates (x on half A with y on half B, and the reverse). The setup's literal wording, which
averages each unit's x and y over the two directions (`avg_unit`), gives back the full-subset raw error and gain. The
algebra in `DESIGN.md` showed this before the run, and the data confirm it: `avg_unit` is within 0.013 of `same_half` in
every cell. So it does not remove the shared noise. Under `avg_unit` all three D9 predictions would be supported
(12/12, 12/12, 12/12), as they are under `same_half`.

## D9. Split-half headroom regression

Per correction × dataset (12 cells): OLS gain ~ raw error + log2 K + encoder fixed effects. 600 units per cell for
CLINC150 and BANKING77, 450 for HWU64 and MASSIVE. Each half has 51–1,332 queries; the mean share in half A is 0.507.
Sinkhorn decides each subset's batch jointly (in-scope plus CLINC150's 1,000 OOS queries, as frozen): it was run once
on the full batch, and only its scoring was split into halves. Intervals: 2,000-rep cluster bootstrap, resampling the
30 subset indices within each encoder; percentile 95%.

log2 K coefficient, points per doubling of K: estimate [95% CI].

| correction | dataset | cross-fit (primary) | same-half (original) | dir A→B | dir B→A |
|---|---|---|---|---|---|
| centring | BANKING77 | −0.27 [−0.54, 0.00] | −0.54 [−0.84, −0.26] | −0.16 | −0.38 |
| centring | CLINC150 | −0.21 [−0.38, −0.04] | −0.39 [−0.57, −0.20] | −0.28 | −0.15 |
| centring | HWU64 | **+0.09** [−0.31, **+0.42**] | −0.43 [−0.83, −0.09] | +0.10 | +0.08 |
| centring | MASSIVE | −0.19 [−0.50, +0.10] | −0.22 [−0.53, +0.07] | −0.28 | −0.10 |
| cIS | BANKING77 | −0.22 [−0.52, +0.06] | −0.56 [−0.88, −0.26] | +0.03 | −0.47 |
| cIS | CLINC150 | −0.22 [−0.41, −0.02] | −0.46 [−0.65, −0.27] | −0.38 | −0.07 |
| cIS | HWU64 | −0.42 [−0.87, −0.02] | −0.97 [−1.42, −0.57] | −0.17 | −0.66 |
| cIS | MASSIVE | −2.21 [−2.74, −1.73] | −2.24 [−2.78, −1.76] | −2.49 | −1.92 |
| Sinkhorn | BANKING77 | **+0.03** [−0.26, **+0.32**] | −0.28 [−0.59, +0.01] | +0.27 | −0.20 |
| Sinkhorn | CLINC150 | **+0.00** [−0.17, +0.18] | −0.20 [−0.38, −0.01] | −0.05 | +0.06 |
| Sinkhorn | HWU64 | **+0.10** [−0.36, **+0.50**] | −0.42 [−0.89, −0.03] | +0.27 | −0.07 |
| Sinkhorn | MASSIVE | −1.99 [−2.44, −1.56] | −2.01 [−2.45, −1.58] | −2.23 | −1.75 |

Raw-error coefficient, points of gain per point of raw error: cross-fit 0.08–0.23, with every CI above 0 (lowest lower
bound 0.055, centring × BANKING77). Same-half: 0.09–0.31, all CIs above 0. Every cell is in `d9/coefs.csv`.

Counts per estimator (D9-1 / D9-2 / D9-3, out of 12): cross-fit 8 / 9 / 12; same-half 12 / 12 / 12; A→B 8 / 7 / 12;
B→A 10 / 9 / 12; `avg_unit` 12 / 12 / 12.

**Reading.**
- Removing the shared noise moves every log2 K coefficient up, by 0.02 to 0.55 points per doubling. Four cells are now
  slightly positive (+0.00 to +0.10). Three of them are Sinkhorn, and the CIs of all four include 0.
- The upper bounds stay below +0.25 in 9/12 cells. The three exceptions are centring × HWU64 (+0.42), Sinkhorn ×
  BANKING77 (+0.32) and Sinkhorn × HWU64 (+0.50).
- So the split-half data no longer show a negative K slope at matched error. They are consistent with a flat one. In
  three cells they cannot rule out growth of up to about 0.3–0.5 points per doubling of K.
- Raw error stays a strong, positive predictor everywhere.
- As stated in `DESIGN.md`, half-sample raw error is a noisier regressor. That attenuates its coefficient (cross-fit
  values are 0.67–0.98× same-half, mean 0.78) and pushes part of the headroom effect onto log2 K, so the split-half log2 K
  estimates are biased upward. Neither the same-half nor the split-half estimate is unbiased: the truth is probably
  between them.

## S6. Standard prior estimators under skew

E3 grid exactly (2 datasets × 4 s × 3 seeds × 5 open encoders; bank 2,000; 4,500 / 3,080 scored queries). Each cell
is the mean over 15 encoder × seed draws. Raw accuracy per cell: CLINC150 79.6–88.0, BANKING77 70.2–75.9.

**Total variation TV(π̂, π)** (lower is better):

| dataset | s | centring-picks | BBSE | MLLS + BCTS |
|---|---|---|---|---|
| CLINC150 | 0 | **0.135** | 0.348 | 0.142 |
| CLINC150 | 0.5 | 0.158 | 0.355 | **0.146** |
| CLINC150 | 1 | 0.183 | 0.355 | **0.135** |
| CLINC150 | 1.5 | 0.181 | 0.312 | **0.078** |
| BANKING77 | 0 | 0.141 | 0.264 | **0.124** |
| BANKING77 | 0.5 | 0.169 | 0.320 | **0.127** |
| BANKING77 | 1 | 0.192 | 0.343 | **0.108** |
| BANKING77 | 1.5 | 0.369 | **0.365** | 0.104 |

Per encoder, MLLS + BCTS has a lower TV than centring-picks in 35/40 dataset × s × encoder cells. All 5 exceptions are
CLINC150 at s = 0. BBSE has a lower TV in 7/40.

**Accuracy gain over raw (points) and keep share** (gain with π̂ ÷ gain with the true π, same method; "–" where the
true-prior gain is 0):

| dataset | s | Sinkhorn uniform | Sinkhorn + true π | + centring-picks | + BBSE | + MLLS | cal. log-prior + true π | + centring-picks | + BBSE | + MLLS |
|---|---|---|---|---|---|---|---|---|---|---|
| CLINC150 | 0 | +4.18 | +4.18 | −0.77 | −19.50 | +0.47 (0.11) | 0.00 | −1.52 | −15.05 | −0.58 (–) |
| CLINC150 | 0.5 | +0.95 | +5.30 | −0.26 | −18.77 | +0.63 (0.12) | +1.58 | −0.78 | −13.20 | +0.49 (0.31) |
| CLINC150 | 1 | −19.43 | +4.65 | +3.40 (0.73) | −16.70 | +0.77 (**0.17**) | +6.45 | +3.79 (0.59) | −11.73 | +4.37 (0.68) |
| CLINC150 | 1.5 | −49.85 | +4.22 | +2.34 (0.55) | −16.52 | +2.70 (**0.64**) | +6.04 | +4.16 (0.69) | −12.60 | +4.23 (0.70) |
| BANKING77 | 0 | +3.58 | +3.58 | −2.36 | −14.52 | −0.75 (−0.21) | 0.00 | −2.25 | −5.41 | −1.01 (–) |
| BANKING77 | 0.5 | +0.52 | +4.25 | −0.96 | −17.56 | 0.00 (0.00) | +2.12 | −0.96 | −5.20 | +0.84 (0.39) |
| BANKING77 | 1 | −18.78 | +5.26 | +1.79 (0.34) | −15.61 | +2.22 (**0.42**) | +6.12 | +0.90 (0.15) | −1.97 | +4.73 (0.77) |
| BANKING77 | 1.5 | −32.58 | +15.99 | +1.63 (0.10) | −9.54 | +12.15 (**0.76**) | +17.45 | +7.03 (0.40) | +11.16 (0.64) | +12.94 (0.74) |

Keep shares of Sinkhorn + MLLS per encoder at s ≥ 1 (`s6/per_encoder.csv`):
- BANKING77, s = 1: 0.35–0.50. BANKING77, s = 1.5: 0.69–0.83.
- CLINC150, s = 1: −13.4 to 0.42. The −13.4 is e5-large, whose true-prior gain is near 0. CLINC150, s = 1.5: 0.14–0.80.

At s = 0, Sinkhorn + MLLS falls below uniform Sinkhorn for every encoder, by 2.9–5.6 points.

**Fit diagnostics.**
- EM converged in every draw, in 13–182 iterations.
- BCTS converged everywhere. Its inverse temperature was 33–211; the plain calibration T was 0.0064–0.036.
- BBSE clipped 1–51 negative entries per draw (CLINC150 mean 21, BANKING77 mean 11).

**Reading.**
- The standard EM estimator with bias-corrected calibration is a better prior estimator than centring's picks. Its TV
  is lower in 7/8 cells and falls as skew grows (to 0.08–0.10 at s = 1.5).
- A better TV does not carry over to Sinkhorn.
  - At s = 1 Sinkhorn + MLLS keeps less of the true-prior gain than Sinkhorn + centring-picks on CLINC150 (0.17 vs
    0.73), and only slightly more on BANKING77 (0.42 vs 0.34).
  - It clearly helps only at s = 1.5 (0.64 and 0.76).
  - At s = 0 and 0.5 it gives up almost all of uniform Sinkhorn's balanced-traffic gain (−3.7 and −4.3 points against
    uniform at s = 0).
  - So the weak label-free result is not only an artefact of a weak estimator. Even a TV of about 0.12–0.14 on 150 or
    77 options is enough to cancel most of Sinkhorn's gain when traffic is near-balanced.
- With the calibrated log-prior control, MLLS does better than with Sinkhorn: it keeps 0.68–0.77 at s ≥ 1, more than
  centring-picks in all 4 cells.
- BBSE, applied as specified (unregularised least squares on a 150 × 150 or 77 × 77 confusion matrix estimated from
  3,000 or 1,003 validation queries, i.e. 4–20 per class), is the worst estimator everywhere (TV 0.26–0.37). Plugged
  in, it costs 10–20 points. This is the well-known instability of inverting a sparse, noisy confusion matrix, so the
  result says nothing about a regularised BBSE.

## Deviations and notes

1. **D9 estimator (pre-run, design-level).** As stated in `DESIGN.md` before the freeze, the setup's literal
   averaged-unit cross-fit reproduces the full-sample (shared-noise) quantities. The verdicts use the mean of the two
   direction estimates. Both are reported; under the literal version all three D9 predictions are supported.
2. **D9 K set.** CLINC150's K = 75 subsets exist in `subsets/` but were never scored in Phase 1 or used by the source
   regression, so they are excluded, as in the source.
3. **S6 scoring assert (post-run bug, dated note).** The reproduction assert compared the fitted temperature with a
   1e-12 absolute tolerance. It failed at 1.2e-9 before any verdict was written. Fixed in `score_fix.py` (relative
   1e-6 on T; accuracies still exact). Both scoring attempts are logged. No analysis was re-run.
4. **S6 implementation choices fixed in advance:**
   - π_s is the empirical validation label distribution, used for BBSE's weights and as EM's source prior and start.
   - BBSE uses the joint-confusion weight form with `lstsq` and no regularisation.
   - π̂ is floored at 1e-12 (only BBSE's clipped zeros are affected). TV uses the unfloored π̂.
