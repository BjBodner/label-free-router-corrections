# Can hubness corrections be fitted once per encoder? Part 2: findings

> **EXPLORATORY: not part of the pre-registration (`prereg-v1`).**
> - **Data:** validation only, via the rehearsal split (`hubharness/splits.py`, eval = a seeded half of each dataset's in-scope validation queries, OOS = CLINC150 validation OOS). No test embedding was read.
> - **No new study embeddings:** no paid API was called, no study embedding was computed, and nothing in `hubharness/` was edited. `gc_run.py` replaces the harness's model loader with one that raises, so a cache miss fails instead of embedding.
> - **One new corpus:** a 2,000-text generic corpus (GEN) was embedded locally for two open encoders. It is stored outside the study cache, in `~/.cache/hubness_global_correction/`.
> - **Thresholds:** every threshold in section 7 was written after seeing these numbers.
> - **Session:** 2026-12-01. Theory and literature are in [ANALYSIS.md](ANALYSIS.md).
> - **Sibling study:** cross-dataset bank transfer is measured in [../transfer/FINDINGS.md](../transfer/FINDINGS.md). Its numbers are cited here, not rerun.

## TL;DR: a "global" fit is not enough, but per-use-case needs are tiny and label-free

1. **Only the query mean is encoder-level, and it is the cheapest statistic to get in-domain anyway.**
   - With centring+IS, swapping the in-domain query mean for the mean of a *generic* corpus (BoolQ questions and chat prompts, no intent data) costs nothing: +2.26 points over raw vs +2.08 in-domain (2 encoders × 4 datasets, name_def, K_max).
   - Swapping the per-option inverted-softmax normaliser for the generic one instead leaves +0.93.
   - The sibling study finds the same for foreign *intent* banks: a foreign mean costs about +0.2, while a foreign IS bank costs −1.3 [T].
2. **A fully global correction recovers little.**
   - Fitted only on GEN, centring and centring+IS recover 17–18% of their in-domain gain with name_def options (about 30% with bare names, 7–15% with long definitions). Inverted softmax on GEN is below raw (−0.5).
   - On BANKING77, the most specialised domain, the global versions *hurt*: centring −2.3 points vs raw, centring+IS −2.2.
   - A bank pooled from the other intent datasets (LODO) does better: 68% (centring) and 85% (centring+IS) of the in-domain gain over 5 encoders. This is the sibling's "other 3" result [T]: neighbouring use cases transfer, generic text does not.
3. **Zero-traffic, option-set-only statistics do not work and should not be used.** All three were worse than raw on average:

   | Variant | Change vs raw (points) | Cells beating raw |
   |---|---:|---:|
   | Centring both sides on the option mean | −5.0 | 0/20 |
   | CSLS with the option set as its own reference | −4.9 | 2/20 |
   | A content-free ("N/A") prior | −2.8 | 0/8 |

   This matches the theory in ANALYSIS.md. Queries and options sit in different cones (the role-prefix gap), so the query-side statistic must come from *queries*. e5-large, whose `query:` / `passage:` prefixes give it the largest gap, loses 13 points.
4. **Per use case, about 100 unlabelled queries are enough for centring.** About 1,000 are needed for the per-option normaliser, and a neighbouring-domain bank bridges the gap.
   - Mean over 5 encoders × 4 datasets × 5 seeds, raw 72.9%:
     - Centring with 100 in-domain queries reaches 75.0%, against 75.1% with the full 5,000-query bank.
     - Centring+IS with only 100 queries is 73.1% (almost no gain).
     - Appending those 100 queries to a 2,000-query LODO bank gives 75.0%, and appending 1,000 gives 75.5%, which beats the 5,000-query in-domain bank.
   - Adding a global bank *hurts* the mean-only corrections at small n (dilution: centring LODO(2,000)+IN(100) 74.5 vs IN(100) 75.0).
5. **Online, a global warm start works once β is re-estimated from early traffic.**
   - EMA centring and option prior warm-started from GEN or LODO converge to the in-domain-warm accuracy within 1,000–2,000 queries.
   - Centring+IS warm-started from GEN never does (70.6% vs 73.4% over the last 4,000 of 8,000 queries), because `online.py` freezes β = c/σ at the warm-start bank.
   - Re-estimating β, label-free, from the first 300 stream queries closes the gap completely (73.39 vs 73.42).
6. **Imbalance flips the sign.** On MASSIVE (the only strongly imbalanced dataset) the global versions beat in-domain: GEN centring+IS +2.0 vs −1.6, and LODO +2.8 vs −1.7. The in-domain bank penalises genuine popularity [T]. A global bank removes geometric hubness without removing base rates, as ANALYSIS.md section 3 predicted.

**Answer to "global once, or per use case?"** Split it:

| Fit | What it covers | Data needed |
|---|---|---|
| Once per encoder (+ prompt) | The query mean as a fallback and warm start; β/σ as a starting value | Any query-style corpus, ideally one in the same genre |
| At deploy time | The option-set mean (recomputed whenever options change) | None |
| Per use case, from traffic, unlabelled | The query mean (from about 100 queries) and the per-option normaliser (about 1,000 queries; blend with the global bank until then) | Unlabelled traffic |

Per-use-case data cannot be skipped, because the per-option statistics are statistics *of the traffic*. But no labels are needed, and very little traffic suffices.

## 1. Setup

| | |
|---|---|
| Encoders | LODO pass: all 5 open encoders (bge-small, bge-large, e5-large, gte-large, modernbert). GEN pass: bge-small and modernbert only. GEN was embedded on a CPU saturated by the confirmatory run, and gte-large had not finished after 2 h. |
| Datasets | CLINC150, BANKING77, HWU64, MASSIVE-en; K_max; option texts name, name_def (primary), name_long. The planned K = 32 sweep was not run (CPU time). |
| Eval | Rehearsal eval half: 1,500 / 501 / 453 / 1,016 queries. CLINC150 adds 100 validation OOS queries to the batch. |
| Banks | **IN**: the study's frozen 5,000-query bank (seed 0). **LODO**: 1,667 rows from each of the other three datasets' frozen banks (seed 0). This is close to the sibling's "other 3", with a different seed. **GEN**: 1,000 BoolQ train questions + 1,000 non-toxic, non-jailbreak LMSYS toxic-chat prompts (≤ 24 words), seed 0. sha256 of `generic_corpus.json`: `407359a6…bdf79`. Embedded with each encoder's query prefix through the harness's own `embed()`. |
| Corrections | The frozen ones with frozen hyperparameters, plus exploratory variants: `optc_both` (centre both sides on μ_O), `csls_opt` (r(o) from the option set), `cf_prior` (prior from content-free queries "N/A", "", "[MASK]"), `sinkhorn_batch` (Sinkhorn over the decided batch, no bank), `whiten_optc` (whitening with options centred on their own mean), and the 2 × 2 swaps of the centring+IS mean and IS bank. |
| Code | `embed_generic.py`, `gc_run.py` (parts: diag, main, arrival, online), `gc_online_beta.py`, `analyse.py`. Outputs in `out/` (`*_gen` = GEN pass). |

The in-domain numbers reproduce `results/phase1_rehearsal/summary.csv` exactly (checked on bge-small CLINC150 name_def: raw, centring, IS and centring+IS).

## 2. Which statistics transfer: diagnostics (label-free)

Per encoder × dataset, name_def options (`out/diag_geometry*.csv`, `out/diag_option_stats*.csv`):

- **The encoder's common direction is large and shared.**
  - ‖μ_in‖ is 0.43–0.89: e5 and gte about 0.86, modernbert about 0.45.
  - cos(μ_in, μ_LODO) is 0.86–1.00 for the BGE, e5 and gte models, and 0.74–0.96 for modernbert.
  - cos(μ_in, μ_GEN) is 0.84–0.95 for bge-small and 0.68–0.87 for modernbert.
  - Most of the query mean is the anisotropy cone, as expected [ANALYSIS refs 1–3].
- **But the decision only sees the spread of μ·õ_j across options, and the shared part explains little of it.**
  - The share of that spread *not* explained by the global mean, std_j[(μ_in − μ_glob)·õ_j] / std_j[μ_in·õ_j], is 0.30–1.09 for LODO and 0.59–0.98 for GEN.
  - It is near 1 on BANKING77 for every encoder: the shared direction is almost constant across options, so it barely changes argmax.
  - Prediction P5 (this ratio predicts the centring loss) is **not supported**. Spearman 0.73 on the 8 GEN cells shrank to 0.11 over the 20 LODO cells.
- **Per-option statistics, in-domain vs global, Spearman over options (mean over cells):**

  | Bank | Option prior | IS normaliser | CSLS r(o) | Pick share |
  |---|---:|---:|---:|---:|
  | LODO | 0.69 | 0.59 | 0.47 | 0.33 |
  | GEN | 0.64 | 0.21 | −0.20 | 0.18 |

  With generic text, the IS normaliser and CSLS rank options almost unrelated to (CSLS: opposite to) the in-domain ranking. The tail and local-density statistics are traffic statistics.
- **σ (for β):** the generic bank gives a smaller score spread, σ_GEN/σ_IN = 0.88 on average (0.56 for modernbert on BANKING77), hence a sharper normaliser.

## 3. Static results at K_max, name_def

Gain over raw in accuracy points. R = Σ_cells gain(global) / Σ_cells gain(IN).

**GEN pass (bge-small, modernbert; 8 cells; raw 71.6%)** (`out/summary_recovery_Kmax_name_def_gen.csv`):

| Correction | IN gain | GEN gain | R (GEN) | GEN beats raw | LODO gain | R (LODO) |
|---|---:|---:|---:|---:|---:|---:|
| Centring | +2.04 | +0.37 | 0.18 | 5/8 | +0.92 | 0.45 |
| Whitening | +0.78 | +0.65 | 0.83 | 6/8 | +0.52 | 0.67 |
| Option prior | +0.85 | +0.19 | 0.22 | 5/8 | +0.25 | 0.30 |
| CSLS | −0.88 | −0.39 | n/a | 1/8 | −0.09 | n/a |
| Inverted softmax | +1.26 | −0.49 | −0.39 | 2/8 | +0.68 | 0.54 |
| Sinkhorn | +1.55 | +0.99 | 0.64 | 6/8 | +0.69 | 0.44 |
| Centring+IS | +2.08 | +0.35 | 0.17 | 5/8 | +1.46 | 0.70 |

Paired bootstrap (2,000 resamples of queries, per cell): centring+IS[GEN] − centring+IS[IN] has its 95% interval below 0 in 5/8 cells and above 0 in 2/8 (both MASSIVE).

Option text matters: with bare names, R(GEN) is 0.30 for centring and 0.31 for centring+IS; with long definitions it is 0.15 and 0.07 (`out/summary_recovery_Kmax_*_gen.csv`).

**Centring+IS swap (GEN pass, name_def):**

| Mean from \ IS bank from | GEN | LODO | IN |
|---|---:|---:|---:|
| GEN | +0.35 | +1.48 | **+2.26** |
| LODO | +0.53 | +1.46 | +2.17 |
| IN | +0.93 | +1.85 | +2.08 |

Reading by column: the IS bank decides the gain, and the mean source barely matters. This is the encoder-level vs traffic-level split, now with a truly generic corpus.

**Per dataset (GEN pass, name_def):**

| Correction | BANKING77 | CLINC150 | HWU64 | MASSIVE |
|---|---:|---:|---:|---:|
| Centring IN / GEN | +2.5 / −2.3 | +3.3 / +2.0 | +1.1 / −0.4 | +1.2 / **+2.3** |
| Centring+IS IN / GEN | +2.2 / −2.2 | +4.7 / +1.9 | +3.0 / −0.3 | −1.6 / **+2.0** |
| Sinkhorn IN / GEN | +2.9 / +1.2 | +5.1 / +3.1 | +2.4 / −0.2 | −4.2 / −0.1 |

Hub concentration follows accuracy. On CLINC150 (busiest_ratio), centring[GEN] stays at the raw level (2.60 vs 2.60; IN 2.25). On MASSIVE (max_vs_true), GEN lowers it below both raw and IN (2.15 vs raw 2.66 and IN 2.81). CLINC150 OOS AUROC: raw 0.935, centring IN 0.940, GEN 0.935.

**LODO pass (5 encoders; 20 cells; raw 72.9%)** (`out/summary_recovery_Kmax_name_def.csv`). Centring +2.18 IN vs +1.48 LODO (R 0.68); centring+IS +2.18 vs +1.86 (R 0.85, of which MASSIVE contributes +2.8 vs −1.7); option prior R 1.03; IS R 0.99; Sinkhorn R 0.66. For the full cross-dataset picture, including why MASSIVE inflates these ratios, see [T] section 3.

**Zero-traffic variants (LODO pass, 20 cells unless noted):**

| Variant | Uses | Gain vs raw | Cells beating raw | Note |
|---|---|---:|---:|---|
| `optc_both` | option texts only | −4.98 | 0/20 | e5-large −13.1 |
| `csls_opt` | option texts only | −4.86 | 2/20 | |
| `cf_prior` (GEN pass) | encoder + 3 content-free strings | −2.84 | 0/8 | Calibrate-before-use does not carry over to embeddings |
| `centring[GEN]` (hybrid: global mean + option-set mean) | generic corpus + option texts | +0.37 | 5/8 | the "global + option-set" hybrid |
| `centring[LODO]` | neighbouring intent banks + option texts | +1.48 | 14/20 | |
| `sinkhorn_batch` (transductive) | the decided batch itself | +1.86 | 15/20 | −4.1 on MASSIVE; needs balanced batches of hundreds; CLINC OOS AUROC 0.932 vs raw 0.944 |

Batch Sinkhorn needs no history, but it is not zero-traffic. It uses the deploy-time traffic of the batch being decided, and it only works when that batch is large and roughly balanced across intents.

## 4. Traffic as it arrives (static, name_def, K_max)

The bank is n in-domain queries alone, or appended to a fixed global bank of n0 rows. Mean accuracy (%) over encoders × datasets × 5 seeds. In-domain draws come from the frozen 5,000 bank, because the full training pools are not cached for every encoder. These are rehearsal numbers and **not** results for the pre-registered H7a pool curve, which runs on test data.

**LODO pass (5 encoders; raw 72.93; full IN bank: centring 75.11, centring+IS 75.11, IS 74.12, prior 73.65)** (`out/summary_arrival.csv`):

| Correction | Global only (n = 0) | IN, n = 100 | IN, n = 300 | IN, n = 1,000 | IN, n = 3,000 | LODO(2,000)+IN, n = 100 | n = 300 | n = 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Centring | 74.4 | **75.0** | 75.1 | 75.1 | 75.1 | 74.5 | 74.7 | 75.0 |
| Option prior | 73.7 | 73.6 | 73.6 | 73.6 | 73.6 | 73.8 | 73.9 | 74.0 |
| Inverted softmax | 74.0 | 72.2 | 73.4 | 73.7 | 74.1 | **74.2** | 74.4 | 74.4 |
| Centring+IS | 74.7 | 73.1 | 74.4 | 74.7 | 75.0 | **75.0** | 75.3 | **75.5** |

**GEN pass (2 encoders; raw 71.6; full IN: centring 73.6, centring+IS 73.7)** (`out/summary_arrival_gen.csv`):

- Centring: GEN alone 72.0; IN(100) 73.5; GEN(2,000)+IN(100) 72.1, so mixing dilutes the mean.
- Centring+IS: GEN 71.9; IN(100) 71.6; GEN(2,000)+IN(100) 72.4 and +IN(300) 73.0, against IN(300) 72.8 and IN(1,000) 73.3.

Reading:

- **Mean-type corrections** (centring, option prior) need about 100 in-domain queries and should *not* be mixed with a global bank once those exist.
- **Per-option normalisers** (IS, centring+IS) are noisy below about 300–1,000 in-domain queries, where they can fall below raw. A global bank stabilises them, a neighbouring-domain bank more than a generic one.

## 5. Online EMA with a global warm start (stationary stream, 8,000 queries, W = 1,000)

`out/summary_online*.csv`, `out/online_beta_gen.csv`, mean over encoders × datasets × 3 seeds.

| Method | Warm start | 1st 1,000 | Last 1,000 | Note |
|---|---|---:|---:|---|
| Centring | GEN / IN | 72.9 / 73.6 | 73.9 / 73.9 | Converged by about 2,000 queries |
| Option prior | GEN / IN | 72.3 / 72.5 | 72.6 / 72.6 | |
| Inverted softmax | GEN / IN | 71.8 / 72.3 | 72.3 / 72.8 | β frozen at warm start |
| Centring+IS | GEN / IN | 71.7 / 73.2 | **70.7** / 73.4 | β frozen at warm start; never recovers (MASSIVE 56.9 vs 63.0) |
| Centring+IS, β re-estimated from the first 300 stream queries | GEN | — | 73.39 (last 4,000) | vs 73.42 with in-domain β |
| Inverted softmax, β re-estimated | GEN | — | 72.62 (last 4,000) | vs 72.62 with in-domain β |

LODO warm starts (5 encoders) behave the same way, with a smaller centring+IS gap: 74.4 vs 74.9.

## 6. Predictions from ANALYSIS.md, checked

| | Prediction | Outcome |
|---|---|---|
| P1 | Hybrid (global mean + option-set mean) recovers ≥ 60% of the centring gain | **Not supported** for GEN (R 0.18, 2 encoders). Borderline for LODO (R 0.68, but only 9/20 cells within 0.5 points). |
| P2 | Option prior and whitening transfer as well as centring | **Mixed.** Whitening R 0.83 (GEN) of a small gain; option prior R 0.22. |
| P3 | Tail- and balance-based corrections transfer worst | **Partly.** CSLS and IS are worst on GEN (IS below raw). Sinkhorn[GEN] keeps R 0.64, mostly from CLINC150 and BANKING77. |
| P4 | LODO transfers better than GEN | **Supported** for centring, prior, IS and centring+IS. |
| P5 | The offset-spread ratio predicts the loss | **Not supported** (ρ 0.11 over 20 cells). |
| P6 | Global ≥ in-domain on imbalanced data | **Supported** on MASSIVE (consistent with [T] section 6). HWU64 behaves like the balanced sets. |
| P7 | Online with a global warm start converges | **Supported** for centring and prior. **Fails** for IS and centring+IS until β is re-estimated from traffic. |

## 7. Practical deployment recipe

| Stage | When | Fit | Data needed | Notes |
|---|---|---|---|---|
| 0. Once per encoder (+ prompt) | Offline | μ_glob (and σ_glob as a starting value) from a query-style corpus embedded **with the query prefix**. Prefer a same-genre bank, e.g. pooled past traffic of *other* deployments (LODO); generic web or chat text is a weak substitute. | 2,000–5,000 unlabelled queries | Never take a query-side statistic from option texts (−5 points). |
| 1. Deploy day (zero traffic) | When the option set is fixed or changes | μ_O from the option texts. Day-0 scoring: centring+IS with μ_glob and the global bank, **only** if that bank is same-genre. With only generic text, raw or centring[GEN] is about as good (+0.4 on average, can hurt specialised domains). | Option texts | If decisions are made in large, balanced batches, batch Sinkhorn is an option (+1.9 on average) but fails on skewed traffic. |
| 2. First ~100 queries | | Replace μ_glob with the in-domain query mean (centring reaches about 95% of its full gain). Do not mix the global bank into the mean. | 100 unlabelled queries | |
| 3. 300–1,000 queries | | Turn on the per-option normaliser (IS / centring+IS) on global bank ∪ in-domain queries. Re-estimate β from the in-domain queries. Drop the global rows once about 1,000–3,000 in-domain queries exist. | 300–1,000 unlabelled queries | LODO(2,000)+IN(1,000) matched or beat the 5,000 in-domain bank. |
| 4. Steady state | Ongoing | EMA updates (W = 1,000) with β re-estimated after warm start. Before trusting per-option corrections, check class imbalance or the pick-KL descriptor [T]. On skewed traffic, in-domain per-option corrections penalise real popularity (MASSIVE). | Stream | |

## 8. Draft pre-registerable hypotheses for a follow-up

These must be tested on data not used here: the test split under a new pre-registration, ideally plus new intent datasets. GEN must be frozen by hash and embedded for all encoders before any test data is touched.

- **HG1 (the query mean is encoder-level; the per-option normaliser is not).**
  - Setup: centring+IS at K_max, name_def.
  - Test (a): using μ from the frozen generic corpus with the in-domain IS bank gives accuracy ≥ in-domain − 0.5 points on ≥ 3 of 4 datasets.
  - Test (b): using the in-domain μ with the generic IS bank loses ≥ 1 point vs in-domain on ≥ 3 of 4 datasets.
  - Supported if (a) and (b) both hold for a majority of open encoders.
- **HG2 (a fully global correction is weak).**
  - Setup: generic-corpus-only centring+IS.
  - Supported if it recovers < 50% of the in-domain gain (pooled ratio over datasets) for a majority of open encoders.
  - Primary analysis on datasets with validation max/mean class share < 2; MASSIVE-type imbalanced sets are reported separately.
- **HG3 (global bank as a small-n stabiliser).**
  - Comparison at n = 100 and n = 300 in-domain unlabelled queries: centring+IS with bank = frozen global bank ∪ the n queries vs the n queries alone.
  - Supported if the global ∪ in-domain bank beats the n queries alone by ≥ 0.5 points (mean over 5 seeded draws) on ≥ 3 of 4 datasets for a majority of open encoders.
  - Companion: for centring, the n = 100 in-domain bank alone is ≥ the global ∪ in-domain bank (dilution).
- **HG4 (β must come from traffic).**
  - Online centring+IS (W = 1,000) warm-started from the generic bank, stationary stream.
  - Supported if re-estimating β from the first 300 stream queries comes within 0.3 points of the in-domain-warm online accuracy over the last half of the stream, while frozen β trails it by ≥ 1 point, on ≥ 3 of 4 datasets for a majority of open encoders.

The pre-registered H7a already covers the in-domain pool curve (100–10,000), so a "100 queries suffice" hypothesis is not proposed separately.

## 9. Caveats

- **Coverage:** GEN covers 2 of 5 encoders, only 2,000 texts, from just two sources (BoolQ questions, chat prompts). A larger or more query-like corpus (e.g. search logs) might recover more. The 2-encoder numbers are the shakiest in this note.
- **Sample size:**
  - Rehearsal eval halves are small (453–1,500 queries), and BANKING77 and HWU64 intervals are about ±1.5 points.
  - The bootstrap resamples queries, not encoders.
  - The 4 datasets are not independent draws of "use cases".
- **Scope:** K_max only (the K = 32 sweep was dropped for CPU time). Stationary streams only for the online part.
- **Overlap:** LODO overlaps the sibling's "other 3" bank (different seed). The cross-dataset conclusions are theirs [T]; LODO is used here only as the "same-genre global bank" in the hybrid, arrival and online experiments.
- **Arrival draws:** in-domain draws are subsamples of the frozen 5,000 bank, not the full training pool.
- **After the fact:** the exploratory variants and all thresholds were chosen in this session.

[T] = sibling study, `research_notes/transfer/FINDINGS.md` (2026-12-01).

## 10. Reproduce

```powershell
cd C:\Users\user\OneDrive\Papers\hubness\research_notes\global_correction
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe embed_generic.py bge-small,modernbert
```

```powershell
$env:GC_NO_GEN = "1"; C:\Users\user\.venvs\hubness\Scripts\python.exe gc_run.py diag main arrival online; Remove-Item Env:GC_NO_GEN
```

```powershell
$env:GC_ENCODERS = "bge-small,modernbert"; $env:GC_TAG = "_gen"; C:\Users\user\.venvs\hubness\Scripts\python.exe gc_run.py diag main arrival online; Remove-Item Env:GC_ENCODERS, Env:GC_TAG
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe gc_online_beta.py
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe analyse.py; C:\Users\user\.venvs\hubness\Scripts\python.exe analyse.py _gen
```

Under the CPU load of 2026-12-01, the LODO pass took about 85 minutes, the GEN pass about 55 minutes, and the generic-corpus embedding about 30 minutes per small encoder.
