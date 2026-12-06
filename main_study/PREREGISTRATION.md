# Pre-registration: Hub Options in Large-Option Decision Models

Status: **FROZEN 2026-12-01** (git tag `prereg-v1`; file hashes in `prereg/FROZEN.sha256`). The freeze is the git commit tagged `prereg-v1`. After it,
this file, `prereg/ksubsets/*.json`, `definitions/*.json`, `configs/phase1.yaml`, `configs/phase3.yaml`,
`hubharness/corrections.py` hyperparameters, `hubharness/online.py` constants, `scripts/analyse.py`, `scripts/phase2_harm.py` and `scripts/phase3.py` change only through a
dated amendment at the bottom of this file, which says why the change was needed and whether
it came before or after seeing Phase 1 results.

Source proposal: `Hub Options in Large-Option Decision Models — Research Proposal.pdf` (Nov 19, 2026).

## 1. Hypotheses (copied from the proposal, with the tests made operational)

| ID | Hypothesis | Operational test | Supported if |
|---|---|---|---|
| H1 | Hub concentration and its accuracy cost increase with K. | Per dataset (name_def options, each open encoder): gap(K) = acc(best correction at K_max) − acc(raw), evaluated at K ∈ {8, 16, 32, 64, K_max} (64 only where K_max > 64: HWU64 and MASSIVE run 8, 16, 32, K_max), means over the 30 frozen subsets. | gap is non-decreasing in K (allowing a 0.3-point tolerance between adjacent K) **and** gap(K_max) > gap(8), on ≥ 3 of 4 datasets for the majority of open encoders. Also report the slope of accuracy against log K. |
| H2 | Definitions reduce hub concentration but do not remove it. | busiest_ratio at K_max for name vs name_def vs name_long. | Per encoder: concentration(name_def) < concentration(name) on ≥ 3 of 4 datasets **and** concentration(name_def) ≥ 1.5 at K_max on ≥ 3 of 4 datasets (concentration = busiest_ratio or max_vs_true, section 4). Supported if a majority of the 5 open encoders pass. |
| H3 | Larger encoders are not immune. | BGE-small (33M) vs BGE-large (335M), same family. | busiest_ratio(bge-large) ≥ busiest_ratio(bge-small) − 0.1 at K_max on ≥ 3 of 4 datasets (name_def). |
| H4 | Hub-attracted errors are as confident as correct answers. | Temperature-scaled max-probability (T fitted on labelled validation) of errors whose predicted option is in the top-10 busiest options vs correct answers. Raw scores, K_max, name_def, each (dataset, open encoder) cell (`scripts/phase2_harm.py`). | In a cell: ≥ 20 hub errors, median confidence ratio (hub errors ÷ correct) ≥ 0.9, **and** AUROC(correct vs hub errors) ≤ 0.65 (point estimate; bootstrap 95% CI reported). Supported if a majority of the 20 cells pass. |
| H5 | Hubs absorb a disproportionate share of OOS queries, lowering OOS AUROC. | CLINC150, name_def, K_max: share of OOS test queries argmax-ed onto the top-10 busiest in-scope options (raw); OOS AUROC gain of each correction over raw, stratified paired bootstrap (in-scope and OOS resampled separately). | Per open encoder: oos_absorbed 95% CI lower bound > 10/150 (6.7%), **and** at least one correction raises OOS AUROC with a two-sided bootstrap p-value, Holm-adjusted across the 7 corrections, < 0.05. Supported if a majority of open encoders pass. |
| H6 | No single correction wins on accuracy, concentration and OOS together; a combined correction is on or near the best trade-off. | Rank the 8 grid corrections (raw included) on accuracy (max), busiest_ratio (min) and OOS AUROC (max): CLINC150, name_def, K_max, per open encoder. | Per encoder: no correction is best on all three, **and** centring+inverted-softmax is within 0.5 points of the best accuracy and on the Pareto front (not dominated on all three). Supported if a majority of open encoders pass. |
| H7a | ~1,000 unlabelled past queries recover ≥ 80% of the full-pool gain. | Banks of 100, 300, 1,000, 3,000 and 10,000 training utterances, capped at the training pool (BANKING77 9,000; HWU64 8,048), 5 seeded draws per size below the cap; K_max, name_def; gain = acc − raw, mean over draws (`scripts/phase3.py pool`). | Per open encoder: the same correction has max gain over pools ≤ 1,000 ≥ 0.8 × its gain at the largest pool (which must be > 0) on ≥ 3 of 4 datasets. The "full pool" in the hypothesis means this largest pool: 10,000 of 15,250 (CLINC150) and 10,000 of 11,514 (MASSIVE). Sinkhorn is transductive (section 4), so its curve is reported but it cannot satisfy H7a. Supported if a majority of open encoders pass. This is the Phase 3 gate. |
| H7b | An EMA version tracks a drifting query mix. | Online option prior, inverted softmax, centring and centring+IS (`hubharness/online.py`): state warm-started from the static bank, updated after each decision with window W = 1,000. Streams of 8,000 queries sampled with replacement from the test queries, 5 seeds: stationary (uniform) and drift (4 segments; in segment j a seeded random quarter of the options has weight 5, so 62.5% of the segment instead of 25%) (`scripts/phase3.py online`). Caveat: streams are sampled with replacement, so a query can recur within the EMA window (about once per window on HWU64). | Per open encoder: on the drift stream, the same correction's EMA accuracy is ≥ its static-bank accuracy − 0.5 points **and** > raw, on ≥ 3 of 4 datasets. Supported if a majority of open encoders pass. |
| H8 | Closed embedding APIs behave like open encoders. | H1 test on Arm A encoders. | The H1 per-encoder rule holds for every one of the 3 Arm A encoders. |
| H9 | Closed decision models show output-level concentration. | Arm B design (proposal p. 8), option order shuffled per query. | busiest_ratio ≥ 1.5 at K = 150, and a score-only correction reduces it with CI excluding 0. |

## 2. Primary and secondary metrics

Primary: accuracy at K_max; slope of accuracy against log K.
Secondary: busiest_ratio (busiest option's picks ÷ n/K), busiest_picks vs its true count,
top-10 error share (errors whose prediction is among the 10 most-picked options; even share = 10/K),
skewness of pick counts, OOS AUROC (in-scope positive, confidence = max corrected score),
OOS absorbed by the top-10 hubs, ECE (15 bins) after temperature scaling fitted on the
labelled validation split, and hub-error vs correct confidence (H4).

## 3. Statistics

- Paired comparisons on identical queries: exact McNemar for accuracy at K_max; paired bootstrap
  95% intervals (1,000 resamples, seed 20261130) for every other metric.
- K < K_max: mean over the 30 frozen random subsets per K (`prereg/ksubsets/`), master seed 20261130.
- Holm correction across the corrections compared against raw, per dataset × encoder × option text.
- Significance level 0.05 after Holm.
- Every "majority" uses the full pre-registered denominator: 5 open encoders, or 20 (dataset × open encoder) cells.
  The scripts withhold a verdict (`supported: null`) if any required cell is missing.
- Sensitivity: every verdict is also computed without the BGE-large × CLINC150 cell. That cell was scored on test
  during Phase 0 (section 4). An encoder that loses a dataset there must pass on all of its remaining datasets.

## 4. Fixed design choices

- **Bank (unlabelled past traffic):** 5,000 unlabelled training utterances drawn uniformly
  without replacement from the training split (OOS training utterances included where the split
  has them), seed 0 (`hubharness.run.bank_indices`). Test and validation queries never enter the bank.
  BANKING77 and HWU64 have no official validation split; a stratified 10% of train (seed 20261130)
  is held out as validation and removed from the bank pool.
- **Option text:** `name` = intent id with underscores replaced by spaces; `name_def` =
  "name: one-line definition"; `name_long` = "name: long definition".
- **Encoder prefixes:** as in `hubharness/encoders.py`, following each model card.
- **Correction hyperparameters (frozen, never tuned per dataset or encoder):**
  - CSLS uses k = 10.
  - Inverted softmax, centring + inverted softmax, and Sinkhorn use a *scale-free* temperature,
    β = c / σ_bank. Here σ_bank is the standard deviation of the bank × option score matrix for the
    current option set (centred scores for centring + IS).
    - Why scale-free: raw cosine spreads differ several-fold across encoders, so a fixed β means
      different things for each. Phase 0 showed that a fixed β = 30 on BGE-large reverses hubs into
      anti-hubs (accuracy 71.5% at β = 30 against 76.8% at β = 15).
  - Sinkhorn runs 100 iterations, with batch = bank + the queries being decided.
  - Whitening is ZCA with ridge ε × the mean eigenvalue.
  - The values of c and ε are chosen once by `scripts/select_hparams.py`, on the CLINC150
    **validation** split, averaged over BGE-small and BGE-large: c_IS = 1.0, c_cIS = 0.75,
    c_OT = 1.5, ε = 100 (`results/phase0_hparams/selection.json`; grids c ∈ {0.5, 0.75, 1, 1.25, 1.5},
    ε ∈ {0.1, 1, 10, 100}). c_OT and ε sit at the edge of their grids. Following the pre-declared rule,
    the grids were not extended. Validation accuracy at large ε approaches plain centring, so full
    whitening hurts on this data. They are then fixed for all datasets and encoders.
  - Provenance note: before this rule was written, the BGE-large CLINC150 *test* cell had been
    scored across a β grid to diagnose the pilot reproduction (`results/phase0_pilot_repro/`).
    Every confirmatory claim is therefore also reported excluding that single cell.
- **Scoring:** cosine similarity of L2-normalised embeddings; decision = argmax.
- **Correction definitions** (`hubharness/corrections.py`):
  - Centring is modality-wise: queries and bank are centred on the bank mean, options on the mean of
    the current option set, and both are re-normalised. This is the pilot's definition.
  - CSLS = 2s − r(q) − r(o), with k = 10. The r(q) term leaves the argmax unchanged but enters OOS confidence.
  - Sinkhorn returns the row-conditional log p(j|q), so its confidence does not depend on the batch size.
    It is transductive: its batch is the bank plus all queries being decided, and in-scope and OOS test queries
    are decided in one batch (`hubharness/run.py`). The other corrections score each query against the bank alone.
  - Option prior subtracts each option's mean bank score.
  - Whitening is ZCA on bank statistics.
  - Centring + inverted softmax uses the same centring.
  - Ablations outside the confirmatory grid: `centring_bank_mean`, and `pilot_inverted_softmax`
    (fixed β = 20).
- **Encoders:** model revisions are pinned in `hubharness/encoders.py`. BGE queries carry the model card's
  query instruction (the pilot setting; without it, raw CLINC150 accuracy is 70.9%, not 71.9%).
  E5 uses "query: " and "passage: ", and ModernBERT (nomic-ai/modernbert-embed-base) uses "search_query: "
  and "search_document: ". GTE has no prefix.
- **Arm A (closed embedding APIs, H8):** OpenAI `text-embedding-3-large` (3,072-d) and `text-embedding-3-small`
  (1,536-d) with no prefix; Google `gemini-embedding-2` (3,072-d), which has no task_type parameter, with the
  documented retrieval prompts "task: search result | query: " for queries and "title: none | text: " for options.
  All three are at their default dimension, re-normalised, and called over HTTPS by `hubharness/api_embed.py`.
  Every call logs the model id, date, token count and the list price in `results/arm_a/costs.jsonl`
  ($0.13, $0.02 and $0.20 per 1M tokens as of 2026-12-01). API models can change behind a fixed id, so the
  embedding date is part of the result. Arm A runs through the same grid and the same frozen correction
  hyperparameters as the open encoders, and is not used to select anything.
- **Datasets** (`hubharness/data.py`, Hugging Face revisions pinned):
  - CLINC150 "plus": 4,500 in-scope and 1,000 OOS test queries.
  - BANKING77: 3,080 test queries.
  - HWU64 (DialoGLUE split via DeepPavlov/hwu64): 1,076 test queries.
  - MASSIVE en-US: 2,974 test queries. It has 60 options; `cooking_query` has no test queries.
  - HWU64 and MASSIVE are imbalanced, so concentration there is `max_vs_true`: the maximum over options with
    ≥ 5 true test queries of picks ÷ true count. `busiest_ratio` is used on CLINC150 and BANKING77.

## 5. Gates (from the proposal)

- Phase 0: pilot numbers reproduce within ±0.5 points from cached embeddings.
- Phase 1 (go/no-go): the best correction gains ≥ 1.5 points at K_max on ≥ 3 of 4 datasets with
  name_def options, for a majority of the open encoders. Otherwise pivot to "the Jeva-style design is safe at scale".
- Phase 3: some correction recovers ≥ 80% of its full-pool gain with ≤ 1,000 past queries (H7a). Otherwise
  report it as a deployment caveat.

## 5b. Phase 3 descriptive analyses (no hypothesis)

- **Cold start** (`scripts/phase3.py coldstart`): 10 options (5 seeded draws among options with test queries) get
  no past traffic. Their training utterances are dropped from the static bank; labels are used only to simulate
  this, and corrections never see them. Each correction is reported with the cold bank and the full bank:
  - recall on the new options;
  - their pick share against their true share (a pick share well above the true share means the correction
    over-promotes options with no traffic);
  - precision on the new options;
  - accuracy on the old options.

## 5c. Rehearsal on validation data

Before the freeze, every script runs in `--rehearsal` mode (`hubharness/splits.py`). It scores half of the
in-scope validation queries and fits temperatures on the other half; CLINC150 uses its 100 validation OOS
queries. This checks code and runtimes without touching test data. Rehearsal numbers are not results: they
are never reported, and nothing is selected from them.
- Phase 4: Jeva-4B runs 4-bit on the laptop; otherwise future work and Arm B is the decision-model check.

## Amendments

- **2026-11-30, Phase 0, before any Phase 1 run.** The pilot script was unavailable, so the harness was
  rebuilt from the proposal and reverse-engineered against the pilot's published numbers.
  - The pilot setting was identified as: BGE query instruction on, bank seed 0, modality-wise centring,
    and inverted softmax with a fixed β = 20.
  - With it, all five pilot rows reproduce on all five metrics: accuracy within 0.05 points, identical
    busiest counts, OOS AUROC identical to 3 decimals (`results/phase0_pilot_repro/gate.json`, GATE_PASS).
  - BGE-small raw busiest = 81 (pilot: 81).
  - The inverted-softmax gain still grows with K under the frozen subsets: +1.4 / +3.5 / +4.0 / +5.0 points
    at K = 8 / 32 / 75 / 150 (pilot: +1.6 / +3.1 / +3.7 / +4.1).
  - Fixed temperatures were replaced by scale-free ones (section 4), because a fixed β does not transfer
    across encoders.
- **2026-12-01, before any Phase 1 run.** Arm A was approved by Benjy, with Gemini as the second provider
  (instead of Cohere or Voyage). Encoders and prompts are as in section 4. The estimated cost is about $0.22
  for all datasets and option texts (`scripts/cache_embeddings.py --dry-run`).
- **2026-12-01, before any Phase 1, 2 or 3 run on test data.** H4–H7 now have operational rules matching
  H1–H3:
  - The cells and the aggregation rule ("majority of open encoders" or "majority of cells") are set.
  - H7 is split into H7a (pool size, the Phase 3 gate) and H7b (EMA under a simulated drift in query mix),
    with the stream design, window and seeds fixed.
  - Cold start is defined as a descriptive analysis.
  - The Phase 1 gate's aggregation across encoders is set: GO if a majority of open encoders pass.
  - Rehearsal mode on validation data is added (section 5c).
  - The Phase 2 and 3 scripts (`scripts/phase2_harm.py`, `scripts/phase3.py`, `configs/phase3.yaml`) are frozen
    with the rest at `prereg-v1`.
- **2026-12-01, provenance.** The H4–H6 rules above were committed (693a636) before any Phase 2 code had run.
  The first rehearsal (BGE-small, validation only) ran afterwards. Any later change to H4–H7 must say whether
  rehearsal output had been seen.
- **2026-12-01, code review before the freeze** (an independent review agent read the code against this file).
  The H4 change below was made after the BGE-small validation rehearsal of Phase 2 had been seen.
  - Bug fixed: Sinkhorn returned log transport-plan rows. These sum to 1/n, so OOS confidence shifted with the
    batch size (in-scope and OOS were scored in separate batches). It now returns log p(j|q), and in-scope and
    OOS queries are decided in one batch.
    - Argmax and accuracy on in-scope-only batches are unchanged, so the c_OT selection stands.
    - Phase 0 BGE-large CLINC150 Sinkhorn now reads: accuracy 78.9, busiest 49, OOS AUROC 0.908 (previously 0.827).
    - The pilot gate still passes; no other row changed.
  - Bug fixed: partial runs gave verdicts on an incomplete grid. Verdicts are now withheld (section 3), and
    partial runs write to `*_partial/`.
  - Rule gap closed: Sinkhorn was transductive in the H7a pool curve and could pass H7a alone. It is now
    reported but not eligible.
  - Rule text made explicit:
    - H2 aggregates over encoders.
    - H5 uses Holm.
    - H7a's "full pool" means the largest pool.
    - H8 needs every Arm A encoder.
    - The H7b with-replacement caveat is stated.
    - The BGE-large × CLINC150 sensitivity analysis is now implemented, not only promised.
  - H4 tightened:
    - The criterion was the CI *lower bound* of AUROC ≤ 0.65, which noisier cells pass more easily. It is now
      the AUROC *point estimate* ≤ 0.65, with at least 20 hub errors per cell.
    - The change makes H4 harder to support. The rehearsal had shown H4 failing on validation data, so
      the change works against the outcome it would otherwise favour.
- **2026-12-01, freeze.** Benjy accepted the 351 LLM-written definitions as drafted and waived the planned 10%
  manual check (`definitions/PROTOCOL.md`); this is reported as a limitation.
  - Encoders run in the dtype their checkpoint declares (sentence-transformers default). GTE-large therefore
    runs in float16 on CPU, for every set alike.
  - The Arm A embeddings were made on 2026-12-01 ($0.32, `results/arm_a/costs.jsonl`).
  - No test data had been scored by the Phase 1, 2 or 3 code before this freeze. The one exception is the
    Phase 0 BGE-large × CLINC150 cell (sections 3 and 4).
