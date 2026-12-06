# Pre-registration: Hub Options in Large-Option Decision Models

**Status: DRAFT, awaiting Benjy's sign-off.** It becomes binding when Benjy (1) finishes the 10% definition check, (2) settles the open decision below, (3) re-runs `scripts/prereg_hashes.py` and (4) commits this file and `docs/prereg_hashes.json` with a dated message. That commit must come before any Phase 1 test number exists. As of 2026-12-01 no Phase 1 config has been run.

## Hypotheses (verbatim from the proposal of 2026-11-19)

**RQ1. Prevalence and scaling.**
- **H1.** Hub concentration and its accuracy cost increase with K. The gap between raw scoring and the best correction grows monotonically from K=8 to K=150 and beyond, on at least 3 of 4 intent datasets.
- **H2.** Writing options as name plus definition reduces hub concentration but does not remove it. The busiest option is still picked at least 1.5 times its true count at K=150.
- **H3.** Larger encoders are not immune. Concentration does not fall with encoder size within a model family.

**RQ2. Harm.**
- **H4.** Errors absorbed by hubs are as confident as correct answers, so confidence-based escalation cannot catch them.
- **H5.** Hubs absorb a disproportionate share of out-of-scope queries, lowering OOS AUROC.

**RQ3. Fixes under deployment constraints.**
- **H6.** No single correction wins on accuracy, concentration and OOS together. A combined correction is on or near the best trade-off between them.
- **H7.** About 1,000 unlabelled past queries recover at least 80% of the full-pool gain, and an exponential-moving-average version tracks a drifting query mix.

**RQ4. Closed models.**
- **H8.** Closed embedding APIs behave like open encoders: the gap between raw scoring and the best correction grows with K on at least 3 of 4 intent datasets.
- **H9.** Closed decision models that return per-option probabilities show output-level concentration. With option order shuffled, the busiest option is picked at least 1.5 times its true count at K=150, and a correction that needs only scores reduces it.

## What is fixed

| Item | Value |
|---|---|
| Confirmatory config | `configs/phase1_confirmatory.yaml` (sha256 in `docs/prereg_hashes.json`) |
| Datasets and sources | CLINC150 `clinc/clinc_oos` (plus); BANKING77 `PolyAI/banking77` (dev = 1,000 train utterances disjoint from the bank); HWU64 `FastFit/hwu_64`; MASSIVE en `SetFit/amazon_massive_intent_en-US` |
| Splits | bank = 5,000 unlabelled train utterances; dev = validation split (BANKING77: carved from train); test = test split. Hashes in `splits/*.json` |
| Encoders, pinned revisions | BGE-small and BGE-large v1.5, E5-large-v2, GTE-large (float32), ModernBERT-embed-base (`hubopt/encoders.py`, `encoder_specs` hash) |
| Query formats | each model card's asymmetric retrieval format: BGE instruction on queries only; E5 `query:` / `passage:`; GTE none; ModernBERT `search_query:` / `search_document:`. Phase 0 showed format moves raw accuracy by about 2 points, so it is fixed here |
| Option text | bare name; name + short definition; name + long definition. Definitions were drafted once by Sonnet from intent names and a domain line only (no utterances), then hand-checked on a seeded 10% sample (`definitions/check_sample.md`) and frozen (hashes) |
| K | 8, 16, 32, 64, max; 30 seeded subsets per K below max |
| Corrections | raw, centring, whitening, option prior, CSLS, inverted softmax, centring + inverted softmax, NNN, Sinkhorn (query-agnostic). The last two are added to the proposal's list from the Nov 2026 literature review |
| Primary metrics | accuracy at max K; scaling slope (accuracy on log K) |
| Secondary metrics | busiest option picks ÷ expected; **max and top-10 mean of picks ÷ true count** (added for the imbalanced HWU64 and MASSIVE test sets); share of errors on the 10 busiest options; pick skewness; OOS AUROC and OOS absorbed (CLINC150); ECE after temperature scaling fitted on dev; confidence of hub errors vs correct answers (H4) |
| Statistics | exact McNemar vs raw per cell; paired bootstrap 95% CIs (1,000 resamples, seed 0); Holm across the corrections compared, within each cell; seed 20261119 |
| Exploratory, reported separately | no-instruction robustness row per encoder; discovery sidecar (`discovery/discovery.yaml`, partition BANKING77 + HWU64 dev, BGE-small + E5-large-v2, N = 200, $5 cap). A winner enters only as amendment H10 and is tested once on CLINC150, MASSIVE and the tool set with BGE-large, GTE-large and ModernBERT |

## Open decision (Benjy)

- **Correction hyper-parameters.** Option (a) keeps the config's fixed values: β = 20, CSLS k = 10, NNN k = 16 and α = 0.75, Sinkhorn τ = 0.05. Option (b) adds a dev-split rule, for example "per encoder × dataset, pick β ∈ {10, 20, 30} and k ∈ {5, 10, 20} by dev accuracy at max K, with ties going to the smaller value". Whichever is chosen must be written here before Phase 1.

## Phase 0 evidence this rests on

The pilot reproduces within ±0.5 points on all five corrections (`docs/phase0_log.md`, `results/pilot/562698291783`). Pilot data are exploratory and are not part of any test.
