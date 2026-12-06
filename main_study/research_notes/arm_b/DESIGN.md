# Arm B: hub corrections on closed decision models (design and amendment)

**Status.** Written 2026-12-01, **before any decision-model API call** for this study. No Arm B output exists. The
frozen hash `prereg/ARMB.sha256` covers this file and the code in `armb/`. Paid calls were approved by Benjy on
2026-12-01.

**What this file does**
- It operationalises H9 exactly as frozen in `PREREGISTRATION.md` §1.
- It fills in the details the frozen text left open: the aggregation across models and the statistic.
- It adds a pre-specified follow-up on MASSIVE, motivated by the main study's unplanned observation (normalising
  corrections reverse on skewed traffic).

That motivation means the follow-up **post-dates the main results**. The paper labels it "pre-specified follow-up".

Source design: research proposal pp. 7–8 (Arm B).

## 1. Models

| ID | Model | Access | Key (in `.env`) | List price |
|---|---|---|---|---|
| `gemini` | `gemini-decision-1` | `POST https://generativelanguage.googleapis.com/v1beta/decisions` | `GEMINI_API_KEY` | $0.10 / 1M input tokens, output free |
| `openai` | `gpt-6-luna` | `POST https://api.openai.com/v1/decisions` | `OPENAI_API_KEY` | $0.10 / 1M input, output free |
| `jev` | `typesafe/jev-1.14` (pinned) | `POST https://openrouter.ai/api/alpha/decisions` | `OPENROUTER_API_KEY` | $0.042 / 1M input (OpenRouter, 16 Oct 2026 snapshot) |
| `msd` | `microsoft/microsoft-decision-1` | same OpenRouter endpoint | `OPENROUTER_API_KEY` | $0.042 / 1M input (same snapshot) |

**Notes**
- Request and response schemas are from the official docs: Google AI Studio "Decisions API"; OpenAI
  `developers.openai.com` decisions guide and API reference; TypeSafe OpenAPI `/v1/systemone`; OpenRouter
  `api/alpha/decisions` reference. All were read on 2026-12-01.
- The Microsoft Foundry page could not be read, so Microsoft-Decision-1 is reached through OpenRouter only.
- Prices are re-checked from the `usage` each response returns (OpenRouter reports `usage.cost`).
- Every call logs the model id the response reports (OpenRouter returns a dated snapshot), the timestamp and the
  usage.

## 2. Questions

Each API call decides one query.

| Part | Content |
|---|---|
| Input / state | the query text, unchanged |
| Question | one `choice` question named `intent` |
| Instructions | fixed: *"Which intent does the user's message express? Choose the option whose description best matches the message."* |
| Options | the current option set |

**Option IDs and descriptions**
- Each option's ID is a **fresh random 8-character code for every call**, from a seed derived from
  (dataset, K, subset, role, query index).
- Its description is the `name_def` text (`"<name>: <one-line definition>"`, from `definitions/<dataset>.json`).
- Why random IDs:
  - Gemini sorts options alphabetically by ID, so random IDs give a random position per call on every API. That
    implements the pre-registered "option order shuffled per query".
  - Random IDs also stop the ID itself from carrying the intent name.
- For OpenAI, the `choices` array is also sent in that random order.

**Probabilities**
- Each probability is mapped back to its option and stored as `log max(p, 1e-6)`.
- A query whose call fails after retries, or is refused, is recorded as missing. It is dropped from every
  correction alike.

## 3. Cells

All queries come from **test** splits; the bank comes from the frozen 5,000-query bank (`hubharness.run.bank_indices`,
seed 0).

| Dataset | K | Subsets (frozen `prereg/ksubsets/`) | In-scope test queries per subset | OOS | Bank per subset |
|---|---|---|---|---|---|
| CLINC150 (H9) | 8 | first 3 | all whose gold is in the subset (240) | 300 | 500 |
| CLINC150 (H9) | 32 | first 3 | all (960) | 300 | 500 |
| CLINC150 (H9) | 150 | full set | 1,000, sampled | 300 | 1,000 |
| MASSIVE (follow-up) | 8 | first 3 | all whose gold is in the subset | — | 500 |
| MASSIVE (follow-up) | 60 | full set | 1,000, sampled (keeps the natural prior) | — | 1,000 |

**Sampling**
- Seed 20261201.
- One fixed set of 300 OOS queries is shared by all CLINC150 cells.
- The bank rows are a seeded permutation of the 5,000-query bank, cut to 500 or 1,000.

**Drift probe.** The first 200 in-scope queries of CLINC150 K = 32 subset 0 are re-scored at the end of each
model's run. Report argmax agreement and the mean |Δp| of the chosen option.

## 4. Corrections

Score-only versions with the **frozen** constants from `hubharness/corrections.py` (`SCORE_ONLY`), applied to the
log-probability matrices:

| Correction | Notes |
|---|---|
| raw | — |
| option prior | — |
| CSLS (k = 10) | — |
| inverted softmax (c = 1.0) | — |
| Sinkhorn† (c = 1.5, 100 iterations) | batch = bank + all test queries of the cell, in-scope and OOS together, as in the main study |
| EM prior estimation (Saerens et al. 2002) | **Baseline added by this amendment**, promised in the proposal. π_old is uniform. Iterate π ← mean over the bank of the prior-adjusted posteriors, up to 100 iterations or until the change is below 1e-6. Apply p(j\|q) ∝ p_model(j\|q) π_j / π_old,j to the test queries. |

Centring, whitening and centring + IS need embedding vectors, which these APIs do not return. They are not
applicable.

## 5. Metrics and statistics

As pre-registered (`PREREGISTRATION.md` §2–3; `hubharness/metrics.py`, `hubharness/stats.py`):

**Metrics**
- accuracy;
- busiest_ratio (CLINC150) and max_vs_true (MASSIVE);
- top-10 error share;
- OOS AUROC and OOS absorbed by the top-10 hubs (CLINC150 only);
- exact McNemar against raw, with Holm across the 5 corrections per cell.

**Statistics**
- Paired bootstrap: 1,000 resamples, seed 20261130.
- K < K_max cells are averaged over their 3 subsets.

## 6. Decision rules (fixed now, before any output)

**H9 (frozen hypothesis; this section only fixes the open details)**

H9 passes for a model on CLINC150 at K = 150 when both hold:
- (a) raw busiest_ratio ≥ 1.5 (point estimate);
- (b) at least one of option prior, CSLS, inverted softmax or Sinkhorn† lowers busiest_ratio, with the paired
  bootstrap 95% CI of (corrected − raw) entirely below 0.

**H9 is supported if at least 3 of the 4 models pass.** Holm-adjusted versions of (b) are reported as secondary.

**Pre-specified follow-up predictions**
These mirror the main study, and are scored per model as point estimates at the full option set:

| ID | Prediction | Supported if |
|---|---|---|
| B1 | On CLINC150 at K = 150, inverted softmax and Sinkhorn† each gain accuracy over raw | ≥ 3/4 models, for each of the two corrections |
| B2 | On MASSIVE at K = 60, inverted softmax and Sinkhorn† each **lose** accuracy against raw | ≥ 3/4 models, for each of the two |
| B3 | On MASSIVE at K = 60, the option prior is within 0.5 points of raw or above | ≥ 3/4 models |
| B4 | The best correction's gain grows with K on CLINC150: non-decreasing over K = 8, 32, 150 with 0.3-point tolerance, and gain(150) > gain(8) | ≥ 3/4 models |

Each prediction is reported per model as k/4, with "supported" / "partly supported" / "not supported".

EM, OOS absorption and OOS AUROC are **descriptive**: no prediction.

## 7. Caveats

- **Output-level concentration, not geometric hubness.** These models read all options jointly.
- **Silent model updates.** Every call logs the reported model id and timestamp, and the drift probe is re-scored
  at the end.
- **Position.** Positions are randomised through random IDs. Residual ID-string effects are not tested.
- **Release.** Cached outputs are released only where each provider's terms allow it.
- **Gemini contamination.** Its raw accuracy may again be high on these public datasets.
- **Tokenisation.** Billing counts the option list on every call. Packing several queries into one request is not
  used, because a different input per question is not supported.

## 8. Run order

1. `python -m armb.run --dry-run`: counts calls and estimated tokens and cost per model. No network.
2. `python -m armb.run --probe`: 5 calls per model at CLINC150 K = 150. This checks keys, the option cap, the
   response shape and the actual usage and cost per call. **This is the first paid call.**
3. `python -m armb.run --all` (resumable; per-model JSONL in `results/arm_b/`).
4. `python -m armb.analyse` → `results/arm_b/verdicts.json` and `cells.csv`.
