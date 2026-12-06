# Reject option and out-of-scope exemplar pools (EXPLORATORY; backlog D5)

Proposed by Benjy, 2026-12-01. Written before any run. Not part of `prereg-v1`; no frozen file is touched.

## 1. Question

The most accurate corrections lose out-of-scope (OOS) detection. CLINC150 test, mean of 5 open encoders:

| Correction | OOS AUROC |
|---|---|
| cIS | 0.942 |
| Sinkhorn | 0.931 |
| raw | 0.919 |
| kNN smoothing (validation screen) | 0.881 (cIS 0.953) |

**Can an explicit reject option, described in text and backed by a small pool of example OOS queries, recover OOS
detection without giving back the accuracy gain?**

The test runs two ways:
- **Reject option:** "none of these" becomes a decision.
- **Selective prediction:** a continuous OOS score is thresholded, and AUROC is read from it.

## 2. Where OOS can be measured

- **CLINC150:** real OOS queries.
  - test: 1,000 OOS (+ 4,500 in-scope);
  - validation: 100 OOS (used for every choice in this study);
  - train: 250 OOS. These form a *real* exemplar pool, used only as an upper-bound reference.
- **Held-out intents (all 4 datasets, plus MTOP if ready).**
  - Per dataset, 20% of intents (seeded: 20261202) are removed from the option set. Their test queries become OOS.
  - Their training traffic stays in the unlabelled bank, as it would in a real deployment.
  - This gives near-domain OOS, harder than CLINC's, on every dataset.

## 3. Exemplar pools

- **P-gen.** 200 OOS requests per dataset, written by an LLM (a Claude Code subagent) that sees only the dataset's
  in-scope option names: never test data, never the held-out intents' queries.
  - Two halves:
    - 100 far-OOS: other domains, chit-chat, nonsense.
    - 100 near-OOS: plausible requests to this service that no option covers.
  - The pool is frozen before any scoring.
  - For held-out-intent OOS, the generator also does not see the held-out intent names. It sees only the retained
    options.
- **P-real.** The 250 CLINC train OOS queries. CLINC only; reference only.
- **Pool sizes:** 50, 100 and 200 (nested subsets, seeded).

## 4. Reject mechanisms

Each mechanism sits on top of each base correction: raw, centring, cIS, Sinkhorn, kNN smoothing and prototype
refinement.

| ID | Mechanism | In-scope decision | OOS score |
|---|---|---|---|
| M0 | none (current practice) | base argmax | the base's max score |
| M1 | text reject option: "none of these: the request is not one of the services listed" is added as option K + 1 and corrected along with the others | argmax over K + 1 | score(reject) − max in-scope score |
| M2 | description + exemplars: the reject option's embedding is normalise(text embedding + mean of the pool's embeddings) | argmax over K + 1 | as M1 |
| M3 | kNN pool score (decoupled) | base argmax over K | mean top-10 cosine to the OOS pool − mean top-10 cosine to the unlabelled bank |
| M4 | decision/confidence split, no pool (backlog S2) | base argmax | cIS's max score |
| M5 | M3 + M4 | base argmax | z-scored M3 + z-scored M4 (z-scores fitted on the unlabelled bank) |

For Sinkhorn and the other bank-normalised corrections in M1 and M2, the reject column is treated like any other
option, with uniform marginals over K + 1. This is the simplest choice, and it is stated as a limitation.

## 5. Metrics

- **In-scope accuracy.** An in-scope query sent to reject counts as wrong.
- **OOS AUROC** on the continuous OOS score.
- **An operating point.** The threshold keeps 95% of validation in-scope queries. At that threshold, report OOS
  recall and in-scope accuracy.
- **CLINC (K + 1)-way accuracy.**

## 6. Predictions (exploratory; written before any run)

1. **M1 (text only) helps little:** OOS AUROC gain < 0.01 over M0 for most base corrections. The "none of these"
   text is not a good direction in embedding space.
2. **M3 or M5 recovers OOS detection for the accuracy-maximising corrections.** For Sinkhorn and kNN smoothing,
   OOS AUROC ≥ cIS's M0 value, with in-scope accuracy within 0.3 points of their M0. (M3, M4 and M5 leave the
   in-scope argmax unchanged by construction; the 0.3-point bound applies to M1 and M2.)
3. **Generated pools are nearly as good as real ones:** P-gen gives ≥ 80% of P-real's AUROC gain on CLINC.
4. **A small pool is enough:** 100 exemplars give ≥ 90% of the 200-exemplar AUROC gain.

## 7. Procedure

1. Generate and freeze the P-gen pools (subagent; no paid API).
2. Implement `hubharness/reject_ext.py` and `scripts/reject_run.py`, with unit tests.
3. Run validation on CLINC val OOS plus held-out intents on validation, all 5 open encoders.
4. Write a test addendum (which mechanisms, the scoring rules, hashes). Then run test once.
5. **API encoders:** embedding the pools costs well under $0.01, but needs Benjy's go-ahead (ground rule 4).
