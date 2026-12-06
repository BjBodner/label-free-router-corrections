# D5 reject option: test results (EXPLORATORY)

Test run once on 2026-12-02 under `TEST_ADDENDUM.md` (hashed in commit ab4543b, before any test run).

Sources:
- `results/reject_test/scores.json` (T1–T5)
- `summary.csv` and `rows.csv` (all 25 cells: 5 variants × 5 open encoders)

All values are the mean of the 5 open encoders. Pool = generated, 100 exemplars.

## Verdicts: all five test predictions supported

| ID | Prediction | Test values | Verdict |
|---|---|---|---|
| T1 | On diffuse out-of-scope queries, traffic density recovers detection for every base | CLINC: M5 0.970 and M6 0.962 for every base, against cIS M0 0.942. Sinkhorn and kNN smoothing: 5/5 encoders for both. | Supported |
| T2 | The pool adds nothing beyond density | Pool term alone (M3p) 0.331 (real pool 0.395). M5 0.970 vs M6 0.962 (diff 0.008 ≤ 0.01) | Supported |
| T3 | On recurring unserved intents, density hurts | M4 > M6 > M3 on all 4: CLINC 0.838 > 0.698 > 0.488; BANKING77 0.865 > 0.744 > 0.581; HWU64 0.698 > 0.605 > 0.455; MASSIVE 0.661 > 0.532 > 0.436 | Supported |
| T4 | A text "none of these" option hurts out-of-scope ranking | M1 < M0 for 6, 6, 6, 5 and 4 of 6 bases (CLINC real, CLINC/BANKING77/HWU64/MASSIVE held-out) | Supported |
| T5 | Decoupling recovers the out-of-scope loss at no accuracy cost | Sinkhorn 0.931 → 0.942; kNN smoothing 0.871 → 0.942 (+0.071). In-scope accuracy is unchanged (0.848, 0.856). | Supported |

## Operating point on CLINC real

The operating point keeps 95% of validation in-scope queries.

| Base | Accuracy | Out-of-scope recall, M0 | M4 (cIS confidence) | M6 (+ density) | M5 (+ pool) |
|---|---|---|---|---|---|
| cIS | 0.841 | 0.708 | 0.708 | 0.801 | – |
| Sinkhorn | 0.848 | 0.686 | 0.708 | 0.801 | 0.849 |
| kNN smoothing | 0.856 | **0.458** | 0.708 | 0.801 | – |

## Reading

- **Decouple decision and confidence.** Take the decision from the most accurate correction and the confidence from
  cIS. This removes the out-of-scope penalty of Sinkhorn and kNN smoothing at no accuracy cost. kNN smoothing's
  out-of-scope recall at 95% in-scope coverage rises from 0.46 to 0.71.
- **Novelty against unlabelled traffic helps only when out-of-scope traffic is diffuse,** as in CLINC (+0.02 AUROC,
  +0.09 recall). When an unserved intent recurs in traffic it is dense, so the novelty signal points the wrong way:
  −0.09 to −0.14 AUROC against cIS.
- **The out-of-scope exemplar pools do not carry the signal.**
  - On its own, the pool term ranks the wrong way, even with real CLINC out-of-scope exemplars.
  - Combined with the bank term (M3/M5), the pool adds at most 0.008 AUROC over the pool-free M6.
  - The generated pools get within 0.003 of the real ones, and 50 exemplars are almost as good as 200.
  - Hypothesis D5 ("pools give the model a better chance") is not supported in this form.
- **A text reject option** ("none of these") lowers out-of-scope ranking and is rarely chosen. Don't use it with
  embedding classifiers.

## Caveats

- M6 was added after validation. It is labelled as such and was tested once.
- Held-out-intent out-of-scope queries are one construction of near-domain out-of-scope traffic. CLINC is the only
  dataset with real out-of-scope queries.
- Open encoders only. The API encoders were not run (ground rule 4).
