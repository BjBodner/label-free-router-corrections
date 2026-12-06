# D5 test addendum (EXPLORATORY; written after validation, before any test run)

Date: 2026-12-02. This file, `hubharness/reject_ext.py` and `scripts/reject_run.py` are hashed in
`FROZEN.sha256` (rows dated 2026-12-02) before `reject_run.py run test` or `extra test` is called for any cell. The test
is run once. The results are reported whatever they show.

## 1. Validation outcomes for the DESIGN §6 predictions

All values are the mean of the 5 open encoders on validation. "Pool" means the generated pool with 100 exemplars
unless stated otherwise.

| Prediction | Outcome on validation |
|---|---|
| P1: M1 (text reject option) gains < 0.01 AUROC | **Supported.** M1 is *below* M0 for 5 of 6 bases on every variant. Raw is the exception on the two hardest held-out sets (MASSIVE 0.622 → 0.682, HWU 0.621 → 0.632). The reject option is rarely chosen: discrete OOS recall ≤ 5%, except M2 on raw, which also falsely rejects 14–40% of in-scope queries. |
| P2: M3/M5 lift Sinkhorn and kNN smoothing to ≥ cIS M0 | **Split.** CLINC real OOS: yes. M3 gives 0.975 and M5 gives 0.977, against cIS M0 0.953, Sinkhorn M0 0.932 and kNN smoothing M0 0.881. Held-out intents: no. M3 gives 0.45–0.56, near or below chance, and M5 gives 0.60–0.75, below cIS M0 (0.70–0.85) on all 4 datasets. |
| P3: generated pool ≥ 80% of the real pool's gain | **Supported in form, not in mechanism.** M5 on Sinkhorn: gen 0.977, real 0.980, M0 0.932, so gen gives 94% of the real pool's gain. The diagnostic below shows that the pool is not where the gain comes from. |
| P4: 100 exemplars ≥ 90% of 200's gain | **Supported.** M5 gen: 50 → 0.975, 100 → 0.977, 200 → 0.978. |

### Diagnostic (`scripts/reject_diag.py`, `results/reject_rehearsal/diag_terms.csv`, `diag_m6.csv`)

M3 is split into its two terms. AUROC uses each term alone as the in-scope confidence.

| Variant | Pool term alone (gen) | Bank-density term alone | M3 | cIS M0 | M6 (pool-free) |
|---|---|---|---|---|---|
| CLINC real OOS | 0.232 (real pool: 0.340) | 0.971 | 0.975 | 0.953 | 0.975 |
| CLINC held-out | 0.454 | 0.509 | 0.483 | 0.842 | 0.703 |
| BANKING77 held-out | 0.598 | 0.511 | 0.560 | 0.851 | 0.723 |
| HWU64 held-out | 0.545 | 0.439 | 0.454 | 0.718 | 0.603 |
| MASSIVE held-out | 0.546 | 0.454 | 0.471 | 0.699 | 0.591 |

**Reading.**
- The OOS exemplar pool carries no usable signal on its own. On CLINC it points the wrong way, even with *real* OOS
  exemplars: in-scope queries sit closer to the OOS pool than real OOS queries do.
- The whole M3/M5 gain on CLINC comes from density in the unlabelled traffic bank. CLINC's OOS queries are diffuse,
  so they have few close neighbours in traffic.
- On held-out intents the unserved intent *recurs* in traffic, so it is dense. The density signal then vanishes or
  reverses, and adding it to cIS hurts.

**Decision.** One mechanism is added after validation and named as such:
- **M6** = z(cIS max score) + z(bank density). z-scores are fitted on the bank, and no pool is used.
- **M3p** (pool term alone) is also recorded, as a diagnostic.
- M0–M5 are unchanged.

## 2. Test predictions (scored on test, mean of the 5 open encoders unless stated; pool = gen, n = 100)

| ID | Prediction | Scoring rule |
|---|---|---|
| T1 | On diffuse OOS, traffic density recovers detection for every base. | CLINC real: for each of the 6 bases, M5 and M6 AUROC ≥ cIS M0 AUROC (mean). For Sinkhorn and kNN smoothing, also on ≥ 4/5 encoders. |
| T2 | The pool adds nothing beyond density. | CLINC real: M3p AUROC < 0.5 (mean), and \|M5 − M6\| ≤ 0.01 (mean, Sinkhorn base). |
| T3 | On recurring unserved intents, density hurts. | Each of the 4 held-out variants: M4 AUROC > M3 and M4 AUROC > M6 (mean). |
| T4 | A text "none of these" option hurts OOS ranking. | Each of the 5 variants: M1 AUROC < M0 AUROC for ≥ 4 of the 6 bases (mean). |
| T5 | Decoupling (decide with the accurate correction, score confidence with cIS) recovers the OOS loss at no accuracy cost. | CLINC real: M4 AUROC ≥ M0 AUROC for Sinkhorn and for kNN smoothing (mean), with a kNN-smoothing gain ≥ 0.03. In-scope accuracy is unchanged by construction. |

Each prediction is reported as supported or not supported, with all values. There is no multiplicity correction:
these are exploratory, and the paper labels them as such.

## 3. Run

```
python scripts/reject_run.py run test <variant> <encoder>     # M0-M5, 5 variants x 5 open encoders
python scripts/reject_run.py extra test <variant> <encoder>   # M6, M3p
python scripts/reject_run.py summary test
python scripts/reject_score.py                                # T1-T5 -> results/reject_test/scores.json
```
