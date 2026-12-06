# Web of Science: pre-registered re-score of the test confirmation, two weeks later

Written 2026-12-04, before any re-score call.

Signed off: Benjy Bodner, 2026-12-04

> **How to sign off.** As for `docs/wos_test_prereg.md`. `scripts/run_decision.py` (WoS test with
> `HUBOPT_CACHE_EPOCH` set) and `scripts/wos_rescore.py` refuse to run before 2026-12-17, before the committed file
> carries the sign-off line, or if any frozen file below changed.

## Why

The paper review (review_v2, item 4b) asked whether the WoS test result is stable over time. Closed decision APIs can
change behind a fixed name. This re-sends the same requests at least two weeks after the original run (2026-12-03),
on or after **2026-12-17**.

Approved by Benjy in chat on 2026-12-04: he answered "yes" in the "Paper reviewer scoring" session, and wrote to Claude
"approve the rest of the tests as well".

## What is tested

| ID | Prediction | Supported if |
|---|---|---|
| S1 | The pooled C1 difference (kNN smoothing + prior vs raw + prior) on the re-score is close to the original +2.20 | \|re-score − original\| ≤ 1.0 point |

Secondary, descriptive:
- C2 (CSLS vs raw) against its original +2.30;
- whether C1 and C2 still meet the original decision rule (CI above 0, Holm p < 0.05);
- per API, the share of queries whose raw pick changed, and raw accuracy then and now;
- each API's reported revision.

## Design (fixed)

- **Queries:** the same 1,000 WoS test queries and the same 300 bank queries as `docs/wos_test_prereg.md`, sent again
  to Jev 1.14, OpenAI Decisions and gemini-decision-1. The prompts, the option order seeds and the option text are the
  same, so the requests are byte-identical.
- **Bank:** re-scored too, so test and bank come from the same moment.
- **Fresh responses:** `HUBOPT_CACHE_EPOCH=rescore1` puts every request under a new cache namespace
  (`hubopt/apis.py`), so nothing is served from the original responses. `HUBOPT_DECISION_CACHE=cache/decision_rescore1`
  keeps the re-scored scores apart from the originals, which stay untouched.
- **Analysis:** `scripts/wos_rescore.py`. It computes C1 and C2 with the same functions as the LEDGAR boundary test,
  which follow `scripts/wos_test_confirm.py` (refusals dropped, pooled over the three APIs, paired bootstrap 1,000 × seed
  0, exact McNemar, Holm over the two). It checks that the original values it compares against are those in
  `results/wos_test/confirm_test.csv`.

## Spend

Dry-run estimate before the run (the original 1,000 test queries cost $0.471; the bank adds 300 per API). Caps: Jev
$0.15, OpenAI $0.30, Gemini $0.30 ($0.75 in all).

## Frozen files

SHA-256 (line endings normalised to LF), recorded 2026-12-04:

| File | SHA-256 |
|---|---|
| `scripts/wos_rescore.py` | `308c0938fa5419d50c5fe33229be05247f913f2d996d33a4a79325efae8f2eed` |
| `scripts/ledgar_test_confirm.py` | `b02556cc173acaa1a64e4d86eb85eecc4e3478eb64201e261906c8241bca95c9` |
| `scripts/wos_test_confirm.py` | `cede8860f4d84bb6b1164ca3dc96f5df82d9995278fb70535eae174c0845d723` |
| `scripts/run_decision.py` | `5e715b293aad5db2258ac55b025f3a9751115236acccdbb4713bfdd535c78a90` |
| `scripts/analyze_decision.py` | `dc923e60918cf4470a4b7b62811316f2c4f4915b9ab36908cc7360a50a9ea539` |
| `scripts/arm_b_imbalance.py` | `ca3d71b1a89c925c38da95c08cb925c58a4f5de68d688810adeb8591094961d8` |
| `hubopt/corrections.py` | `ae0ef7ff69df9dde6ba9a5af556a613f128e6a8c9e92646f6c2fda69298fc1e9` |
| `hubopt/corrections_ext.py` | `2b3cf7e31f3193fa1b92470a9f58faf93913447f19656c88db558f172805b74a` |
| `hubopt/stats.py` | `1f7a1963468a80d035debcd21f4e9b4a03e5085bffc0c3d262d2fa88593bb016` |
| `hubopt/data.py` | `2ff60522903f3a39bc0df7be7a40b5dd7074c8d713d0819a22e34fbdfd57593f` |
| `hubopt/apis.py` | `77756319c3f14409e2112ca06ead35c17adaff70cf353256b054d2a098ac6969` |
| `splits/wos.json` | `c0d3e18978f8dad225ee16a1bb9698d23788facb8a616d74b2972dea3f02fd4f` |

## Commands, on or after 2026-12-17, after sign-off

```
$env:HUBOPT_CACHE_EPOCH = "rescore1"; $env:HUBOPT_DECISION_CACHE = "cache/decision_rescore1"
python scripts/run_decision.py --model jev-1.14 --dataset wos --parts test bank --test-n 1000 --bank-n 300 --max-usd 0.15
python scripts/run_decision.py --model openai-decisions --dataset wos --parts test bank --test-n 1000 --bank-n 300 --max-usd 0.30
python scripts/run_decision.py --model gemini-decision-1 --dataset wos --parts test bank --test-n 1000 --bank-n 300 --max-usd 0.30
python scripts/wos_rescore.py
```

## Deviations

None yet.
