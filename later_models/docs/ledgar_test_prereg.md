# LEDGAR: pre-registered boundary test of C1 and C2 on the test split

Written 2026-12-04, before any API call on the LEDGAR test split and before any LEDGAR test label was read.

Signed off: Benjy Bodner, 2026-12-04

> **How to sign off.** Read this file, edit anything you want changed, then replace `PENDING` above with
> `Benjy Bodner, <yyyy-mm-dd>` and commit it. `scripts/run_decision.py` (for LEDGAR test) and
> `scripts/ledgar_test_confirm.py --part test` refuse to run until the committed file carries that line, it has no
> uncommitted changes, and every frozen file below matches its recorded hash.

## Why

The paper review (review_v2, item 4) asked for a second hard dataset's held-out test, using the same three APIs and
the same bank-based contrasts as the WoS test confirmation (`docs/wos_test_prereg.md`). On WoS test both held:
C1 +2.20 [+1.20, +3.14] and C2 +2.30 [+1.10, +3.47].

LEDGAR (K = 100 contract-provision labels) is the obvious second dataset, since it was already scored on dev. But LEDGAR
dev predicts the opposite of WoS. Pooled over the three APIs on the 600 dev queries:
- C1 is −0.17 [−1.22, +0.89] (Jev −1.0, OpenAI +0.3, Gemini +0.2);
- C2 is −6.39 [−7.83, −4.89] (Jev −14.5, OpenAI −2.5, Gemini −2.2).

These are the values of the rehearsal below; they reproduce the pilot's per-API numbers in
`results/unsat_pilot/corrections.csv` exactly.

So this is a **boundary test**. The working explanation is "bank corrections help where errors pile onto over-picked
options". It predicts that they will not help on LEDGAR, whose raw errors are spread more evenly. This test checks
that prediction on held-out data. It is not a second confirmation of the WoS gain.

Benjy approved this framing and the spend in chat on 2026-12-04. The "Paper reviewer scoring" session relayed his
"yes" to "LEDGAR as a pre-registered boundary test alongside the Web of Science re-run", and he wrote to Claude
directly: "approve the rest of the tests as well".

## What is tested

| ID | Contrast on LEDGAR test | Prediction | Supported if |
|---|---|---|---|
| C1 | kNN smoothing + prior vs raw + prior | no gain: equivalent to 0 | the paired-bootstrap 95% CI lies entirely inside (−2.0, +2.0) points |
| C2 | CSLS (k = 10) vs raw | a loss | the 95% CI lies entirely below 0 **and** the exact McNemar p < 0.05 |
| M1 | mechanism: share of raw errors landing on the 10 most-picked options | lower on LEDGAR test than on WoS test, for each of the 3 APIs | true for all three APIs |

- **Margin for C1.** ±2.0 points is just under the WoS test effect (+2.20). An interval inside it rules out a
  WoS-sized gain in either direction. It was fixed before looking at any LEDGAR test value.
- **M1** compares the first 1,000 test queries of each dataset. The WoS ones are the queries already scored for the
  WoS confirmation (no new calls). On dev, the LEDGAR shares are 0.215 / 0.184 / 0.186 against 0.380 / 0.329 / 0.290
  for WoS (Jev / OpenAI / Gemini).
- No multiplicity adjustment. The three are separate predictions, each reported as supported or not, with all values.
- Nothing else is scored on LEDGAR test.

## Design (fixed)

- **Queries:** the first 1,000 of `np.random.default_rng(20261119).permutation(10000)` over the LEDGAR test split, the
  selection `run_decision.py --parts test --test-n 1000` makes. Checked before writing, on texts only (no label read):
  no exact duplicates of these provisions in the 300-query bank, in the 600 dev queries, or in the bank pool.
- **APIs:** Jev 1.14 (revision `jev-1.14.0`), OpenAI Decisions (`gpt-6-luna`), gemini-decision-1. A different revision
  at test time is reported, not a reason to stop.
- **Prompting:** unchanged from the pilot. Every query sees all 100 labels in a shuffled order (seed per query), with
  option text "name".
- **Bank:** the same 300 cached bank queries the pilot used. No new bank calls.
- **Prior:** train-split label frequencies with add-one smoothing (`arm_b_imbalance.train_prior`).
- **Correction settings:** as fixed in `hubopt/corrections_ext.SELECTED` and `hubopt/corrections.py` (kNN smoothing
  α 0.5; CSLS k = 10). Not tuned on LEDGAR.
- **Temperature:** the T stored with each API's scores (1.0 for all three).

## Analysis (fixed)

`scripts/ledgar_test_confirm.py --part test`, which reads only cached scores:
1. Per API, drop refused queries (NaN rows) from both arms.
2. Pool the three APIs (each query–API pair once, up to 3,000 pairs).
3. Compute the paired bootstrap 95% CI (1,000 resamples, seed 0) and the exact McNemar p.
4. Apply the rules above.
5. Secondary, descriptive: per-API differences; the share of errors on options picked at least twice their true count;
   the busiest option's picks ÷ true count; raw accuracy and refusals.

Rehearsal: `--part dev` on the 600 LEDGAR dev queries (and WoS dev 0–1199 for M1) gives the dev values quoted above
(`results/ledgar_test/*_rehearsal_dev.csv`).

## Power

The dev CI half-width for C1 is about 1.05 points at 1,800 pairs, so about 0.81 at 3,000.
- If the true C1 is the dev value (−0.17), the equivalence rule passes with probability above 99%.
- If it is +1.0, it passes about 2 times in 3.
- C2's dev effect (−6.4, CI half-width about 1.5) leaves essentially no chance of missing a real loss of that size.
- A loss of 1.5 points would be detected about 3 times in 4.

## Reporting

- All three outcomes go into the paper, whatever they are, as a pre-registered boundary test next to WoS.
- If C1 shows a gain (the CI above +2.0 or entirely above 0), the paper says the boundary did not hold.
- If C1 is inconclusive (the CI crosses ±2.0), the paper says so.

## Stopping and failures

- **Spend caps:** Jev $0.08, OpenAI $0.17, Gemini $0.17 ($0.42 in all). The dry run estimates $0.055 + $0.13 + $0.13 =
  $0.31. Responses are cached.
- If a cap or an outage stops an API short of 1,000 queries, the analysis refuses to run. The run is resumed, not
  shortened. If an API cannot complete at all, the result is reported on those that did, with the change stated.
- Deviations are listed below after the run.

## Frozen files

SHA-256 of each file (line endings normalised to LF), recorded 2026-12-04:

| File | SHA-256 |
|---|---|
| `scripts/ledgar_test_confirm.py` | `b02556cc173acaa1a64e4d86eb85eecc4e3478eb64201e261906c8241bca95c9` |
| `scripts/run_decision.py` | `5e715b293aad5db2258ac55b025f3a9751115236acccdbb4713bfdd535c78a90` |
| `scripts/analyze_decision.py` | `dc923e60918cf4470a4b7b62811316f2c4f4915b9ab36908cc7360a50a9ea539` |
| `scripts/arm_b_imbalance.py` | `ca3d71b1a89c925c38da95c08cb925c58a4f5de68d688810adeb8591094961d8` |
| `hubopt/corrections.py` | `ae0ef7ff69df9dde6ba9a5af556a613f128e6a8c9e92646f6c2fda69298fc1e9` |
| `hubopt/corrections_ext.py` | `2b3cf7e31f3193fa1b92470a9f58faf93913447f19656c88db558f172805b74a` |
| `hubopt/stats.py` | `1f7a1963468a80d035debcd21f4e9b4a03e5085bffc0c3d262d2fa88593bb016` |
| `hubopt/data.py` | `2ff60522903f3a39bc0df7be7a40b5dd7074c8d713d0819a22e34fbdfd57593f` |
| `hubopt/apis.py` | `77756319c3f14409e2112ca06ead35c17adaff70cf353256b054d2a098ac6969` |
| `splits/ledgar.json` | `9d5765b5e999dde27d8b06ba695d4973baf17952d20da7c8081b9d96b8eb46f4` |
| `splits/wos.json` | `c0d3e18978f8dad225ee16a1bb9698d23788facb8a616d74b2972dea3f02fd4f` |

## Commands, after sign-off

```
python scripts/run_decision.py --model jev-1.14 --dataset ledgar --parts test --test-n 1000 --bank-n 300 --max-usd 0.08
python scripts/run_decision.py --model openai-decisions --dataset ledgar --parts test --test-n 1000 --bank-n 300 --max-usd 0.17
python scripts/run_decision.py --model gemini-decision-1 --dataset ledgar --parts test --test-n 1000 --bank-n 300 --max-usd 0.17
python scripts/ledgar_test_confirm.py --part test
```

## Deviations

- 2026-12-04, Jev 1.14 spend cap. The pre-registered command's `--max-usd 0.08` stopped the Jev run at 903 of 1,000
  test queries ($0.0800 spent). The same command was rerun with `--max-usd 0.02`; it reused the 903 cached responses
  and paid for the remaining 97 ($0.0086). Queries, sample, model and analysis are unchanged; only the cap differs.
  Total test spend $0.311 (Jev $0.0886, OpenAI $0.1033, Gemini $0.1190), within the $0.42 sum of the three caps.
