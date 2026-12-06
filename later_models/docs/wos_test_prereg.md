# Web of Science: confirmatory test of R1 and R2 on the test split

Written 2026-12-03, before any API call on the Web of Science test split and before any test label was read.

Signed off: Benjy Bodner, 2026-12-03
(Given in chat to Claude on 2026-12-03, "you can already go ahead"; committed by Claude on that instruction, file unchanged otherwise.)

> **How to sign off.** Read this file, edit anything you want changed, then replace `PENDING` above with
> `Benjy Bodner, <yyyy-mm-dd>` and commit it. `scripts/run_decision.py` (for WoS test) and
> `scripts/wos_test_confirm.py --part test` refuse to run until the committed file carries that line, it has no
> uncommitted changes, and every frozen file below matches its recorded hash.

## Why

The unsaturated-dataset pilot (`docs/phase0_log.md` iterations 13–15, `docs/unsat_replication_prereg.md`) found two
Web of Science results that held on 600 unseen dev queries per API, pooled over the three APIs (1,798 query–API pairs):

| ID | Comparison | Replication (dev 600–1199), points [95% CI] |
|---|---|---|
| R1 | kNN smoothing + prior vs the prior alone (raw + prior) | +2.78 [+1.45, +4.06] |
| R2 | CSLS (k = 10) vs raw | +2.50 [+0.83, +4.01] |

Both were chosen after looking at about 25 corrections on dev 0–599. The replication removed that selection effect
on dev; this test checks the two results on the held-out split the paper reports.

## What is tested

| ID | Dataset, split | Baseline | Method | Prediction |
|---|---|---|---|---|
| C1 | WoS, test | raw + prior | kNN smoothing + prior | method > baseline |
| C2 | WoS, test | raw | CSLS (k = 10, uniform) | method > baseline |

Nothing else is tested on WoS test. No other correction, dataset or API is scored on any test split by this run.

## Design (fixed)

- **Queries:** the first 1,000 of `np.random.default_rng(20261119).permutation(7047)` over the WoS test split, the
  selection `run_decision.py --parts test --test-n 1000` makes. Checked before writing: no exact duplicates of these
  abstracts in the 300-query bank or in dev (texts only; no label read).
- **APIs:** Jev 1.14 (revision `jev-1.14.0`), OpenAI Decisions (`gpt-6-luna`), gemini-decision-1. These are the
  revisions the dev runs recorded. A different revision at test time is reported, not a reason to stop.
- **Prompting:** unchanged from the pilot: every query sees all 142 research areas in a shuffled order (seed per
  query), option text "name".
- **Bank:** the same 300 cached bank queries (unlabelled train abstracts) the pilot used. No new bank calls.
- **Prior:** train-split label frequencies with add-one smoothing (`arm_b_imbalance.train_prior`), as in the pilot.
- **Correction settings:** the values fixed in `hubopt/corrections_ext.SELECTED` and `hubopt/corrections.py`
  (kNN smoothing alpha 0.5; CSLS k = 10), chosen once on CLINC150 validation for the extension. Not tuned on WoS.
- **Temperature:** the T stored with each API's scores (1.0 for all three).

## Analysis (fixed)

`scripts/wos_test_confirm.py --part test`, which reads only cached scores:

1. Per API, drop refused queries (NaN rows) from both arms of every contrast.
2. Pool the three APIs: each query–API pair counts once (up to 3,000 pairs).
3. Per contrast, the accuracy difference with a paired bootstrap 95% CI (1,000 resamples, seed 0) and an exact
   McNemar p.
4. Holm adjustment over {C1, C2}.
5. **Supported** = the 95% CI lies entirely above 0 **and** the Holm-adjusted p < 0.05.
6. Secondary, descriptive only: per-API differences with CIs, raw accuracy and refusals per API.

Rehearsal: the same script with `--part dev` on dev 600–1199 reproduces the replication exactly (C1 +2.78
[+1.45, +4.06], C2 +2.50 [+0.83, +4.01], 1,798 pairs; `results/wos_test/rehearsal_dev.csv`).

## Power

The replication's CIs give a standard error of about 0.67 points for C1 and 0.81 for C2 at 1,798 pairs, so about
0.52 and 0.63 at 3,000 pairs. At the worst-case Holm level (two-sided 0.025):

| True effect | C1 power | C2 power |
|---|---|---|
| as replicated (+2.8, +2.5) | > 99% | about 96% |
| half of it (+1.4, +1.25) | about 67% | about 40% |

At 600 queries per API the half-effect power would be about 43% and 24%, which is why this uses 1,000.

## Reporting

- Both outcomes are reported in the paper whatever they are, with the dev replication beside them.
- If C1 or C2 is not supported, the paper says so and keeps the WoS result as an exploratory dev finding only.
- If one API is the only source of a supported effect, the per-API table says so; the pooled verdict stands.
- The confirmatory H1–H9 study is separate and unaffected: different models (embedding encoders), different family.

## Stopping and failures

- Spend cap **$0.60** for this run (dry run estimate $0.51; the pilot's actual WoS rate predicts about $0.47).
  Responses are cached, so a rerun never pays twice.
- If the cap or an API outage stops a model short of 1,000 queries, the analysis refuses to run. The run is
  resumed, not shortened. If an API cannot complete at all, C1 and C2 are reported on the APIs that did, with
  the change stated.
- Any deviation from this file is listed under "Deviations" below, added after the run, with the reason.

## Frozen files

SHA-256 of each file (line endings normalised to LF), recorded 2026-12-03 against the committed code:

| File | SHA-256 |
|---|---|
| `scripts/wos_test_confirm.py` | `cede8860f4d84bb6b1164ca3dc96f5df82d9995278fb70535eae174c0845d723` |
| `scripts/analyze_decision.py` | `dc923e60918cf4470a4b7b62811316f2c4f4915b9ab36908cc7360a50a9ea539` |
| `scripts/arm_b_imbalance.py` | `ca3d71b1a89c925c38da95c08cb925c58a4f5de68d688810adeb8591094961d8` |
| `hubopt/corrections.py` | `ae0ef7ff69df9dde6ba9a5af556a613f128e6a8c9e92646f6c2fda69298fc1e9` |
| `hubopt/corrections_ext.py` | `2b3cf7e31f3193fa1b92470a9f58faf93913447f19656c88db558f172805b74a` |
| `hubopt/stats.py` | `1f7a1963468a80d035debcd21f4e9b4a03e5085bffc0c3d262d2fa88593bb016` |
| `hubopt/data.py` | `2ff60522903f3a39bc0df7be7a40b5dd7074c8d713d0819a22e34fbdfd57593f` |
| `splits/wos.json` | `c0d3e18978f8dad225ee16a1bb9698d23788facb8a616d74b2972dea3f02fd4f` |

## Commands, after sign-off

```
python scripts/run_decision.py --model jev-1.14 --dataset wos --parts test --test-n 1000 --bank-n 300 --max-usd 0.15
python scripts/run_decision.py --model openai-decisions --dataset wos --parts test --test-n 1000 --bank-n 300 --max-usd 0.22
python scripts/run_decision.py --model gemini-decision-1 --dataset wos --parts test --test-n 1000 --bank-n 300 --max-usd 0.23
python scripts/wos_test_confirm.py --part test
```

## Deviations

None. The run (2026-12-03) followed this file as written: 1,000 queries per API, 4 OpenAI refusals dropped from
both arms as specified, API revisions unchanged. Outcome: `results/wos_test/confirm_test.csv`, `docs/phase0_log.md`
iteration 16.
