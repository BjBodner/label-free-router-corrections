# Web of Science: do R1/C1 and R2/C2 generalise to more decision models? (dev only)

Written 2026-12-03, before any call for these models on Web of Science. Requested by Benjy in chat ("run on 3-4 more
decision models perhaps through open router to see how consistent these results are"). Exploratory in status:
dev split only, no sign-off needed, but the predictions are fixed here so the check cannot drift after looking.

**Models (four vendors, all via OpenRouter, pinned slugs, no fallback routing):** Microsoft-Decision-1
(`or-ms-decision-1`), Liquid D1-Ultra (`or-d1-ultra`), Nace Drex v2 (`or-drex-v2`), Cloudflare Clef-flash
(`or-clef-flash`). Chosen because each handled 150-option CLINC150 before. Left out: Kev-4B (probabilities sit at
the floor, which breaks the neighbourhood corrections), Solar Decide (at most 26 options), and the two Perplexity
models (not on OpenRouter; possible later).

**Queries:** dev queries 0–1199 of the seeded permutation (`--dev-n 1200`) and the same 300 bank queries. The
contrasts were chosen on the three original APIs, so for these four models all 1,200 queries are fresh.

**Contrasts, settings, prior, decision rule:** exactly those of `docs/wos_test_prereg.md` (C1 kNN smoothing + prior
vs raw + prior; C2 CSLS k = 10 vs raw; paired bootstrap 95% CI and exact McNemar, Holm over the two). Analysis:
`scripts/wos_more_models.py`, which imports `scripts/wos_test_confirm.py` unchanged.

| ID | Prediction |
|---|---|
| G1 | Pooled over the four new models, C1 > 0 |
| G2 | Pooled over the four new models, C2 > 0 |

Secondary (descriptive, no test): per-model effects; whether models with less hub skew on WoS (busiest option's
picks ÷ its true count) gain less, as OpenAI Decisions did. Clef-flash, the least skewed model on the earlier
datasets, is expected to gain least.

**Spend:** caps $0.20 per model ($0.25 for Drex v2), $0.85 in all; dry-run estimate $0.58.

## Outcome (2026-12-03)

G1 +3.52 [+2.79, +4.23] and G2 +3.25 [+2.58, +3.98], both supported; every new model's CI is above 0 on both. The
secondary expectation about Clef-flash did not hold (it is the most skewed model on WoS). No deviations; no
refusals. `results/wos_more_models/`, `docs/phase0_log.md` iteration 17, figure 17. Cost $0.41.
