# Unsaturated-dataset pilot: replication on fresh dev queries (written 2026-12-03, before any replication call)

The pilot (`docs/phase0_log.md` iterations 13–14) scored 600 dev queries per (dataset, API) and ran ~25 corrections
each, unadjusted. The patterns below were picked after looking, so they are hypotheses, not findings. This file
freezes them before a replication on the NEXT 600 dev queries of the same seeded permutation (indices 600–1199 of
`--dev-n 1200`), which no API has scored. Same three APIs (Jev 1.14, OpenAI Decisions, gemini-decision-1), same
300-query bank, same fixed correction settings (selected once by the extension on CLINC150 validation, not tuned
here), same train-frequency prior. Test splits stay untouched.

Analysis: `scripts/unsat_replication.py`. Each prediction is a paired bootstrap (1,000 resamples) of the accuracy
difference on the replication queries, pooled over the three APIs (each query–API pair counted once; refusals
dropped from both arms). "Supported" = the 95% CI lies entirely on the predicted side. Holm across the 5
predictions. Per-API differences are reported but are secondary.

| ID | Dataset | Comparison | Prediction |
|---|---|---|---|
| R1 | Web of Science | kNN smoothing + prior vs raw + prior | > 0 (the bank adds accuracy beyond the prior) |
| R2 | Web of Science | CSLS (k = 10, uniform) vs raw | > 0 |
| R3 | MASSIVE Swahili | kNN smoothing + prior vs raw + prior | > 0 |
| R4 | MTOP English | raw + prior vs raw | > 0 (the train prior alone helps) |
| R5 | MTOP English | kNN smoothing + prior vs raw + prior | CI within ±2 points (the bank adds nothing beyond the prior) |

Secondary (descriptive, no test): on MASSIVE Swahili the R3 gain is larger for Jev and OpenAI than for Gemini.

Cost cap: the pilot's remaining budget (pilot cap $3 in all; $1.44 spent before this step). Expected about $0.75.
