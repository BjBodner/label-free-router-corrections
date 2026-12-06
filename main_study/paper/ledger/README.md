# Prediction ledger

`predictions.csv` has one row per prediction or reported analysis in the paper. It is the
source for the ledger table in the appendix (`paper/latex/tables/app_ledger.tex`, `\label{tab:ledger}`), the
"Ledger rows" column of the evidence-at-a-glance table (`tab_glance.tex`) and the
`ledger_n_*_data` count macros in `paper/latex/numbers.tex`.

## Columns

| Column | Meaning |
|---|---|
| `row` | `claim.row`, unique. Claims 1–9 follow the evidence-at-a-glance table (see below). Claim 9 (added 2026-12-04) holds the later models on development splits (2026 open encoders, open and API decision models; post hoc (dev), no prediction). Claim 10 holds everything that does not support one of the nine claims (Phase 1 gate, H5, E-H5, An3, the option-text analysis, and the post hoc references added in the figure review); it was claim 9 before 2026-12-04. |
| `registered_id` | The identifier as it was hashed or committed (H1, E2.1, R3, T4, C1 ...). Post hoc rows use the analysis name from the design notes (An2, An13 ...) or the robustness item, e.g. `(iii)`. LEDGAR's C1, C2 and M1 are called L1–L3 in the paper text. |
| `family` | Extra column: the pre-registration document or study the row belongs to (prereg-v1, credibility E2, review_v2 banks, LEDGAR test pre-registration ...). |
| `statement` | The prediction or analysis in one sentence, paraphrased from the source document. |
| `tier` | `C`, `F`, `X` or `P` (see below). |
| `deviation` | `yes` if the row was carried out differently from its written plan (see the deviations table, `app_deviations.tex`), else `no`. |
| `source_doc` | The file that states the prediction, or the results file for post hoc rows. Paths are relative to this repository; `hub-options ...` paths are in the decision-API harness repository (`C:\repos\hub-options`). |
| `hash_or_commit` | The commit and/or hash list that fixed the prediction before its run. `none (post hoc)` for post hoc rows. |
| `timing` | `before freeze` (in the prereg-v1 freeze), `after freeze before run` (hashed or committed after the main freeze but before the data were run), `post hoc`. |
| `result_key` | The `\nv` key in `paper/latex/numbers.tex` that carries the row's main number. Every key exists; `make_paper_numbers.py` checks this. Row 3.3 (the pre-specified primary-metric slope) has no single number and uses `none`. |
| `verdict` | `supported`, `not supported`, `descriptive` (no directional prediction, or reported without a verdict) or `withdrawn` (the analysis was found after the run not to test what it claimed; the row stays, with `deviation = yes` and the reason in `notes`). |
| `section` | The paper section(s) that report the row, as `sec:`/`app:` labels. The tables turn these into `\cref`. |
| `notes` | Extra column: mapping decisions, caveats, cross-references. |

## Tiers

- `C` confirmatory (16 rows): the Phase 1 gate and hypotheses H1–H9 in the prereg-v1 freeze (tag `prereg-v1`, commit 97d11dd, `prereg/FROZEN.sha256`), plus the held-out test confirmations pre-registered in the hub-options harness: WoS C1/C2 (5249170, analysis script 24b36e2) and LEDGAR C1/C2/M1 (a9ae579, sign-off d556e74, results b9ff945).
- `F` pre-specified follow-up or pre-specified descriptive analysis (14 rows): the extension follow-ups P1–P3 and the paired contrast (`prereg/EXTENSION.sha256`, commits cabba85 and a67dc86), the Arm B follow-up B1–B4 (`prereg/ARMB.sha256`, committed in 119ff30) and the descriptive analyses that prereg-v1 named in advance (McNemar centring results, cold start, primary-metric slope).
- `X` exploratory, with the prediction hashed or committed before the run (67 rows): credibility E1–E4 (97e991b), review_v1 (86380a9), review_v2 (4d26c9f), review_v8 D9 and S6 (hashed in `research_notes/review_v8/FROZEN.sha256` before the run, not committed: DESIGN.md 6555d77c…, experiments.py 21defd9d…), the extension test addendum (453b4f9), reject-option T1–T5 (ab4543b) and the development-split hub-options pre-registrations (R1–R5 9008422; WoS more models G1/G2 1cd4ef1). The few `X` rows with verdict `descriptive` are analyses that these documents set out to report without a directional prediction.
- `P` post hoc or unplanned: analyses run after seeing the data, with no prediction on record, including every dev-split result without a hashed prediction (the paper calls these "post hoc (dev)"; "exploratory" is kept for `X`). They never carry a supported or not-supported verdict.

The paper prints these as ● ◐ ◇ ○ (`\tierC`, `\tierF`, `\tierX`, `\tierP` in `main.tex`). A deviation adds ‡ (`\tierD`).

## Verdict mapping

- An equivalence or non-inferiority prediction that held (R5, LEDGAR C1) is recorded as `supported`.
- B3 and B4, frozen as "partly supported", are recorded as `not supported`; the row notes give the detail.
- A pre-specified analysis with no directional prediction is `descriptive`, whatever its tier.
- `withdrawn` (2026-12-04): E-null-1 and E-null-2 (rows 1.2, 1.3). On balanced test sets the ratio of the observed busiest ratio r to the confusion-preserving null equals 2r/(r+1), a transform of r, so the two predictions add no evidence beyond r. Their frozen verdict was `supported`; they are kept, marked `withdrawn` and `deviation = yes`, and counted neither as supported nor as tested. E-null-3 (N5 skewness, row 1.4) is unaffected.

## Deviation rule

`deviation = yes` when the analysis as run differs from its written plan in its rule, statistic, threshold, data or stopping point, whether the change was made before or after the run. There are 16 such rows: H1 (tie rule), H3 (statistic), H4 (tightened threshold), H9 (rule fixed after the main results), E1, E2.1, E2.2, E2.3, the three LEDGAR rows (Jev's spend cap stopped the run at 903 of 1,000 queries; a rerun reused the cache to finish), the two withdrawn E-null rows and D9-1 to D9-3 (estimator: cross-fitting chosen in the hashed design before the run instead of the setup's averaged-unit version, which would keep the shared noise; rows 3.11–3.13). Each one has a row in `app_deviations.tex`.

## How the rows were built

The rows were transcribed from the design and pre-registration notes listed in `source_doc`, and the verdicts from the matching `verdicts.json` / results files. Nothing was inferred beyond those documents. Exclusions: the M0–M6 mechanism notes (covered by T1–T5 rows) and the WoS rescore S1, which was not run.

## Regenerating

1. Edit `predictions.csv`.
2. `python paper/scripts/make_paper_numbers.py` validates the CSV (tiers, verdicts, unique rows, every `result_key` defined) and writes the `ledger_n_*_data` counts to `numbers.tex`.
3. `python paper/scripts/make_appendix_tables.py` regenerates `tab_glance.tex`, `app_ledger.tex`, `app_deviations.tex` and `app_robustness.tex` in `paper/latex/tables/`.

Use the project venv (`C:/Users/user/.venvs/hubness/Scripts/python.exe`) on Windows.
