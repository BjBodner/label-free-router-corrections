# Label-Free Corrections for Embedding Routers and Decision Models: code and results

Code, configurations, pre-registration documents and fine-grained results for the paper *Label-Free Corrections
for Embedding Routers and Decision Models*. Every number in the paper is generated from the files here by
`main_study/paper/scripts/make_paper_numbers.py`, which writes `main_study/paper/latex/numbers.tex`; each entry
there names the result file it came from.

**Paper:** Benjamin Jacob Bodner, *Label-Free Corrections for Embedding Routers and Decision Models*, submitted to
arXiv (cs.LG; cs.CL, cs.IR) on 2026-12-10; the arXiv identifier will be added here once it is announced. The PDF
and the supplement are in `paper/`.

## Layout

| Folder | What it holds |
|---|---|
| `main_study/` | The pre-registered study: 4 intent datasets (CLINC150, BANKING77, HWU64, MASSIVE-en), 5 open encoders, 3 embedding APIs, 7 pre-registered corrections plus the exploratory ones, the decision-API study (Arm B), the follow-up and every credibility analysis. |
| `paper/` | The paper: arXiv build (`label_free_corrections_arxiv.pdf`, the version submitted to arXiv), supplementary material (`label_free_corrections_supplementary.pdf`: prediction ledger, every-pair table, deviations, exploratory studies, hash lists, and every correction on every model in Tables S4-S6) and the anonymised TMLR submission build. |
| `later_models/` | The separate harness for the later models (open encoders released in 2026, open-weight and hosted decision models), run post hoc on development splits, plus the pre-registered WoS and LEDGAR test runs. |

### `main_study/`

| Path | Contents |
|---|---|
| `PREREGISTRATION.md`, `prereg/` | The frozen pre-registration (git tag `prereg-v1` in the original repository), the hash lists (`FROZEN.sha256`, `EXTENSION.sha256`, `ARMB.sha256`) and the execution log. |
| `hubharness/` | Data loading, embedding cache, the corrections (`corrections.py` frozen; `corrections_ext.py` exploratory, including kNN smoothing; `corrections_x5.py` the LAME, label-spreading and T3A baselines), metrics, statistics and the deterministic runner. |
| `configs/` | One YAML per phase (`phase1.yaml` is the main grid). |
| `scripts/` | Runners and analyses (`ext_*.py` follow-up, `x5_*.py` neighbourhood baselines, `reject_*.py` out-of-scope study, `arm_b*` decision APIs). |
| `definitions/` | The option definitions used as option text (`name_def`). |
| `research_notes/<study>/` | Design, hashed predictions, code and results notes of each exploratory study (`extension`, `credibility`, `review_v1`, `review_v2`, `review_v8`, `x5_baselines`, `transfer`, `global_correction`, `hierarchical`, `reject_option`, `consolidated`, ...). |
| `paper/scripts/` | `make_paper_numbers.py` (results -> `numbers.tex`), the appendix-table generator and `mainfigs/` (the main-text figures: `python paper/scripts/mainfigs/fig2_headroom.py final`, likewise `fig3_skew.py`, `fig5_decision.py`). |
| `research_notes/figures_plan/scripts/` | Figure 1 (`fig1_alt_bars.py final`), the advice matrix (`fig1_advice.py final`) and the concept figure. |

### Fine-grained results (`main_study/results/`)

| Path | Granularity |
|---|---|
| `phase1/rows.csv` | One row per dataset × encoder × option text × K × option subset × correction, test split: accuracy, out-of-scope AUROC and absorption, concentration metrics (busiest option share, error share, pick skew), run time. |
| `phase1/analysis/kmax_tests.csv` | Every correction × encoder × dataset at the full option set: gain over raw with its 95% bootstrap interval, p-value and Holm-adjusted p-value. |
| `phase1/correct__<encoder>__<dataset>__<option text>__<correction>.npy` | Per-query correctness (boolean, test order) at the full option set: enough to recompute any paired test. |
| `phase2/`, `phase3/` | Hub analyses and deployment analyses (bank size, drift, cold start), with `verdicts.json` per hypothesis. |
| `ext_test/`, `ext_rehearsal/`, `ext_datasets/` | Follow-up corrections (kNN smoothing, prototype refinement) on test and validation, dedup check, extra datasets. |
| `x5/` | kNN smoothing against LAME, label spreading and T3A: `selection.json` (validation grid), `rows.csv`, per-query `correct/*.npy`, `summary.json`. |
| `x5/` (extension) | T3A on the embedding APIs (`api_rows.csv`, per-query `api_correct/*.npy`) and under controlled Zipf skew (`skew.csv`, per seed), scored in `ext_summary.json`; T3A on the decision models, copied from `later_models/results/decision/` (`decision_t3a*.{csv,json}`). |
| `credibility/`, `review_v1/`, `review_v2/`, `review_v8/` | Credibility and additional exploratory analyses (controlled skew, placebo and planted hubs, labelled baselines, other banks, calibrated prior control, headroom regressions). |
| `reject_test/` | Out-of-scope rejection mechanisms (scores per mechanism and encoder). |
| `arm_b/`, `api_dev/`, `arm_a/` | Hosted decision models: `arm_b/<provider>/<dataset>__K<K>__s<seed>.jsonl` holds every per-query response, `cells.csv` and `verdicts.json` the scored cells; `arm_a/` the embedding-API cost logs. |
| `consolidated/all_results_long.csv` | All studies in one long table: model, dataset, K, split, n, technique, accuracy, gain in points, source file. |

### Fine-grained results (`later_models/results/`)

| Path | Granularity |
|---|---|
| `dev2026_intent/<hash>/`, `dev2026_topic/<hash>/`, `dev2026_h27/<hash>/` | 2026 encoders on dev splits: `cells.csv` (model × dataset × K × correction), `slopes.csv`, `tests__*.csv` per model and dataset, per-query correctness `correct__*.npz`, and the exact config with its hash (`manifest.json`). |
| `decision/` | Decision models with every probability-space technique (`full_dev_all_methods.csv`, `arm_b_*.csv`); T3A in probability space (`t3a_decision.csv`, `t3a_decision_summary.json`; pre-registration `docs/t3a_decision_prereg.md`). |
| `skew_dev/` | Controlled Zipf skew on dev for the prior-aware methods. |
| `wos_test/`, `ledgar_test/`, `wos_more_models/` | Pre-registered test-split runs on Web of Science and LEDGAR (pre-registrations in `docs/`). |

## Reproducing

Python 3.12, CPU only for the main study.

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd main_study
python -m pytest -q tests
python -m hubharness.run configs/phase1.yaml          # main grid (embeds and caches on first run)
python scripts/analyse.py results/phase1
python scripts/x5_select.py && python scripts/x5_test.py   # neighbourhood baselines
python scripts/x5_skew.py api && python scripts/x5_skew.py skew && python scripts/x5_skew.py score   # T3A: APIs, skew
(cd ../later_models && python scripts/t3a_decision.py)   # T3A on the decision models (cached outputs)
python paper/scripts/make_paper_numbers.py           # every number in the paper
```

The embedding APIs and hosted decision models need keys (see `later_models/.env.example`); their responses are
included, so the scoring scripts run without them. Datasets are loaded from the Hugging Face Hub.

## Evidence tiers

Results are labelled in the paper as confirmatory (pre-registered), pre-specified follow-up, exploratory with the
prediction hashed before running, or post hoc. The hash lists in `main_study/prereg/` and in each
`research_notes/<study>/` folder fix the design of each tier before its run.

## Provenance

This repository is a snapshot of the study's two working repositories, assembled on 2026-12-05 and updated on 2026-12-06 and 2026-12-10: `main_study/` from
the study repository and `later_models/` from the later-model harness. Commits named in the paper (for example
`prereg-v1` = `97d11dd`) are commits of those working repositories. The SHA-256 hash lists in `main_study/prereg/`
and `main_study/research_notes/*/` let you check that the frozen files here are the ones that were hashed.
