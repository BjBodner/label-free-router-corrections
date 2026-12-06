# X5-ext: T3A on the API encoders and under controlled skew (exploratory, prediction hashed)

Written 2026-12-05, after the X5 test run (`results/x5/summary.json`: T3A +7.88 over raw vs kNN smoothing +5.89 on
the 20 open pairs) and before any run below. Benjy approved ("yes") running T3A through the controlled skew study and
on the embedding-API encoders. Hashed in `research_notes/x5_baselines/X5_EXT.sha256` before the run.

Settings are the ones X5 selected on validation; nothing is re-tuned: `x5_t3a` (cIS base, all supports) and
`x5_t3a_rawbase` (raw-cosine softmax base, M = 20). kNN smoothing (α = 0.5) is the reference.

## A. API encoders (test split, full set, `name_def`)

OpenAI text-embedding-3-large and -small and gemini-embedding-2, 4 datasets (12 pairs), cached embeddings, same code
path as `scripts/x5_test.py`. Raw and kNN smoothing must reproduce `results/phase1` and `results/ext_test` exactly.

| ID | Prediction |
|---|---|
| XA1 | T3A's mean gain over raw on the 12 API pairs exceeds kNN smoothing's. |
| XA2 | T3A is significantly worse than kNN smoothing (McNemar, Holm over 12) in no API pair. |

## B. Controlled skew (the E3 study, `research_notes/credibility/e3_zipf.py`)

Same samples as E3: CLINC150 and BANKING77, the 5 open encoders, Zipf exponent s ∈ {0, 0.5, 1, 1.5}, 3 seeds, bank of
2,000 and test queries drawn under the same prior (same random generator calls, so raw and kNN smoothing must reproduce
`results/credibility/e3/*.csv` exactly). Script `scripts/x5_skew.py` → `results/x5/skew.csv`, `skew_summary.json`.

| ID | Prediction |
|---|---|
| XS1 | At s = 0, T3A (cIS base) gains over raw on both datasets, and more than kNN smoothing. |
| XS2 | At s = 1.5, T3A (cIS base) is below raw on both datasets: its pseudo-labels come from the balancing cIS. |
| XS3 | At s = 1.5, T3A with the raw base loses less than T3A with the cIS base on both datasets. |

Gains are means over encoders and seeds, in points over raw. Whatever the outcome, the paper reports T3A's skew curve
next to kNN smoothing's.
