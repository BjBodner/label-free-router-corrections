# results/review_v8 provenance

Written by `research_notes/review_v8/experiments.py provenance`. EXPLORATORY (see `research_notes/review_v8/DESIGN.md`). sha256 of every output file:

| file | sha256 | bytes |
|---|---|---|
| `d9/coefs.csv` | `850b5524d19a5b17199e965a524be96999abdb28f64a70713612f090d1b47b30` | 17311 |
| `d9/repro.csv` | `60cede9d6bdaae84a8490fd2ca3bf888540907d783320bffb01da761a1a14ab5` | 1602 |
| `d9/units.csv` | `5eba570d4fb8f5f1ed44d853835274d9674ab6b944339e34018e22fbf69260c2` | 1900153 |
| `d9_run.log` | `512778ae2e212083ef94786ce78945cf869ad78b28e0983e120b58d2fee7692f` | 1075 |
| `s6/cells.csv` | `222ccf9cf269032ef26ae87871565cf0c6c533a27229edbad7e9dbf8a5bef3d5` | 9502 |
| `s6/per_encoder.csv` | `91bcf150144aaf6a6a7caf3092655a5c9a34f4ff90cba5b7f01689c43692a4fc` | 50599 |
| `s6/priors.csv` | `30bc009b9af911b9a460df3ad298eab54b6276fd57fb5266dfb06594eb2dd11e` | 87096 |
| `s6/runs.csv` | `8728d4eeab6bd630d502b03cdd1546f8e209ed02a4c58d8d83187c1cabdcdde8` | 115363 |
| `s6_run.log` | `f63f3d3a554c4aa1a47e5bace4b852117e1e0581946be104e4377c103364ea94` | 2140 |
| `score_attempt1_hashes.txt` | `fd1e7cd5057016dfc77d55806c6a08d24e7e89aa34f767a697e95ee352e2721b` | 395 |
| `score_run.log` | `4f8cbd6a63ba137697a796331ab2c546d92439dd45154fbfcd9a107563e4ed12` | 10145 |
| `verdicts.json` | `9c28a9a96fee136e3ee58e23f0d8dce395516f2f26ec9de810e138407f84922a` | 7922 |

Notes:
- Analysis code: `research_notes/review_v8/experiments.py` (sha256 21defd9d91c054b0cda6e5192ef0939db6f32e1d5e848d9a5f13729c6cfa0366,
  unchanged since `FROZEN.sha256`). Verdicts written by `research_notes/review_v8/score_fix.py`
  (fb081ebe320cb3240b65ea759a72e8b30bef9d76e8c8a06efba672358905eca7; see DESIGN.md dated note 2026-12-05).
- `score_attempt1_hashes.txt` holds the hashes taken after the failed first scoring attempt. `d9/coefs.csv`, `d9/repro.csv`,
  `d9/units.csv` and `s6/priors.csv` are unchanged since then. `s6/runs.csv` gained the `gain_pts` column during scoring.
- Column documentation: `research_notes/review_v8/DESIGN.md` ("Outputs") and the column guide below.

Column guide:
- `d9/units.csv`: one row per dataset x encoder x K x subset x correction. `n_full`/`n_A`/`n_B` = scored in-scope test
  queries in the subset and in each hash half. `corr_acc_*`/`raw_acc_*` = accuracy (0-1) on full/A/B. `log2K`.
  `raw_err_*` = 100(1 - raw_acc_*). `gain_*` = 100(corr_acc_* - raw_acc_*). `raw_err_avg`, `gain_avg` = means over the
  halves (the literal `avg_unit` estimator).
- `d9/coefs.csv`: correction, dataset, estimator (crossfit | same_half | dir_AB | dir_BA | avg_unit), term
  (raw_err | log2K), n_units, estimate, ci_lo/ci_hi (bootstrap 2.5/97.5 percentiles, 2,000 reps), boot_mean, boot_sd.
- `d9/repro.csv`: same-half coefficients (mine, statsmodels, the source `headroom_vs_k.csv`).
- `s6/runs.csv`: dataset, encoder, s, seed, T_cal, method (raw | sinkhorn_uniform | sinkhorn+{est,bbse,mlls,oracle} |
  calprior+{est,bbse,mlls,oracle}), accuracy (0-1), gain_pts (vs raw, same draw).
- `s6/priors.csv`: one row per draw x estimator. tv = TV(pi_hat, pi). max_share_hat/true. n_below_floor.
  bbse_n_negative_clipped, em_iters, em_converged (only for their estimator). T_cal, bcts_a, bcts_bias_sd,
  bcts_success, bcts_nit, bcts_nll.
- `s6/cells.csv` (dataset x s) and `s6/per_encoder.csv` (dataset x s x encoder): method, family, estimator,
  mean_acc_pts, mean_gain_pts, oracle_gain_pts, keep_share (mean gain / oracle mean gain, NaN if the oracle gain is
  <= 0), mean_tv, n_draws.
- `*_run.log`: run and scoring logs with UTC start and end stamps.
