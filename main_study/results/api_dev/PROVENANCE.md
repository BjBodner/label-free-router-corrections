# results/api_dev: decision models off the ceiling (EXPLORATORY on dev splits; WoS test split CONFIRMATORY, see below)

These are read-only copies of result files from the sibling autoresearch harness `C:\repos\hub-options`. They were copied on 2026-12-03 so that `paper/scripts/make_paper_numbers.py` (keys `dapi_*`) and `paper/scripts/make_fig_api_dev.py` read them from this repository. No test split was scored for the files in the first table. Narrative: `C:\repos\hub-options\docs\phase0_log.md`, iterations 8–15.

| File here | Source in hub-options | Last commit touching the source |
|---|---|---|
| arm_b_dev.csv, arm_b_dev_{banking77,hwu64,massive_en}.csv | results/decision/ (iterations 8–9) | 7e5968d, d307108 |
| arm_b_imbalance.csv, arm_b_all_methods.csv | results/decision/ (iterations 10–11) | 8a194a5 |
| unsat_screen.csv, unsat_corrections.csv, unsat_verdict.csv | results/unsat_pilot/{screen,corrections,verdict}.csv (iterations 13–14) | 9008422 / 5592bb4 |
| unsat_replication.csv | results/unsat_pilot/replication.csv (iteration 15; pre-registration docs/unsat_replication_prereg.md, committed 9008422 before any replication call) | 5592bb4 |
| cross_pair.csv | OneDrive research_notes/api_unsat/cross_pair.py (POST HOC, written after the results were seen) | this repository |

SHA-256 at copy time:

```
8ae7fb3ae8175135e2e3954f0971dbc836c6d7030f82beae7e7fca0d4ea570de  arm_b_all_methods.csv
b17f641e29de18e519779350945ab5db7e43153929e169e92cf2ea6cc8c78b53  arm_b_dev.csv
0a81e8b91c0c6bb0ad3574b65b6a54d205239cde56bb51dd1f96ea095cdb3ac1  arm_b_dev_banking77.csv
5d48cd7903548d1317babb7c78e1934a6bf798b7b16e2d00b195e2f42278bc35  arm_b_dev_hwu64.csv
7b2aff3289bd09b0bde4ae95413eb33a63c95521acaca6f74344ab1da30b4400  arm_b_dev_massive_en.csv
e710f8d5f7bc6c5c3993d75e99f66dd1065e7c046cbe3aa6082d83b689965a97  arm_b_imbalance.csv
e6950e4da6b5ede99b57b6e581b0df915b0928ef24aba49daf7b08b323a29f0f  cross_pair.csv
f0b6b9fd5ec1399f6cab1a4e931c747461c73e2e1dc4bc56d74933022171ae7a  unsat_corrections.csv
c8ffbc127d8ab89c400e0e1c940644c1c4c3cf1251d5ddde00990d540c012507  unsat_replication.csv
1f247d8952fde2c2bdbcb36636f4a8940c5e5b4d3abdc03afd7f6ea9cc62bc66  unsat_screen.csv
ec9e5db159c3f707c666b77fe25aa8000df0d72a6c36ee1a990a61f4a5919c95  unsat_verdict.csv
```

## Web of Science test split and more decision models (added 2026-12-03)

The WoS test-split run is **CONFIRMATORY** under its own pre-registration (hub-options `docs/wos_test_prereg.md`, signed off by Benjy and committed 5249170 before any test call; frozen analysis `scripts/wos_test_confirm.py`, 24b36e2, rehearsed on dev; deviations: none). It is separate from the paper's `prereg-v1`. The four-model generalisation is on the **dev** split, with predictions fixed before any call (`docs/wos_more_models_prereg.md`, 1cd4ef1); that file calls its status exploratory. Narrative: `docs/phase0_log.md`, iterations 16–17.

| File here | Source in hub-options | Last commit touching the source |
|---|---|---|
| wos_test_confirm.csv | results/wos_test/confirm_test.csv (C1 = R1, C2 = R2 on the test split; 1,000 queries per API) | 4905eda |
| wos_test_rehearsal_dev.csv | results/wos_test/rehearsal_dev.csv (the frozen script on dev 600–1199; reproduces the replication) | 24b36e2 |
| wos_more_models_pooled.csv, wos_more_models_per_model.csv | results/wos_more_models/{pooled,per_model}.csv (G1/G2 pooled over 4 new models; per model for all 7, the original 3 on dev) | 6447a43 |

SHA-256 at copy time:

```
aaf35a636e33b5a7e0ddd6e8cc8d94a88a161d218aa5d4beb96b6e042f6ebd7d  wos_test_confirm.csv
1ffc2cc72136e916ced12b4d9e6e8eb59585f06ea428fbbacb0d40c7fe33f06c  wos_test_rehearsal_dev.csv
ee9769cddb63402c56d366185992dca444342257d2b9f32ec0d56c71f03cc1d7  wos_more_models_pooled.csv
927911c65a6c90523dd76a303db5ba95504e62f4415441f7c65653d18bc59295  wos_more_models_per_model.csv
```

## Query-clustered bootstrap for C1, C2, G1, G2 (added 2026-12-03; POST HOC sensitivity)

Requested by the paper review (round 3). Written after the results were seen. Each resample draws distinct queries
with replacement and carries all of that query's API rows together. Point estimates equal the primary analysis.
The pre-registered intervals remain the confirmatory result.

| File here | Source in hub-options | Commit |
|---|---|---|
| wos_clustered_bootstrap.csv | results/wos_test/clustered_bootstrap.csv (scripts/wos_clustered_bootstrap.py; columns diff, clu_lo, clu_hi, prereg_lo, prereg_hi, n_queries, n_pairs; ids C1, C2, G1, G2) | 1c623f4 |

```
863a157e59141480a897ddb715d438a516b3b4230da2e76b936b35c3ac2ec280 *wos_clustered_bootstrap.csv
```

## LEDGAR test split: pre-registered boundary test (added 2026-12-04)

**CONFIRMATORY** under its own pre-registration (hub-options `docs/ledgar_test_prereg.md`). The design, predictions
and frozen analysis `scripts/ledgar_test_confirm.py` were committed in a9ae579 before any LEDGAR test call. The
sign-off line was committed in d556e74 (it cites Benjy's chat approval) before the test calls, and the results are in
b9ff945. C1: kNN smoothing + prior vs raw + prior, predicted equivalent to 0 within ±2 points. C2: CSLS (k = 10) vs
raw, predicted a loss. M1: the share of raw errors on the 10 most-picked options, predicted lower on LEDGAR test than on
WoS test for each API. One deviation: the Jev spend cap stopped the run at 903/1,000 queries, and a rerun with a new
cap reused the cached 903 and paid for the other 97 ($0.0086). Total $0.311. Narrative: `docs/phase0_log.md`
iteration 19.

| File here | Source in hub-options | Commit |
|---|---|---|
| ledgar_test_confirm.csv | results/ledgar_test/contrasts_test.csv (C1, C2; 1,000 test queries per API, bank 300) | b9ff945 |
| ledgar_test_mechanism.csv | results/ledgar_test/mechanism_test.csv (M1 per API; WoS columns from the WoS test run) | b9ff945 |
| ledgar_test_rehearsal_dev.csv | results/ledgar_test/contrasts_rehearsal_dev.csv (frozen script on the 600 LEDGAR dev queries) | a9ae579 |

```
47f41d5f11846cca118a4b269d9354e88d6be51c86f161ee07e69791c1f69489 *ledgar_test_confirm.csv
794b32179acd3b3e712f15f32136f2d95e2ac81adbec00c5bdf87cca90f7e0ec *ledgar_test_mechanism.csv
082004c5c70d964536f846d174b2d6a68245fe6c0a54c5b45df01d6a578b9f16 *ledgar_test_rehearsal_dev.csv
```
