# Summary of captured outputs (EXPLORATORY; validation half B; name_def)

## 1. Accuracy (%) at K_max, half B

### clinc150

| method | bge-large | bge-small | e5-large | gte-large | modernbert | mean |
|---|---|---|---|---|---|---|
| mix_cis_ot | 90.1 | 84.3 | 83.7 | 87.9 | 84.7 | 86.2 |
| sinkhorn | 90.2 | 84.5 | 83.5 | 88.3 | 84.3 | 86.1 |
| hcis | 88.9 | 84.9 | 83.9 | 87.7 | 83.7 | 85.8 |
| cis | 89.1 | 84.2 | 82.9 | 87.5 | 83.9 | 85.5 |
| abl_nest_all_off | 89.1 | 84.2 | 82.9 | 87.5 | 83.9 | 85.5 |
| cis_optbeta | 88.9 | 84.3 | 83.3 | 87.4 | 83.1 | 85.4 |
| hcis_domain | 88.6 | 83.4 | 83.7 | 87.4 | 83.7 | 85.4 |
| abl_L1_centre_only | 88.5 | 83.8 | 83.1 | 86.8 | 83.5 | 85.1 |
| mp_z | 88.2 | 83.8 | 83.1 | 87.1 | 83.5 | 85.1 |
| abl_L3_bank_only | 88.7 | 83.8 | 83.4 | 87.1 | 81.6 | 84.9 |
| abl_L2_beta_only | 88.5 | 83.8 | 82.4 | 86.1 | 83.5 | 84.9 |
| raw | 87.3 | 78.9 | 79.8 | 83.9 | 79.7 | 81.9 |
| abl_hard_routing | 83.7 | 80.1 | 77.7 | 83.4 | 80.9 | 81.1 |

### banking77

| method | bge-large | bge-small | e5-large | gte-large | modernbert | mean |
|---|---|---|---|---|---|---|
| sinkhorn | 80.1 | 77.5 | 72.9 | 76.7 | 73.7 | 76.2 |
| hcis | 79.9 | 77.1 | 73.9 | 75.5 | 73.7 | 76.0 |
| mix_cis_ot | 79.9 | 76.7 | 72.3 | 76.3 | 73.7 | 75.8 |
| abl_L1_centre_only | 79.1 | 76.7 | 72.3 | 75.9 | 74.5 | 75.7 |
| cis | 79.3 | 76.9 | 72.5 | 76.1 | 72.9 | 75.5 |
| abl_nest_all_off | 79.3 | 76.9 | 72.5 | 76.1 | 72.9 | 75.5 |
| abl_L2_beta_only | 78.9 | 77.1 | 72.9 | 74.3 | 74.3 | 75.5 |
| abl_L3_bank_only | 79.3 | 75.5 | 72.1 | 75.3 | 74.1 | 75.3 |
| cis_optbeta | 78.7 | 74.7 | 72.5 | 74.3 | 72.9 | 74.6 |
| mp_z | 77.5 | 74.1 | 71.9 | 73.9 | 72.5 | 74.0 |
| raw | 79.7 | 72.3 | 66.7 | 74.3 | 73.1 | 73.2 |
| abl_hard_routing | 76.5 | 73.1 | 69.9 | 70.5 | 72.5 | 72.5 |

## 2. Secondary metrics at K_max (mean over 5 encoders)

| dataset | method | busiest_ratio | top_err_share | pick_skew | oos_auroc |
|---|---|---|---|---|---|
| banking77 | abl_L1_centre_only | 2.638 | 0.343 | 0.872 |  |
| banking77 | abl_L2_beta_only | 2.577 | 0.316 | 0.875 |  |
| banking77 | abl_L3_bank_only | 2.393 | 0.282 | 0.848 |  |
| banking77 | abl_hard_routing | 2.516 | 0.315 | 0.872 |  |
| banking77 | abl_nest_all_off | 2.516 | 0.315 | 0.802 |  |
| banking77 | cis | 2.516 | 0.315 | 0.802 |  |
| banking77 | cis_optbeta | 2.424 | 0.289 | 0.885 |  |
| banking77 | hcis | 2.424 | 0.300 | 0.834 |  |
| banking77 | mix_cis_ot | 2.485 | 0.286 | 0.828 |  |
| banking77 | mp_z | 2.393 | 0.307 | 0.848 |  |
| banking77 | raw | 3.436 | 0.373 | 1.349 |  |
| banking77 | sinkhorn | 2.393 | 0.262 | 0.750 |  |
| clinc150 | abl_L1_centre_only | 2.340 | 0.272 | 0.379 | 0.951 |
| clinc150 | abl_L2_beta_only | 2.260 | 0.276 | 0.379 | 0.948 |
| clinc150 | abl_L3_bank_only | 2.200 | 0.281 | 0.478 | 0.950 |
| clinc150 | abl_hard_routing | 2.440 | 0.296 | 0.590 | 0.871 |
| clinc150 | abl_nest_all_off | 2.200 | 0.258 | 0.362 | 0.951 |
| clinc150 | cis | 2.200 | 0.258 | 0.362 | 0.953 |
| clinc150 | cis_optbeta | 2.200 | 0.271 | 0.528 | 0.944 |
| clinc150 | hcis | 2.000 | 0.256 | 0.387 | 0.950 |
| clinc150 | hcis_domain | 2.740 | 0.267 | 0.854 | 0.949 |
| clinc150 | mix_cis_ot | 1.900 | 0.220 | 0.234 | 0.942 |
| clinc150 | mp_z | 2.300 | 0.273 | 0.538 | 0.938 |
| clinc150 | raw | 2.880 | 0.320 | 0.647 | 0.944 |
| clinc150 | sinkhorn | 1.780 | 0.195 | 0.139 | 0.932 |

## 3. Paired comparison with cIS at K_max (accuracy points; bootstrap 95% CI; exact McNemar)

| dataset | encoder | method | diff_vs_cis | lo | hi | mcnemar_p | n_won | n_lost |
|---|---|---|---|---|---|---|---|---|
| banking77 | bge-large | abl_L1_centre_only | -0.199 | -1.59 | 1.39 | 1 | 7 | 8 |
| banking77 | bge-small | abl_L1_centre_only | -0.199 | -1.39 | 1.2 | 1 | 5 | 6 |
| banking77 | e5-large | abl_L1_centre_only | -0.199 | -1.39 | 0.996 | 1 | 5 | 6 |
| banking77 | gte-large | abl_L1_centre_only | -0.199 | -1.39 | 1.2 | 1 | 5 | 6 |
| banking77 | modernbert | abl_L1_centre_only | 1.59 | 0.398 | 2.99 | 0.0386 | 10 | 2 |
| clinc150 | bge-large | abl_L1_centre_only | -0.6 | -1.2 | 0.0667 | 0.108 | 8 | 17 |
| clinc150 | bge-small | abl_L1_centre_only | -0.4 | -1.13 | 0.4 | 0.362 | 12 | 18 |
| clinc150 | e5-large | abl_L1_centre_only | 0.2 | -0.535 | 1 | 0.728 | 18 | 15 |
| clinc150 | gte-large | abl_L1_centre_only | -0.667 | -1.27 | -0.0667 | 0.0525 | 6 | 16 |
| clinc150 | modernbert | abl_L1_centre_only | -0.333 | -0.935 | 0.267 | 0.405 | 9 | 14 |
| banking77 | bge-large | abl_L2_beta_only | -0.398 | -1.39 | 0.398 | 0.688 | 2 | 4 |
| banking77 | bge-small | abl_L2_beta_only | 0.199 | -0.797 | 1.2 | 1 | 4 | 3 |
| banking77 | e5-large | abl_L2_beta_only | 0.398 | -0.797 | 1.79 | 0.774 | 7 | 5 |
| banking77 | gte-large | abl_L2_beta_only | -1.79 | -3.19 | -0.598 | 0.0225 | 2 | 11 |
| banking77 | modernbert | abl_L2_beta_only | 1.39 | 0.199 | 2.59 | 0.0654 | 9 | 2 |
| clinc150 | bge-large | abl_L2_beta_only | -0.6 | -1.4 | 0.133 | 0.188 | 14 | 23 |
| clinc150 | bge-small | abl_L2_beta_only | -0.4 | -1.2 | 0.4 | 0.405 | 15 | 21 |
| clinc150 | e5-large | abl_L2_beta_only | -0.467 | -1.34 | 0.4 | 0.382 | 20 | 27 |
| clinc150 | gte-large | abl_L2_beta_only | -1.4 | -2.2 | -0.667 | 0.000508 | 7 | 28 |
| clinc150 | modernbert | abl_L2_beta_only | -0.333 | -1.2 | 0.667 | 0.568 | 22 | 27 |
| banking77 | bge-large | abl_L3_bank_only | 0 | -1.79 | 1.79 | 1 | 11 | 11 |
| banking77 | bge-small | abl_L3_bank_only | -1.39 | -2.99 | 0.204 | 0.189 | 7 | 14 |
| banking77 | e5-large | abl_L3_bank_only | -0.398 | -2.19 | 1.2 | 0.815 | 8 | 10 |
| banking77 | gte-large | abl_L3_bank_only | -0.797 | -2.59 | 0.996 | 0.503 | 8 | 12 |
| banking77 | modernbert | abl_L3_bank_only | 1.2 | -0.199 | 2.79 | 0.18 | 10 | 4 |
| clinc150 | bge-large | abl_L3_bank_only | -0.467 | -1.6 | 0.6 | 0.47 | 31 | 38 |
| clinc150 | bge-small | abl_L3_bank_only | -0.4 | -1.53 | 0.735 | 0.572 | 36 | 42 |
| clinc150 | e5-large | abl_L3_bank_only | 0.533 | -0.733 | 1.73 | 0.475 | 52 | 44 |
| clinc150 | gte-large | abl_L3_bank_only | -0.4 | -1.47 | 0.6 | 0.532 | 29 | 35 |
| clinc150 | modernbert | abl_L3_bank_only | -2.27 | -3.47 | -1 | 0.000317 | 26 | 60 |
| banking77 | bge-large | abl_hard_routing | -2.79 | -5.38 | -0.199 | 0.0595 | 17 | 31 |
| banking77 | bge-small | abl_hard_routing | -3.78 | -6.98 | -0.797 | 0.0226 | 22 | 41 |
| banking77 | e5-large | abl_hard_routing | -2.59 | -5.58 | 0.398 | 0.124 | 24 | 37 |
| banking77 | gte-large | abl_hard_routing | -5.58 | -8.57 | -2.39 | 0.000756 | 19 | 47 |
| banking77 | modernbert | abl_hard_routing | -0.398 | -2.99 | 1.99 | 0.878 | 20 | 22 |
| clinc150 | bge-large | abl_hard_routing | -5.47 | -7 | -4 | 7.84e-12 | 33 | 115 |
| clinc150 | bge-small | abl_hard_routing | -4.13 | -5.67 | -2.47 | 1.68e-06 | 52 | 114 |
| clinc150 | e5-large | abl_hard_routing | -5.13 | -7 | -3.4 | 5.77e-08 | 62 | 139 |
| clinc150 | gte-large | abl_hard_routing | -4.07 | -5.54 | -2.67 | 1.37e-08 | 28 | 89 |
| clinc150 | modernbert | abl_hard_routing | -3 | -4.2 | -1.67 | 2.33e-05 | 33 | 78 |
| banking77 | bge-large | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| banking77 | bge-small | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| banking77 | e5-large | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| banking77 | gte-large | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| banking77 | modernbert | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| clinc150 | bge-large | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| clinc150 | bge-small | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| clinc150 | e5-large | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| clinc150 | gte-large | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| clinc150 | modernbert | abl_nest_all_off | 0 | 0 | 0 | 1 | 0 | 0 |
| banking77 | bge-large | cis_optbeta | -0.598 | -2.19 | 0.996 | 0.648 | 8 | 11 |
| banking77 | bge-small | cis_optbeta | -2.19 | -3.98 | -0.598 | 0.0192 | 4 | 15 |
| banking77 | e5-large | cis_optbeta | 0 | -1.79 | 1.79 | 1 | 11 | 11 |
| banking77 | gte-large | cis_optbeta | -1.79 | -3.79 | 0.199 | 0.122 | 9 | 18 |
| banking77 | modernbert | cis_optbeta | 0 | -1.2 | 0.996 | 1 | 4 | 4 |
| clinc150 | bge-large | cis_optbeta | -0.2 | -1 | 0.533 | 0.72 | 14 | 17 |
| clinc150 | bge-small | cis_optbeta | 0.0667 | -0.8 | 0.935 | 1 | 24 | 23 |
| clinc150 | e5-large | cis_optbeta | 0.4 | -0.6 | 1.4 | 0.504 | 31 | 25 |
| clinc150 | gte-large | cis_optbeta | -0.0667 | -0.867 | 0.8 | 1 | 20 | 21 |
| clinc150 | modernbert | cis_optbeta | -0.8 | -1.6 | -0.0667 | 0.0652 | 12 | 24 |
| banking77 | bge-large | hcis | 0.598 | -0.598 | 1.79 | 0.549 | 7 | 4 |
| banking77 | bge-small | hcis | 0.199 | -1.2 | 1.59 | 1 | 8 | 7 |
| banking77 | e5-large | hcis | 1.39 | -0.398 | 3.19 | 0.167 | 13 | 6 |
| banking77 | gte-large | hcis | -0.598 | -2.19 | 0.797 | 0.607 | 6 | 9 |
| banking77 | modernbert | hcis | 0.797 | -0.199 | 1.99 | 0.289 | 6 | 2 |
| clinc150 | bge-large | hcis | -0.2 | -1 | 0.6 | 0.743 | 17 | 20 |
| clinc150 | bge-small | hcis | 0.667 | -0.133 | 1.47 | 0.132 | 23 | 13 |
| clinc150 | e5-large | hcis | 1 | 0 | 2.07 | 0.0769 | 39 | 24 |
| clinc150 | gte-large | hcis | 0.2 | -0.535 | 0.933 | 0.72 | 17 | 14 |
| clinc150 | modernbert | hcis | -0.2 | -1.07 | 0.733 | 0.761 | 20 | 23 |
| clinc150 | bge-large | hcis_domain | -0.533 | -1.2 | 0.133 | 0.169 | 9 | 17 |
| clinc150 | bge-small | hcis_domain | -0.8 | -1.6 | 0 | 0.0652 | 12 | 24 |
| clinc150 | e5-large | hcis_domain | 0.867 | -0.0667 | 1.8 | 0.0919 | 32 | 19 |
| clinc150 | gte-large | hcis_domain | -0.0667 | -0.8 | 0.667 | 1 | 14 | 15 |
| clinc150 | modernbert | hcis_domain | -0.133 | -0.933 | 0.667 | 0.871 | 18 | 20 |
| banking77 | bge-large | mix_cis_ot | 0.598 | -0.199 | 1.79 | 0.453 | 5 | 2 |
| banking77 | bge-small | mix_cis_ot | -0.199 | -1.2 | 0.797 | 1 | 3 | 4 |
| banking77 | e5-large | mix_cis_ot | -0.199 | -1.6 | 1.2 | 1 | 7 | 8 |
| banking77 | gte-large | mix_cis_ot | 0.199 | -0.996 | 1.39 | 1 | 5 | 4 |
| banking77 | modernbert | mix_cis_ot | 0.797 | -0.199 | 1.99 | 0.289 | 6 | 2 |
| clinc150 | bge-large | mix_cis_ot | 1 | 0.467 | 1.6 | 0.000275 | 16 | 1 |
| clinc150 | bge-small | mix_cis_ot | 0.0667 | -0.6 | 0.8 | 1 | 13 | 12 |
| clinc150 | e5-large | mix_cis_ot | 0.867 | 0.133 | 1.6 | 0.0351 | 23 | 10 |
| clinc150 | gte-large | mix_cis_ot | 0.467 | -0.2 | 1.13 | 0.21 | 15 | 8 |
| clinc150 | modernbert | mix_cis_ot | 0.867 | 0.0667 | 1.67 | 0.047 | 25 | 12 |
| banking77 | bge-large | mp_z | -1.79 | -3.59 | 0 | 0.0784 | 6 | 15 |
| banking77 | bge-small | mp_z | -2.79 | -4.59 | -1.19 | 0.00661 | 5 | 19 |
| banking77 | e5-large | mp_z | -0.598 | -2.79 | 1.39 | 0.711 | 13 | 16 |
| banking77 | gte-large | mp_z | -2.19 | -4.38 | -0.199 | 0.0614 | 9 | 20 |
| banking77 | modernbert | mp_z | -0.398 | -1.79 | 0.996 | 0.791 | 6 | 8 |
| clinc150 | bge-large | mp_z | -0.933 | -1.93 | -0.132 | 0.0541 | 16 | 30 |
| clinc150 | bge-small | mp_z | -0.4 | -1.33 | 0.6 | 0.497 | 24 | 30 |
| clinc150 | e5-large | mp_z | 0.2 | -0.867 | 1.2 | 0.791 | 30 | 27 |
| clinc150 | gte-large | mp_z | -0.4 | -1.47 | 0.667 | 0.532 | 29 | 35 |
| clinc150 | modernbert | mp_z | -0.333 | -1.27 | 0.602 | 0.597 | 26 | 31 |
| banking77 | bge-large | raw | 0.398 | -1.79 | 2.59 | 0.864 | 18 | 16 |
| banking77 | bge-small | raw | -4.58 | -6.97 | -1.99 | 0.000431 | 9 | 32 |
| banking77 | e5-large | raw | -5.78 | -8.76 | -2.99 | 0.000204 | 15 | 44 |
| banking77 | gte-large | raw | -1.79 | -4.18 | 0.398 | 0.15 | 11 | 20 |
| banking77 | modernbert | raw | 0.199 | -2.19 | 2.59 | 1 | 19 | 18 |
| clinc150 | bge-large | raw | -1.87 | -3 | -0.867 | 0.00109 | 21 | 49 |
| clinc150 | bge-small | raw | -5.27 | -6.74 | -3.67 | 9.85e-12 | 30 | 109 |
| clinc150 | e5-large | raw | -3.07 | -4.47 | -1.6 | 2.33e-05 | 35 | 81 |
| clinc150 | gte-large | raw | -3.53 | -4.94 | -2.27 | 6.07e-08 | 22 | 75 |
| clinc150 | modernbert | raw | -4.2 | -5.73 | -2.87 | 2.55e-08 | 33 | 96 |
| banking77 | bge-large | sinkhorn | 0.797 | -0.598 | 2.19 | 0.424 | 9 | 5 |
| banking77 | bge-small | sinkhorn | 0.598 | -0.797 | 1.99 | 0.581 | 8 | 5 |
| banking77 | e5-large | sinkhorn | 0.398 | -1.39 | 2.2 | 0.832 | 12 | 10 |
| banking77 | gte-large | sinkhorn | 0.598 | -0.797 | 2.19 | 0.581 | 8 | 5 |
| banking77 | modernbert | sinkhorn | 0.797 | -0.398 | 2 | 0.344 | 7 | 3 |
| clinc150 | bge-large | sinkhorn | 1.07 | 0.4 | 1.73 | 0.00522 | 23 | 7 |
| clinc150 | bge-small | sinkhorn | 0.267 | -0.6 | 1.13 | 0.644 | 23 | 19 |
| clinc150 | e5-large | sinkhorn | 0.667 | -0.268 | 1.67 | 0.253 | 36 | 26 |
| clinc150 | gte-large | sinkhorn | 0.8 | 0 | 1.6 | 0.073 | 25 | 13 |
| clinc150 | modernbert | sinkhorn | 0.4 | -0.467 | 1.27 | 0.48 | 28 | 22 |

## 4. Pre-declared follow-up rule (DESIGN.md section 3)

| method | clinc150_mean | clinc150_wins | clinc150_worst | banking77_mean | banking77_wins | banking77_worst | a-c both datasets | a-c one dataset | d (hubness/OOS) |
|---|---|---|---|---|---|---|---|---|---|
| abl_L1_centre_only | -0.36 | 1 | -0.67 | 0.16 | 1.00 | -0.20 | no | 0 | no |
| abl_L2_beta_only | -0.64 | 0 | -1.40 | -0.04 | 3.00 | -1.79 | no | 0 | yes |
| abl_L3_bank_only | -0.60 | 1 | -2.27 | -0.28 | 2.00 | -1.39 | no | 0 | yes |
| abl_hard_routing | -4.36 | 0 | -5.47 | -3.03 | 0.00 | -5.58 | no | 0 | no |
| abl_nest_all_off | 0.00 | 5 | 0.00 | 0.00 | 5.00 | 0.00 | no | 0 | yes |
| cis_optbeta | -0.12 | 2 | -0.80 | -0.92 | 2.00 | -2.19 | no | 0 | yes |
| hcis | 0.29 | 3 | -0.20 | 0.48 | 4.00 | -0.60 | no | 0 | yes |
| hcis_domain | -0.13 | 1 | -0.80 |  |  |  | no | 0 | no |
| mix_cis_ot | 0.65 | 5 | 0.07 | 0.24 | 3.00 | -0.20 | no | 1 | no |
| mp_z | -0.37 | 1 | -0.93 | -1.55 | 0.00 | -2.79 | no | 0 | no |
| raw | -3.59 | 0 | -5.27 | -2.31 | 2.00 | -5.78 | no | 0 | no |
| sinkhorn | 0.64 | 5 | 0.27 | 0.64 | 5.00 | 0.40 | yes | 2 | no |

## 5. Diagnostics (cIS at K_max, half B)

| dataset | encoder | n_eval | cis_acc | bias_ceiling_acc | err_same_optkm | err_chance_optkm | err_same_bankconf | err_chance_bankconf | err_same_domain | err_chance_domain | n_err | ceiling_gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clinc150 | bge-small | 1500 | 84.2 | 85.7 | 51.5 | 8.1 | 71.3 | 13.4 | 53.6 | 9.4 | 237 | 1.5 |
| clinc150 | bge-large | 1500 | 89.1 | 90.9 | 56.4 | 7.5 | 76.1 | 10.5 | 54.6 | 9.4 | 163 | 1.8 |
| clinc150 | e5-large | 1500 | 82.9 | 85.9 | 42.0 | 8.2 | 70.0 | 9.7 | 54.9 | 9.4 | 257 | 3.1 |
| clinc150 | gte-large | 1500 | 87.5 | 88.9 | 48.4 | 10.6 | 71.3 | 9.0 | 55.3 | 9.4 | 188 | 1.4 |
| clinc150 | modernbert | 1500 | 83.9 | 85.6 | 42.1 | 8.8 | 76.9 | 15.9 | 53.3 | 9.4 | 242 | 1.7 |
| banking77 | bge-small | 502 | 76.9 | 76.9 | 44.0 | 10.9 | 62.9 | 11.0 |  |  | 116 | 0.0 |
| banking77 | bge-large | 502 | 79.3 | 78.9 | 61.5 | 11.0 | 64.4 | 11.9 |  |  | 104 | -0.4 |
| banking77 | e5-large | 502 | 72.5 | 74.7 | 34.1 | 11.0 | 47.1 | 12.6 |  |  | 138 | 2.2 |
| banking77 | gte-large | 502 | 76.1 | 77.5 | 44.2 | 11.8 | 55.8 | 11.4 |  |  | 120 | 1.4 |
| banking77 | modernbert | 502 | 72.9 | 74.1 | 47.8 | 11.2 | 52.2 | 11.8 |  |  | 136 | 1.2 |

Raw vs cIS residual hubness (busiest_ratio, mean over encoders):

| dataset | method | busiest_ratio | top_err_share | even_share |
|---|---|---|---|---|
| banking77 | cis | 2.516 | 0.315 | 0.130 |
| banking77 | hcis | 2.424 | 0.300 | 0.130 |
| banking77 | raw | 3.436 | 0.373 | 0.130 |
| banking77 | sinkhorn | 2.393 | 0.262 | 0.130 |
| clinc150 | cis | 2.200 | 0.258 | 0.067 |
| clinc150 | hcis | 2.000 | 0.256 | 0.067 |
| clinc150 | raw | 2.880 | 0.320 | 0.067 |
| clinc150 | sinkhorn | 1.780 | 0.195 | 0.067 |

## 6. Gain over cIS by K (accuracy points; mean over the first 10 frozen subsets x 5 encoders; K_max from section 1)

| dataset | method | 8 | 32 | 64 | 77 | 150 |
|---|---|---|---|---|---|---|
| banking77 | abl_L1_centre_only |  |  |  | 0.16 |  |
| banking77 | abl_L2_beta_only |  |  |  | -0.04 |  |
| banking77 | abl_L3_bank_only |  |  |  | -0.28 |  |
| banking77 | abl_hard_routing |  |  |  | -3.03 |  |
| banking77 | abl_nest_all_off |  |  |  | 0.00 |  |
| banking77 | cis_optbeta |  |  |  | -0.92 |  |
| banking77 | hcis | 0.16 | 0.05 | 0.43 | 0.48 |  |
| banking77 | mix_cis_ot |  |  |  | 0.24 |  |
| banking77 | mp_z |  |  |  | -1.55 |  |
| banking77 | raw | -0.93 | -1.82 | -2.01 | -2.31 |  |
| banking77 | sinkhorn | 0.13 | -0.33 | 0.56 | 0.64 |  |
| clinc150 | abl_L1_centre_only |  |  |  |  | -0.36 |
| clinc150 | abl_L2_beta_only |  |  |  |  | -0.64 |
| clinc150 | abl_L3_bank_only |  |  |  |  | -0.60 |
| clinc150 | abl_hard_routing |  |  |  |  | -4.36 |
| clinc150 | abl_nest_all_off |  |  |  |  | 0.00 |
| clinc150 | cis_optbeta |  |  |  |  | -0.12 |
| clinc150 | hcis | 0.05 | 0.15 | 0.27 |  | 0.29 |
| clinc150 | hcis_domain | -0.04 | -0.02 | 0.06 |  | -0.13 |
| clinc150 | mix_cis_ot |  |  |  |  | 0.65 |
| clinc150 | mp_z |  |  |  |  | -0.37 |
| clinc150 | raw | -0.74 | -1.82 | -2.65 |  | -3.59 |
| clinc150 | sinkhorn | -0.26 | -0.16 | 0.04 |  | 0.64 |

Encoders (of 5) with gain >= 0:

| dataset | method | 8 | 32 | 64 | 77 | 150 |
|---|---|---|---|---|---|---|
| banking77 | cis_optbeta |  |  |  | 2 |  |
| banking77 | hcis | 4 | 3 | 4 | 4 |  |
| banking77 | mix_cis_ot |  |  |  | 3 |  |
| banking77 | mp_z |  |  |  | 0 |  |
| clinc150 | cis_optbeta |  |  |  |  | 2 |
| clinc150 | hcis | 4 | 4 | 5 |  | 3 |
| clinc150 | hcis_domain | 2 | 2 | 3 |  | 1 |
| clinc150 | mix_cis_ot |  |  |  |  | 5 |
| clinc150 | mp_z |  |  |  |  | 1 |

## 7. Sinkhorn check: batch vs bank-only, balanced vs Zipf(1) traffic (half B, K_max; zipf1 = mean of 5 seeds)

| dataset | mix | method | acc | gain_vs_cis | enc_ge_cis | worst |
|---|---|---|---|---|---|---|
| banking77 | balanced | cis | 75.54 | 0.00 | 5 | 0.00 |
| banking77 | balanced | hcis | 76.02 | 0.48 | 4 | -0.60 |
| banking77 | balanced | raw | 73.23 | -2.31 | 2 | -5.78 |
| banking77 | balanced | sinkhorn | 76.18 | 0.64 | 5 | 0.40 |
| banking77 | balanced | sinkhorn_inductive | 76.02 | 0.48 | 5 | 0.20 |
| banking77 | zipf1 | cis | 74.80 | 0.00 | 5 | 0.00 |
| banking77 | zipf1 | hcis | 76.29 | 1.49 | 5 | 0.26 |
| banking77 | zipf1 | raw | 72.15 | -2.65 | 2 | -7.17 |
| banking77 | zipf1 | sinkhorn | 76.03 | 1.23 | 5 | 0.68 |
| banking77 | zipf1 | sinkhorn_inductive | 75.94 | 1.14 | 5 | 0.22 |
| clinc150 | balanced | cis | 85.51 | 0.00 | 5 | 0.00 |
| clinc150 | balanced | hcis | 85.80 | 0.29 | 3 | -0.20 |
| clinc150 | balanced | raw | 81.92 | -3.59 | 0 | -5.27 |
| clinc150 | balanced | sinkhorn | 86.15 | 0.64 | 5 | 0.27 |
| clinc150 | balanced | sinkhorn_inductive | 85.99 | 0.48 | 5 | 0.07 |
| clinc150 | zipf1 | cis | 84.65 | 0.00 | 5 | 0.00 |
| clinc150 | zipf1 | hcis | 85.07 | 0.42 | 3 | -0.35 |
| clinc150 | zipf1 | raw | 80.80 | -3.85 | 0 | -6.48 |
| clinc150 | zipf1 | sinkhorn | 84.58 | -0.07 | 2 | -0.70 |
| clinc150 | zipf1 | sinkhorn_inductive | 84.65 | -0.00 | 2 | -0.70 |

Mean in-scope queries per evaluation:

| dataset | mix | n_in |
|---|---|---|
| banking77 | balanced | 502 |
| banking77 | zipf1 | 86 |
| clinc150 | balanced | 1500 |
| clinc150 | zipf1 | 170 |

| dataset | mix | method | busiest_ratio | oos_auroc |
|---|---|---|---|---|
| banking77 | balanced | cis | 2.516 |  |
| banking77 | balanced | hcis | 2.424 |  |
| banking77 | balanced | raw | 3.436 |  |
| banking77 | balanced | sinkhorn | 2.393 |  |
| banking77 | balanced | sinkhorn_inductive | 2.454 |  |
| banking77 | zipf1 | cis | 4.516 |  |
| banking77 | zipf1 | hcis | 4.443 |  |
| banking77 | zipf1 | raw | 5.032 |  |
| banking77 | zipf1 | sinkhorn | 4.298 |  |
| banking77 | zipf1 | sinkhorn_inductive | 4.298 |  |
| clinc150 | balanced | cis | 2.200 | 0.953 |
| clinc150 | balanced | hcis | 2.000 | 0.950 |
| clinc150 | balanced | raw | 2.880 | 0.944 |
| clinc150 | balanced | sinkhorn | 1.780 | 0.932 |
| clinc150 | balanced | sinkhorn_inductive | 1.880 | 0.932 |
| clinc150 | zipf1 | cis | 8.423 | 0.952 |
| clinc150 | zipf1 | hcis | 8.103 | 0.950 |
| clinc150 | zipf1 | raw | 8.107 | 0.944 |
| clinc150 | zipf1 | sinkhorn | 8.034 | 0.931 |
| clinc150 | zipf1 | sinkhorn_inductive | 8.281 | 0.931 |
