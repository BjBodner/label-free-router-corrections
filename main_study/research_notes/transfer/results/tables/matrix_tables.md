
### Centring: accuracy vs in-domain bank (pts, mean of 5 encoders)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.0 | -3.0 | -1.0 | -1.1 | -0.7 | -0.7 |
| BANK | -0.2 | +0.0 | -1.3 | -1.6 | -1.3 | +0.1 |
| HWU | -1.4 | -3.4 | +0.0 | -0.2 | -1.2 | -0.8 |
| MASSIVE | +0.0 | -2.2 | +0.8 | +0.0 | +0.3 | +0.5 |

Centring: gain over raw (pts)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +2.2 | -0.8 | +1.2 | +1.1 | +1.5 | +1.5 |
| BANK | +1.2 | +1.5 | +0.2 | -0.2 | +0.2 | +1.6 |
| HWU | +1.9 | -0.1 | +3.3 | +3.1 | +2.1 | +2.6 |
| MASSIVE | +1.8 | -0.5 | +2.5 | +1.7 | +2.0 | +2.2 |

Centring: concentration change vs in-domain (busiest_ratio CLINC/BANK, max_vs_true HWU/MASSIVE)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.00 | +0.38 | +0.02 | +0.02 | +0.18 | +0.12 |
| BANK | +0.46 | +0.00 | +0.37 | +0.34 | +0.40 | +0.34 |
| HWU | +0.19 | +0.73 | +0.00 | -0.28 | +0.13 | +0.07 |
| MASSIVE | -0.04 | +0.11 | -0.42 | +0.00 | -0.16 | -0.16 |

### Whitening: accuracy vs in-domain bank (pts, mean of 5 encoders)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.0 | -1.7 | -1.0 | -0.9 | -0.7 | -0.5 |
| BANK | +0.0 | +0.0 | -0.5 | -0.6 | -0.2 | +0.0 |
| HWU | +0.1 | -1.0 | +0.0 | -0.5 | -0.0 | -0.0 |
| MASSIVE | +0.9 | +1.3 | +1.4 | +0.0 | +1.6 | +1.4 |

Whitening: gain over raw (pts)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +1.0 | -0.7 | +0.1 | +0.1 | +0.3 | +0.5 |
| BANK | +1.5 | +1.4 | +1.0 | +0.9 | +1.3 | +1.4 |
| HWU | +1.6 | +0.5 | +1.5 | +1.0 | +1.5 | +1.5 |
| MASSIVE | -0.2 | +0.2 | +0.3 | -1.1 | +0.5 | +0.3 |

Whitening: concentration change vs in-domain (busiest_ratio CLINC/BANK, max_vs_true HWU/MASSIVE)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.00 | +0.38 | +0.04 | +0.14 | +0.10 | +0.08 |
| BANK | +0.37 | +0.00 | +0.43 | +0.46 | +0.40 | +0.09 |
| HWU | +0.29 | +0.61 | +0.00 | -0.05 | +0.12 | +0.07 |
| MASSIVE | +0.00 | +0.50 | -0.33 | +0.00 | +0.01 | +0.06 |

### Option prior: accuracy vs in-domain bank (pts, mean of 5 encoders)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.0 | -2.9 | -1.1 | -0.9 | -0.5 | -0.4 |
| BANK | +0.3 | +0.0 | -0.1 | -0.4 | -0.2 | +0.6 |
| HWU | -0.5 | -2.7 | +0.0 | -0.4 | -0.2 | +0.0 |
| MASSIVE | +0.5 | -0.5 | +1.2 | +0.0 | +1.3 | +1.0 |

Option prior: gain over raw (pts)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.9 | -2.0 | -0.2 | -0.0 | +0.4 | +0.5 |
| BANK | +0.9 | +0.6 | +0.5 | +0.2 | +0.5 | +1.2 |
| HWU | +1.2 | -0.9 | +1.8 | +1.3 | +1.5 | +1.8 |
| MASSIVE | +0.1 | -0.9 | +0.7 | -0.4 | +0.9 | +0.6 |

Option prior: concentration change vs in-domain (busiest_ratio CLINC/BANK, max_vs_true HWU/MASSIVE)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.00 | +0.30 | -0.10 | -0.00 | +0.10 | +0.08 |
| BANK | +0.49 | +0.00 | +0.34 | +0.40 | +0.34 | +0.31 |
| HWU | +0.30 | +0.78 | +0.00 | -0.19 | +0.16 | +0.12 |
| MASSIVE | +0.21 | +0.45 | -0.27 | +0.00 | +0.14 | +0.14 |

### CSLS: accuracy vs in-domain bank (pts, mean of 5 encoders)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.0 | -2.3 | -2.2 | -2.4 | -2.2 | +1.0 |
| BANK | -1.8 | +0.0 | -1.4 | -1.2 | -0.6 | +1.2 |
| HWU | +0.3 | -0.2 | +0.0 | -1.0 | +0.5 | +0.4 |
| MASSIVE | +1.8 | +5.0 | +2.2 | +0.0 | +3.1 | +2.1 |

CSLS: gain over raw (pts)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.5 | -1.9 | -1.8 | -2.0 | -1.7 | +1.4 |
| BANK | -0.4 | +1.4 | +0.0 | +0.1 | +0.8 | +2.5 |
| HWU | +0.5 | +0.0 | +0.3 | -0.8 | +0.8 | +0.7 |
| MASSIVE | -2.7 | +0.5 | -2.3 | -4.5 | -1.4 | -2.4 |

CSLS: concentration change vs in-domain (busiest_ratio CLINC/BANK, max_vs_true HWU/MASSIVE)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.00 | +0.32 | +0.04 | -0.08 | +0.24 | -0.18 |
| BANK | +0.12 | +0.00 | +0.34 | +0.55 | +0.25 | -0.21 |
| HWU | -0.11 | -0.74 | +0.00 | +0.78 | -0.08 | -0.29 |
| MASSIVE | -0.41 | -1.15 | -0.45 | +0.00 | +0.65 | +0.11 |

### Inverted softmax: accuracy vs in-domain bank (pts, mean of 5 encoders)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.0 | -5.5 | -3.1 | -3.7 | -2.9 | -1.7 |
| BANK | -0.6 | +0.0 | -1.8 | -1.8 | -0.4 | +0.8 |
| HWU | -1.6 | -4.9 | +0.0 | -1.9 | -0.9 | -0.2 |
| MASSIVE | +2.0 | +1.5 | +3.9 | +0.0 | +3.8 | +3.3 |

Inverted softmax: gain over raw (pts)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +2.6 | -2.9 | -0.6 | -1.1 | -0.4 | +0.9 |
| BANK | +1.1 | +1.7 | -0.2 | -0.2 | +1.2 | +2.4 |
| HWU | +1.7 | -1.6 | +3.3 | +1.4 | +2.4 | +3.1 |
| MASSIVE | -0.7 | -1.2 | +1.2 | -2.7 | +1.1 | +0.6 |

Inverted softmax: concentration change vs in-domain (busiest_ratio CLINC/BANK, max_vs_true HWU/MASSIVE)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.00 | +0.50 | +0.12 | +0.14 | +0.28 | +0.16 |
| BANK | +0.64 | +0.00 | +0.55 | +0.64 | +0.43 | +0.21 |
| HWU | -0.05 | +1.00 | +0.00 | +0.07 | -0.01 | -0.04 |
| MASSIVE | -0.87 | -0.74 | -1.00 | +0.00 | -0.70 | -0.27 |

### Sinkhorn: accuracy vs in-domain bank (pts, mean of 5 encoders)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.0 | -6.0 | -3.8 | -4.0 | -3.5 | -2.6 |
| BANK | -1.2 | +0.0 | -2.2 | -2.1 | -1.5 | -0.7 |
| HWU | -2.0 | -5.8 | +0.0 | -1.4 | -2.1 | -1.1 |
| MASSIVE | +2.8 | +2.3 | +5.0 | +0.0 | +4.3 | +3.7 |

Sinkhorn: gain over raw (pts)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +4.3 | -1.8 | +0.5 | +0.3 | +0.7 | +1.7 |
| BANK | +1.8 | +2.9 | +0.8 | +0.8 | +1.4 | +2.3 |
| HWU | +2.0 | -1.8 | +4.0 | +2.6 | +1.9 | +2.9 |
| MASSIVE | -0.5 | -1.0 | +1.7 | -3.3 | +1.0 | +0.4 |

Sinkhorn: concentration change vs in-domain (busiest_ratio CLINC/BANK, max_vs_true HWU/MASSIVE)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.00 | +0.62 | +0.28 | +0.28 | +0.46 | +0.34 |
| BANK | +0.52 | +0.00 | +0.52 | +0.55 | +0.49 | +0.34 |
| HWU | +0.18 | +1.27 | +0.00 | +0.07 | +0.17 | +0.10 |
| MASSIVE | -0.26 | +0.15 | -0.72 | +0.00 | -0.38 | -0.31 |

### Centring+IS: accuracy vs in-domain bank (pts, mean of 5 encoders)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.0 | -6.6 | -3.4 | -3.8 | -3.0 | -1.7 |
| BANK | -0.7 | +0.0 | -2.4 | -2.7 | -1.6 | +0.7 |
| HWU | -1.6 | -6.8 | +0.0 | -1.5 | -1.2 | -0.7 |
| MASSIVE | +2.1 | +0.7 | +4.4 | +0.0 | +4.3 | +3.5 |

Centring+IS: gain over raw (pts)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +3.6 | -3.0 | +0.2 | -0.2 | +0.6 | +1.8 |
| BANK | +1.6 | +2.3 | -0.1 | -0.4 | +0.7 | +3.0 |
| HWU | +2.9 | -2.3 | +4.5 | +3.0 | +3.3 | +3.8 |
| MASSIVE | +0.4 | -1.0 | +2.7 | -1.7 | +2.6 | +1.8 |

Centring+IS: concentration change vs in-domain (busiest_ratio CLINC/BANK, max_vs_true HWU/MASSIVE)

| target | CLINC | BANK | HWU | MASSIVE | other 3 | all 4 |
|---|---:|---:|---:|---:|---:|---:|
| CLINC | +0.00 | +0.60 | +0.16 | +0.12 | +0.30 | +0.24 |
| BANK | +0.71 | +0.00 | +0.71 | +0.77 | +0.58 | +0.37 |
| HWU | +0.15 | +1.38 | +0.00 | +0.09 | +0.17 | +0.06 |
| MASSIVE | -0.10 | -0.26 | -0.68 | +0.00 | -0.40 | -0.03 |
