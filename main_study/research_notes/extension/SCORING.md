# Scoring conventions for predictions P1–P3 (extension datasets)

Written 2026-12-01, before any extension-dataset result existed. `results/ext_datasets/` was empty at the time of
writing. Hashed in `prereg/EXTENSION.sha256`.

These rules settle the open points raised by the paper-outline review (outline Q0). The predictions themselves are
in `DESIGN.md` section 8 and are unchanged.

## Common rules

- **Grid.** Test split, `name_def` option text, the 5 open encoders (bge-small, bge-large, e5-large, gte-large,
  modernbert). The API encoders, if run, are reported separately and do not enter any verdict.
- **Gain.** Mean accuracy over a K's subsets for a correction, minus raw cosine's, on the same subsets.
  - Up to K = 128 there are 30 subsets per K. Above that there are 10, and one at K_max.
  - The verdict uses the **point estimate**.
  - Exact McNemar with Holm across the 7 frozen corrections at K_max is reported alongside as secondary evidence.
- **Corrections.**
  - The 7 frozen corrections are scored.
  - The new `x_*` corrections are reported but enter no verdict.
  - "Best correction" means the best of the 7 frozen ones, chosen per (encoder, dataset, K).
- **Unit.**
  - Every prediction is scored **per dataset and per named correction**, as k / 5 open encoders.
  - "Majority" means at least 3 of 5.
  - A prediction is **supported** only if every named correction meets its rule on every named dataset. Otherwise
    it is **partly supported** (some do) or **not supported** (none do).
- **Missing.** If any (dataset, encoder) cell is missing, the verdict is withheld.

## P1: the gain grows with K

- **Rule.** Same as frozen H1, applied to mtop_en and to jobbert_esco separately, best-correction gain:
  - non-decreasing across the K grid, with 0.3-point tolerance;
  - gain(K_max) > gain(K = 8).
- **Verdict.** Per dataset: supported if a majority of open encoders pass.
- P1 is checked on jobbert_esco_bal too, but only reported.

## P2: on imbalanced traffic, balance-assuming corrections lose and centring gains

- **Datasets.** mtop_en and jobbert_esco (natural traffic).
- **Named corrections.**
  - inverted_softmax, centring_inverted_softmax and sinkhorn must each have gain < 0 at K_max for a majority of open
    encoders.
  - centring must have gain > 0 at K_max for a majority.
- **Verdict.** Supported if all four corrections meet their rule on both datasets.

## P3: balancing the traffic reverses P2 (JobBERT pair)

- **Dataset.** jobbert_esco_bal: the same options and K-subsets, bank and test capped per option.
- **Rule.**
  - inverted_softmax, centring_inverted_softmax and sinkhorn must each have gain > 0 at K_max for a majority of open
    encoders.
  - Sinkhorn must have the highest mean accuracy at K_max (mean over the 5 open encoders) among the 7 frozen
    corrections.
- **Verdict.** Supported only if all three corrections meet their rule *and* Sinkhorn has the highest mean accuracy.

**Bank size.** jobbert_esco and jobbert_esco_bal both use a 3,000-query bank, which is the bank-size-matched
comparison. Their banks differ only in per-option capping.

**Paired contrast (reported, not a verdict).** For each balance-assuming correction, the difference in gain
(balanced − natural) at K_max per open encoder, with its sign count k / 5.

## Labelling

These are a **pre-specified follow-up** written after the confirmatory results had been seen: the MASSIVE finding
motivated them. They are not part of `prereg-v1`. The paper must report them with that label and with whatever
outcome they have.
