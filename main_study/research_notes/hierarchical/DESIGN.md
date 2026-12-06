# Hierarchical and adaptive hub corrections: design note

**Status: EXPLORATORY.** This is not part of the frozen pre-registration (`prereg-v1`). It uses validation data
only, through the rehearsal split in `hubharness/splits.py`. It never reads test data, edits no frozen file, and
does not feed the confirmatory pipeline. Nothing here may be used to select anything in the confirmatory study.
Code and outputs stay in `research_notes/hierarchical/`.

Written 2026-12-01, **before any of the runs below were made**. The protocol in section 3 was fixed first, so the
exploratory comparison has its own small pre-declaration.

## 0. What the flat corrections already do

A query q is scored against K options; s_qj is the cosine. The frozen corrections use a bank of 5,000 unlabelled
past queries and global hyperparameters:

- **Centring** removes one global direction per modality: the bank mean from queries, the option-set mean from options.
- **Inverted softmax (IS)** adds one bias per option, b_j = −log Σ_{q'∈bank} exp(β s_q'j), with one global
  temperature β = c / σ_bank. Its argmax is "similarity minus how popular option j is with the bank".
- **Centring + IS (cIS)** does both. It is the combined correction H6 names (c = 0.75).
- **CSLS** subtracts option j's mean top-10 bank score. That is Hara et al.'s (2015) *localized centering* with γ = 1,
  so the flat grid already has one "local" correction.
- **Sinkhorn** balances the bank + batch plan. It is transductive.

All of these are **global** in two senses. There is one temperature, and one centre per modality. And each option's
popularity is measured against the whole bank, so an option is penalised in the same way whichever competitors it
is close to.

## 1. Why hub structure might be local

Intent sets are clustered. CLINC150 has 10 domains of 15 intents. BANKING77 is one domain, but it has tight
sub-families (card arrival / card delivery / card linking; top-up variants; transfer variants).

1. **Local hubs.** After global centring, the options in a dense cluster still share a cluster direction d_g. The
   option most aligned with d_g is the cluster's "central" option. It can win the ambiguous queries of its siblings
   without being a global hub. Global centring cannot see d_g. IS sees it only through b_j, which mixes in-cluster
   and out-of-cluster popularity.
2. **Different spreads.** Score spread varies by region. A tight cluster has small within-cluster score differences,
   so one global β is too soft there and too sharp elsewhere.
3. **The bias is measured against the wrong reference set.** Option j's IS normaliser sums over every bank query. The
   decision j has to win, though, is against its siblings, on the queries that land in its cluster.

If residual errors after cIS are mostly **within-cluster** confusions, a two-stage correction (route to a group, then
correct within the group with local statistics) attacks them directly. If they are mostly **semantic** confusions
that no unlabelled statistic can fix, hierarchy will not help. Diagnostic D2 in section 3 checks this first.

## 2. Candidate ideas

Each idea gets a hypothesis, the mechanism, the risks, its cost, and a fair test. The **Test?** column says which
ideas this note runs.

| # | Idea | Test? |
|---|---|---|
| 1 | Hierarchical cIS (route to a group, local centring / β / bank inside the group) | **Yes** (main) |
| 2 | Per-option adaptive temperature (mutual proximity; per-option β in IS) | **Yes** |
| 3 | Gating / mixture of corrections (cIS ⊕ Sinkhorn) | **Yes** (cheap reference) |
| 4 | Per-group option prior / per-group β with hard routing | Folded into 1 as ablations |
| 5 | Local CSLS at group level | Folded into 1 (the group-weighted bank normaliser is the IS analogue) |
| 6 | Per-query adaptive temperature | No (argued below) |
| 7 | Dynamic inverted softmax (Bogolin et al. 2022) gating | No (degenerate here) |

### Idea 1: hierarchical centring + inverted softmax (H-cIS)

**Model.** Partition the K options into G groups. Factorise the decision like a hierarchical softmax:

    log p(j | q) = log p(g(j) | q) + log p_loc(j | q, g(j))

- **Router.** p(g | q) = Σ_{j∈g} softmax_j(cIS(q))_j. This is the flat cIS posterior summed within each group, so
  routing is soft and uses the frozen correction.
- **Within-group model.** p_loc(j | q, g) = softmax over j ∈ g of a *local* cIS. It has three local ingredients,
  each a switch for the ablations:
  - (L1) **Local centring.** On top of global centring, the query loses λ × the mean of the bank queries routed to
    g (weights p(g | q')), and option j loses λ × the mean of its group's centred options. Both are re-normalised.
  - (L2) **Local temperature.** β_g = c / σ_g, where σ_g is the weighted std of the bank × group-g local scores.
    c = 0.75 is the frozen cIS constant, so no new temperature is introduced.
  - (L3) **Local bank.** The IS normaliser of option j sums only over bank queries routed to its group:
    b_j = −log Σ_{q'} p(g | q') exp(β_g s^loc_{q'j}). This is "popularity among the queries it actually competes for".
- **Nesting.** With L1, L2 and L3 all off, the product equals softmax(cIS), so the argmax is *identical* to cIS. Any
  difference from cIS is therefore caused by the local statistics, not by the factorisation. The code tests this
  identity.

**Groupings** (all label-free except the CLINC metadata):
- `optkm`: k-means (seed 0, 10 inits) on the globally centred, normalised option embeddings.
- `bankconf`: spectral clustering of the option co-occurrence graph. Edge j–k counts the bank queries whose cIS
  top-5 contains both j and k. This groups the options that *compete* for the same traffic, which is what the hub
  story needs.
- `domain`: the 10 CLINC150 domains (`clinc150_domains.json`, from the CLINC `oos-eval` repository). This is
  metadata a deployer would have. It serves as a "best-case natural grouping" check, on CLINC150 only.
- G = round(m·√K), with m ∈ {0.5, 1, 2}. √150 ≈ 12, √77 ≈ 9.

**Hypothesis H-hier.** At K_max with name_def options, H-cIS beats cIS on accuracy, and the gain grows with K. The
gain should be ~0 at K = 8, where groups are nearly singletons.

**Risks.**
- **Compounding routing errors.** Soft routing limits this, but a confident wrong route still caps p(j | q).
- **More hyperparameters.** These are grouping, G and λ, which is 3 against cIS's 1. Selection happens on half A of
  CLINC150 only (section 3), and both BANKING77 and half B are untouched by selection.
- **Small-group noise.** With m = 2 on BANKING77, groups have ~4 options, so the local mean and σ_g come from few
  points.
- **Clustering instability.** k-means and spectral partitions change with seed and subset. Groups are recomputed
  for each K subset, so this is part of the measured variance.
- **Local centring can remove signal.** When a group is semantically tight, the group mean *is* part of the intent
  signal. λ = 0 keeps only L2 and L3.

**Cost.** One clustering per option set, O(K²) for spectral or cheap k-means, plus G centred copies of the query
and bank matrices. That is under one second at K = 150. It needs embeddings for L1. A score-only version, keeping
only L2 and L3, works for Arm B as well.

**Fair test.** Same queries, bank, option texts and frozen c. Hyperparameters are selected on rehearsal half A of
CLINC150, using the mean over BGE-small and BGE-large, the same rule `scripts/select_hparams.py` used. Reporting is
on half B, for 5 open encoders × {CLINC150, BANKING77}. The comparison uses paired McNemar and a paired bootstrap
against cIS, with raw and Sinkhorn shown for reference. BANKING77 is a dataset the selection never saw.

### Idea 2: per-option adaptive temperature

**Hypothesis H-opt.** Hub options have a high *and* narrow bank score distribution: they are mildly similar to
everything. Per-option standardisation flattens them better than a single global β.
- `mp_z`: z-score each option's column over the bank, (s^c_qj − μ_j)/σ_j on the centred scores. This is the
  option side of Gaussian mutual proximity (Schnitzer et al. 2012), with no hyperparameter. Option prior subtracts
  μ_j only, so this adds σ_j.
- `cis_optbeta`: IS with β_j = c/σ_j per option column. Each column is still a log-density over the bank, so the
  scores remain comparable across options.

**Risks.** σ_j from 5,000 bank queries is stable, but options with almost no bank traffic (cold options) get noisy
σ_j and could be over-promoted.
**Cost.** None beyond IS.
**Fair test.** It has no new hyperparameter, so it goes straight to half B.

### Idea 3: gating / mixture of corrections

**Hypothesis H-mix.** cIS (per-option bias) and Sinkhorn (balanced transport) make partly different errors. The
mean of their log-posteriors beats either one.
- `mix_cis_ot`: ½·log_softmax(cIS) + ½·log_softmax(Sinkhorn).

**Risks.** It inherits Sinkhorn's transductivity, so a decision depends on the batch. An ensemble also hides
mechanism. It is a reference point, not a candidate for the main paper.
**Cost.** 2×.
**Fair test.** No new hyperparameter. Half B.

### Ideas not tested, and why

- **Per-group option prior or β with hard routing (idea 4)** is Idea 1 with a one-hot router. Soft routing nests
  cIS and hard routing does not, so hard routing is a strictly riskier version. It is kept as an ablation only
  (`hard`).
- **Local CSLS (idea 5).** CSLS is already localized centering (k = 10), and in the rehearsal it trails cIS. L3 is
  the IS-type version of the "local neighbourhood" statistic, at group level.
- **Per-query temperature (idea 6).** For IS, score = β_q s_qj − b_j, so β_q only re-weights similarity against the
  option bias per query. A label-free rule for β_q (for example from the query's row spread) has no clear sign:
  ambiguous queries need *more* prior, while standardising the row gives them *less*. It would need labels to fit.
- **Dynamic inverted softmax (idea 7)** applies IS only when a query's top option is "activated" by the bank. With
  5,000 bank queries and K ≤ 150, every option is activated, so it reduces to IS.
- **Learned gating** (choosing raw, cIS or Sinkhorn per query with a classifier) needs labels. That is a different
  regime from training-free correction.

## 3. Exploratory protocol (fixed before running)

**Data.** Rehearsal split (`splits.query_sets(..., mode="rehearsal")`): fit = half A of the in-scope validation
queries, eval = half B, OOS = CLINC150 validation OOS (100). The bank is the frozen 5,000 training utterances, seed 0.
Options are name_def. Encoders are the 5 open ones (bge-small, bge-large, e5-large, gte-large, modernbert), with
cached embeddings only. There are no API calls and no test reads.

**Caveat on the cIS baseline.** c_cIS = 0.75 was selected on the *full* CLINC150 validation split (`name` options),
which includes half B. That gives cIS a small home advantage on CLINC150 half B, which makes the comparison
conservative for the new methods. BANKING77 has no such advantage.

**Diagnostics (run first; labels are used for diagnosis only).**
- D1 Residual hubness: busiest_ratio and top-10 error share for raw and cIS at K_max.
- D2 Error locality: the share of cIS errors whose predicted option is in the gold option's group (domain,
  `optkm`, `bankconf`), against the share expected by chance.
- D3 Bias ceiling: per-option biases fitted *with labels* on half A on top of cIS logits (multinomial NLL, K free
  biases), evaluated on half B. This bounds any "re-weight the options" correction (IS, prior, Sinkhorn, L3). If the
  ceiling is small, bias-type local corrections have little room.

**Selection (Idea 1 only).** Grid: grouping ∈ {optkm, bankconf} × m ∈ {0.5, 1, 2} × λ ∈ {0, 0.5, 1}, with L2 and L3
on. The criterion is mean K_max accuracy on CLINC150 half A over bge-small and bge-large. Ties go to the simpler
setting (smaller λ, then smaller m). `domain` gets its λ by the same rule, with G = 10 fixed.

**Reporting (half B).** For raw, cIS, Sinkhorn, the selected H-cIS, its ablations (L1 only, L2 only, L3 only,
hard routing), domain-H-cIS (CLINC150), mp_z, cis_optbeta and mix_cis_ot, report accuracy, busiest_ratio and
CLINC150 OOS AUROC at K_max. Also report the mean over the 30 frozen K = 32 subsets and the K = 8 subsets (to test
the "gain grows with K" part). For accuracy against cIS at K_max: exact McNemar and a paired bootstrap 95% CI.

**"Worth a pre-registered follow-up" rule (declared now).** A candidate qualifies if, on half B at K_max:
- (a) its mean accuracy gain over cIS (over 5 encoders) is ≥ +0.5 points on **both** datasets;
- (b) it is ≥ cIS on ≥ 4 of 5 encoders on each dataset;
- (c) no encoder × dataset cell loses more than 0.5 points;
- (d) busiest_ratio is not worse than cIS by > 0.1, and CLINC150 OOS AUROC is not worse by > 0.01.

A candidate that passes (a)–(c) on one dataset only is "promising, needs more datasets". Anything else is a null
result, and it is reported as one.
