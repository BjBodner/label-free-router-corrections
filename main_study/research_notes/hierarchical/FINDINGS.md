# Hierarchical and adaptive hub corrections: findings

**Status: EXPLORATORY.** Validation data only (rehearsal split, `hubharness/splits.py`). No test data was read, no
frozen file was edited, and there were no API calls. Under the pre-registration (section 5c), rehearsal numbers are
not results. They are used here only to decide whether a follow-up is worth pre-registering. Design and protocol:
[DESIGN.md](DESIGN.md), written before any run. Every number below comes from [out/summary.md](out/summary.md),
which `summarise.py` builds from the captured CSVs in `out/`.

## Bottom line

**No hierarchical or adaptive correction clears the pre-declared bar over cIS.**
- The best hierarchical variant, H-cIS (soft routing to ~24 option clusters, then local centring, local β and a
  local bank inside each group), gains **+0.29 points on CLINC150 and +0.48 on BANKING77**. The results are mixed
  across encoders (3/5 and 4/5 at least equal to cIS), and every 95% CI includes 0.
- Hard routing (a two-stage "route, then decide") costs **3–4 points**.
- Per-option temperatures (mutual-proximity z-scores, per-option β) are *worse* than cIS.
- H-cIS's gain grows a little with K (CLINC150: +0.05 at K = 8, +0.29 at K = 150), as the hierarchy story
  predicts. But it stays under the bar at every K.
- The only method that beats cIS on all 10 encoder × dataset cells is **Sinkhorn**, which is already in the frozen
  grid: +0.64 on both datasets. It pays for that with OOS AUROC (0.932 against 0.953).
  - Most of that gain survives without the transductive batch: a bank-only Sinkhorn gives +0.48.
  - On CLINC150 the gain **disappears when the decided traffic is skewed** (Zipf mix: −0.07, 2/5 encoders).
  - See section 3b.

The diagnostics explain why. **cIS's remaining errors are local**: about half fall inside the gold option's own
cluster, against roughly 10% by chance. But **they are not hubness**. Concentration after cIS is close to the floor
that the gold labels alone produce. Even per-option biases fitted *with labels* gain only ~1–2 points. The residual
errors are confusions between sibling intents, and no unlabelled bank statistic can separate those.

**Recommendation: do not pre-register a hierarchical-correction follow-up.** A cheaper and more useful addition is the
error-locality diagnostic (section 4), as a descriptive analysis next to H6. A draft hypothesis is still given in
section 6 in case Benjy wants one.

## 1. What was run

Setup:
- Encoders: 5 open (bge-small, bge-large, e5-large, gte-large, modernbert).
- Data: CLINC150 and BANKING77, name_def options, the frozen 5,000-query bank (seed 0).
- Split: rehearsal half A for selection, half B for reporting. Half B has 1,500 queries on CLINC150 (plus 100
  validation OOS) and 502 on BANKING77.
- The frozen c_cIS = 0.75 was reused everywhere, so no new temperature was introduced.

| Method | What it is | New hyperparameters |
|---|---|---|
| `cis` | frozen centring + inverted softmax (the comparator) | none |
| `hcis` | log p(group \| q) from the cIS posterior + log p(j \| q, group) from a local cIS | grouping, G, λ (selected on half A) |
| `hcis_domain` | `hcis` with the 10 CLINC150 domains as groups (metadata) | λ (selected) |
| `abl_*` | `hcis` with only one local ingredient (L1 local centring / L2 local β / L3 local bank), or with hard routing, or with all switches off | none |
| `mp_z` | option-side Gaussian mutual proximity on centred scores | none |
| `cis_optbeta` | cIS with a per-option temperature c/σ_j | none |
| `mix_cis_ot` | mean of the cIS and Sinkhorn log-posteriors | none |
| `sinkhorn`, `raw` | frozen grid corrections, for reference | none |

**Nesting check.** With every local switch off, H-cIS is *identical* to cIS: argmax agreement was 1.000 on all 10
cells (`abl_nest_all_off`, `out/check.txt`). The differences reported below therefore come from the local
statistics, not from the factorisation.

**Selection** (CLINC150 half A, mean of bge-small and bge-large, 18-point grid):
- Chosen: `optkm` grouping (k-means on centred option embeddings), G = round(2√K) (24 groups at K = 150, 18 at
  K = 77), λ = 0.5.
- Half-A accuracy was 87.3% against 86.4% for cIS (+0.87).
- The spread across the 18 grid points (86.2%–87.3%) is about as wide as that gain. The grid winner shrank to +0.29
  on half B, which is the usual winner's curse.

## 2. Accuracy at K_max (half B, %)

| Method | CLINC150 mean | Δ vs cIS | encoders ≥ cIS | BANKING77 mean | Δ vs cIS | encoders ≥ cIS |
|---|---|---|---|---|---|---|
| raw | 81.9 | −3.59 | 0/5 | 73.2 | −2.31 | 2/5 |
| **cis** | **85.5** | — | — | **75.5** | — | — |
| sinkhorn | 86.1 | +0.64 | 5/5 | 76.2 | +0.64 | 5/5 |
| mix_cis_ot | 86.2 | +0.65 | 5/5 | 75.8 | +0.24 | 3/5 |
| **hcis** | 85.8 | +0.29 | 3/5 | 76.0 | +0.48 | 4/5 |
| hcis_domain | 85.4 | −0.13 | 1/5 | — | — | — |
| cis_optbeta | 85.4 | −0.12 | 2/5 | 74.6 | −0.92 | 2/5 |
| mp_z | 85.1 | −0.37 | 1/5 | 74.0 | −1.55 | 0/5 |
| abl_L1 local centring only | 85.1 | −0.36 | 1/5 | 75.7 | +0.16 | 1/5 |
| abl_L2 local β only | 84.9 | −0.64 | 0/5 | 75.5 | −0.04 | 3/5 |
| abl_L3 local bank only | 84.9 | −0.60 | 1/5 | 75.3 | −0.28 | 2/5 |
| abl hard routing | 81.1 | −4.36 | 0/5 | 72.5 | −3.03 | 0/5 |

Per-cell paired tests (section 3 of `out/summary.md`):
- H-cIS against cIS: per-cell differences range from −0.6 to +1.4 points. No exact McNemar p is below 0.05 (the
  smallest is 0.077, e5-large on CLINC150), and every bootstrap 95% CI includes 0 (the e5-large CLINC150 interval, 0.0 to +2.07, touches it).
- Sinkhorn is significant on one cell only (bge-large CLINC150, +1.07, p = 0.005).
- mix_cis_ot is significant on three CLINC150 cells.

Reading the ablations:
- Each local ingredient on its own *hurts* on CLINC150 (−0.36 to −0.64).
- Together they come out slightly positive. That pattern is what noise around zero looks like, not a mechanism.
- The CLINC domain grouping, the natural "best-case" human hierarchy, does worse than learned clusters and raises
  concentration (busiest_ratio 2.74 against cIS's 2.20).

## 2b. Gain over cIS by K (half B; first 10 of the 30 frozen subsets × 5 encoders; accuracy points)

| Method | CLINC150 K=8 | 32 | 64 | 150 | BANKING77 K=8 | 32 | 64 | 77 |
|---|---|---|---|---|---|---|---|---|
| hcis | +0.05 | +0.15 | +0.27 | +0.29 | +0.16 | +0.05 | +0.43 | +0.48 |
| hcis_domain | −0.04 | −0.02 | +0.06 | −0.13 | — | — | — | — |
| sinkhorn | −0.26 | −0.16 | +0.04 | +0.64 | +0.13 | −0.33 | +0.56 | +0.64 |
| raw | −0.74 | −1.82 | −2.65 | −3.59 | −0.93 | −1.82 | −2.01 | −2.31 |

- H-cIS's gain rises with K on CLINC150 and roughly with K on BANKING77, which is the direction the hierarchy
  hypothesis predicts. It is ≥ cIS on 4–5 of 5 encoders at K < K_max.
- The size is the problem: at most half a point.
- Sinkhorn is *below* cIS at small K on CLINC150 and only pulls ahead at K_max.
- **Deviation from DESIGN.md.** The design declared all 30 subsets and every candidate method. The full sweep was
  running at ~2.5 h, so it was stopped and rerun on the first 10 subsets, with raw, cIS, Sinkhorn, H-cIS and
  domain-H-cIS only.

## 3. Hubness and OOS at K_max (mean over 5 encoders)

| Method | CLINC150 busiest_ratio | CLINC150 OOS AUROC | BANKING77 busiest_ratio |
|---|---|---|---|
| raw | 2.88 | 0.944 | 3.44 |
| cis | 2.20 | 0.953 | 2.52 |
| hcis | 2.00 | 0.950 | 2.42 |
| sinkhorn | 1.78 | 0.932 | 2.39 |
| mix_cis_ot | 1.90 | 0.942 | 2.49 |
| *floor: gold labels as predictions* | *1.60* | — | *2.15* |

H-cIS lowers concentration slightly at a cost of 0.003 AUROC. Sinkhorn flattens picks the most and loses 0.021
AUROC against cIS. That is the H6 trade-off again: its batch-balancing makes the confidence less useful for OOS.

The floor row matters most here. Half B is a random half of a balanced split, so even perfect predictions give
busiest_ratio 1.60 on CLINC150 (max 16 true queries against 10 expected) and 2.15 on BANKING77
(`out/oracle_concentration.csv`). **After cIS, little measurable hubness is left to remove**, especially on BANKING77.

## 3b. Is Sinkhorn's edge real, or does it come from the balanced batch? (added after the main run)

Sinkhorn forces each option to receive an equal share of bank + the batch being decided. The rehearsal and test
query sets are near-balanced by construction, so its edge could come partly from that assumption matching the
evaluation set. Two checks were run on half B at K_max (`explore.py sink`, `out/sink_rows.csv`, summary
section 7):
- **`sinkhorn_inductive`**: the plan is fitted on the bank only, and its option scalings are applied to one query at
  a time. This is how a live single-query system would run it.
- **Zipf(1) traffic**: each option keeps a Zipf-ranked share of its half-B queries (5 seeds). Only the decided
  traffic is skewed. The bank stays as it is.

| Traffic | Method | CLINC150 Δ vs cIS | encoders ≥ cIS | BANKING77 Δ vs cIS | encoders ≥ cIS |
|---|---|---|---|---|---|
| balanced | sinkhorn (frozen, transductive) | +0.64 | 5/5 | +0.64 | 5/5 |
| balanced | sinkhorn_inductive (bank only) | +0.48 | 5/5 | +0.48 | 5/5 |
| balanced | hcis | +0.29 | 3/5 | +0.48 | 4/5 |
| Zipf(1) | sinkhorn | −0.07 | 2/5 | +1.23 | 5/5 |
| Zipf(1) | sinkhorn_inductive | −0.00 | 2/5 | +1.14 | 5/5 |
| Zipf(1) | hcis | +0.42 | 3/5 | +1.49 | 5/5 |

Reading:
- The transductive batch adds only ~0.16 points. Most of Sinkhorn's gain comes from the **bank**.
- With skewed traffic on CLINC150, Sinkhorn's lead over cIS vanishes, while H-cIS keeps its small gain.
- On BANKING77 every bank correction gains more under Zipf traffic. However, a Zipf sample there has only **86
  queries** (CLINC150: 170), so one query is worth 1.2 points. Treat the Zipf rows as indicative only.
- Not tested: a *skewed bank*. In a real deployment, past traffic is as skewed as live traffic. Sinkhorn, and to a
  lesser degree IS, would then push the decisions back towards uniform. Labels exist for the bank's training
  utterances, so this is a cheap next check.

## 4. Diagnostics: where cIS's remaining errors are (half B, K_max)

| | CLINC150 | BANKING77 |
|---|---|---|
| cIS errors per cell | 163–257 | 104–138 |
| share in the gold option's `optkm` cluster (G = √K) | 48.1% (chance 8.6%) | 46.3% (chance 11.2%) |
| share in the gold option's `bankconf` cluster (bank competition graph) | 73.1% (chance 11.7%) | 56.5% (chance 11.7%) |
| share in the gold option's CLINC domain | 54.3% (chance 9.4%) | — |
| **bias ceiling**: K per-option biases fitted *with labels* on half A, gain on half B | +1.9 (range +1.4 to +3.1) | +0.9 (range −0.4 to +2.2) |

**The errors are strongly local, 5–6× chance.** Three-quarters of CLINC150 errors land on an option that competes
for the same bank traffic. So the premise of a hierarchical correction holds.

**The fixable part is small.** Any correction that re-weights options (option prior, IS, Sinkhorn, the L3 local bank)
can at best move the decision by a per-option offset. With labels, the best such offset gains under 2 points on
average, and an unlabelled bank can only estimate it worse.

The remaining local errors are **semantic sibling confusions** ("card arrival" vs "card delivery estimate"), not
"one central sibling soaks up the cluster". Local centring and a local β do not help either, which fits that reading.

## 5. Should hierarchy get a pre-registered follow-up?

**No, not as a correction.** By the pre-declared rule (DESIGN.md section 3):

| Candidate | (a) ≥ +0.5 on both datasets | (b) ≥ cIS on ≥ 4/5 encoders per dataset | (c) no cell < −0.5 | (d) hubness / OOS not worse | Verdict |
|---|---|---|---|---|---|
| hcis | no (+0.29, +0.48) | no (3/5 on CLINC150) | no (−0.60 gte-large, BANKING77) | yes | null |
| hcis_domain | no | no | no | no | null |
| mp_z, cis_optbeta | no (negative) | no | no | mp_z no, cis_optbeta yes | null |
| mix_cis_ot | no (+0.65, +0.24) | no (3/5 on BANKING77) | yes | no (AUROC −0.011) | promising on CLINC150 only, but no better than Sinkhorn alone |
| sinkhorn (frozen grid, reference) | yes (+0.64, +0.64) | yes (5/5, 5/5) | yes | **no** (AUROC −0.021) | already in the confirmatory grid |

Caveats:
- Half B is small: 1,500 and 502 queries per cell. An effect of +0.3 points is about 4 net queries on CLINC150 and
  1.5 on BANKING77, which is far below what one cell can detect. The test is underpowered for effects of +0.3, but
  not for the ≥ +0.5 consistent gain the rule asked for. That gain did not appear.
- cIS's c was selected on the full CLINC150 validation split, which includes half B. That favours cIS slightly on
  CLINC150, but BANKING77 shows the same picture.
- One cache side effect: the bge-large CLINC150 *validation OOS* embeddings (100 queries) were not cached, so the
  run computed them locally and wrote them to `HUBNESS_CACHE`. That file holds validation data from an open encoder.
  It is regenerable and harmless, but it is a new file in the shared cache.

What *is* worth carrying forward:
1. **The error-locality diagnostic.** It is cheap and label-light, and it tells a deployer that after correction the
   problem moves from hubs to sibling confusions. It could be reported next to H6 as an exploratory, descriptive
   analysis on test data. That would need a dated amendment flagged "after Phase 1 rehearsal, exploratory, no
   hypothesis".
2. **Where more gains would come from.** Sibling confusions respond to *option text* (definitions that contrast
   siblings) or to a few labels per option. They do not respond to unlabelled score statistics. That is a different
   study.

## 6. Draft hypothesis and test (only if Benjy wants a hierarchical follow-up anyway)

> **H-hier (draft).** At K_max with name_def options, soft-routed hierarchical cIS (`optkm`, G = round(2√K), λ = 0.5,
> c = 0.75, all fixed from this note) has higher accuracy than flat cIS, pooled over 5 open encoders × 4 datasets.

- **Frozen in advance:** `research_notes/hierarchical/hier.py::hcis`, with the grouping, G and λ above. No further
  tuning.
- **Primary test:** the mean paired accuracy difference (H-cIS − cIS) over the 20 (dataset × encoder) cells on
  **test**. The CI comes from a bootstrap of queries within cells, then averaging over cells (1,000 resamples, seed
  20261130). One-sided α = 0.05, with a smallest effect of interest of +0.3 points.
  - Supported if the lower 95% bound is > 0 **and** the point estimate is ≥ +0.3.
  - Secondary condition: no dataset's mean is below −0.3.
- **Secondary tests:**
  - The gain at K_max exceeds the gain at K = 8 (mean of the 30 frozen subsets) on ≥ 3 of 4 datasets. This is the
    "structure matters more at large K" prediction.
  - Concentration and CLINC150 OOS AUROC are reported with paired bootstrap CIs.
- **Power note:** on CLINC150 test (4,500 queries), per-cell discordant pairs are ~3× this note's 31–63, so one cell
  still cannot detect +0.3. Only the pooled 20-cell test can. Expect a wide CI. Given the +0.29 and +0.48 seen here,
  the prior chance of support is modest.
- **Kill criterion:** if the pooled point estimate is < +0.3, report a null and drop hierarchy.

## Files

| File | What |
|---|---|
| `DESIGN.md` | ideas, hypotheses, risks, costs, the protocol fixed before running |
| `hier.py` | H-cIS (with switches), groupings (`optkm`, `bankconf`), `mp_z`, `cis_optbeta`, `mix_cis_ot` |
| `explore.py` | `check` / `select` / `kmax` / `ksub` / `sink` stages (rehearsal split only) |
| `summarise.py` | builds `out/summary.md` from the CSVs |
| `oracle_conc.py` | busiest_ratio floor from the gold counts of half B |
| `clinc150_domains.json` | CLINC150 intent → domain map, from github.com/clinc/oos-eval `data/domains.json` |
| `out/` | `select_*.csv`, `selected.json`, `kmax_rows.csv`, `kmax_vs_cis.csv`, `diagnostics.csv`, `ksub_rows.csv` (10 subsets), `sink_rows.csv`, `oracle_concentration.csv`, per-query correctness `.npz`, logs, `summary.md` |
