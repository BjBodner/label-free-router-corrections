"""Build paper/numbers.json, paper/latex/numbers.tex and paper/numbers_ledger.md from results/ (read-only).

Every number printed in the paper comes from this script (OUTLINE.md An1). Keys carry a scope suffix:
_open5 (5 open encoders), _all8 (all 8 encoders), _api3 (3 API encoders) or _data (dataset descriptives,
chance models, design facts). Run from the repo root:

    C:/Users/user/.venvs/hubness/Scripts/python.exe paper/scripts/make_paper_numbers.py

No embedding or model is run. Analyses: An2 (chance level, simulated from observed accuracies), An5, An10,
An11, An13, An14 (split-half at the full set, from stored per-query correctness), An15, An17 (two-way bootstrap).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = ROOT / "paper"

OPEN5 = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
API3 = ["openai-large", "openai-small", "gemini"]
ALL8 = OPEN5 + API3
DS = ["clinc150", "banking77", "hwu64", "massive_en"]
DSNAME = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "massive_en": "MASSIVE"}
KMAX = {"clinc150": 150, "banking77": 77, "hwu64": 64, "massive_en": 60}
CORR = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "centring_inverted_softmax", "sinkhorn"]
SCOPES = {"open5": OPEN5, "all8": ALL8, "api3": API3}
RNG = np.random.default_rng(20261201)

N: dict[str, object] = {}
LEDGER: list[tuple[str, str, str]] = []
ND: dict[str, int] = {}
# Every float prints with the decimals it was rounded to (0.970, not 0.97; 4.00, not 4.0). Until review_v5 only keys with
# these prefixes did, and older keys used str(), which dropped trailing zeros (audit_v5 F13); kept for reference.
FIXED_PREFIXES = ("fig1a_", "fig1b_", "c2_", "d5_", "ext_", "armb_", "b7_", "dapi_", "crv_", "rv2_",
                  "mf1_", "mf2a_", "mf2b_", "mf3_", "mf4a_", "mf4b_", "mf4c_", "mf5a_", "mfb_", "estkeep_", "h1_best_")


def put(key, value, source, nd=2):
    if isinstance(value, (float, np.floating)):
        value = round(float(value), nd) + 0.0  # + 0.0 turns -0.0 into 0.0
        ND[key] = nd
    elif isinstance(value, (np.integer,)):
        value = int(value)
    N[key] = value
    LEDGER.append((key, str(value), source))


def _close_raw(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def fmt_signed(x, nd=1):
    return f"{x:+.{nd}f}".replace("-", "\u2212")


# ---------------------------------------------------------------- loads
sc = pd.read_csv(R / "phase1/analysis/scaling.csv")
sc = sc[sc.option_text == "name_def"].copy()
kt_all = pd.read_csv(R / "phase1/analysis/kmax_tests.csv")
kt = kt_all[kt_all.option_text == "name_def"].copy()
bg = pd.read_csv(R / "phase1/analysis/best_gap_by_K.csv")
v1 = json.loads((R / "phase1/analysis/verdicts.json").read_text())
v2 = json.loads((R / "phase2/verdicts.json").read_text())
v3 = json.loads((R / "phase3/verdicts.json").read_text())
rows = pd.read_csv(R / "phase1/rows.csv", usecols=["K", "n_in", "accuracy", "busiest_picks", "busiest_true",
                                                    "busiest_ratio", "max_vs_true", "top_err_share", "even_share",
                                                    "oos_auroc", "oos_absorbed", "encoder", "dataset",
                                                    "option_text", "subset", "correction", "seconds"])
cells = pd.read_csv(R / "phase2/cells.csv")
online = pd.read_csv(R / "phase3/online.csv")
cold = pd.read_csv(R / "phase3/coldstart.csv")
kn = json.loads((R / "report/key_numbers.json").read_text())

SRC_SC = "results/phase1/analysis/scaling.csv (name_def)"
SRC_KT = "results/phase1/analysis/kmax_tests.csv (name_def)"
SRC_BG = "results/phase1/analysis/best_gap_by_K.csv (name_def)"
SRC_ROWS = "results/phase1/rows.csv"

# ---------------------------------------------------------------- wall-clock time per scoring run (review_v3)
# One run = scoring a dataset's cached test embeddings at K_max for one encoder (name_def); mean of the open encoders.
_KM = {"clinc150": 150, "banking77": 77, "hwu64": 64, "massive_en": 60}
_t = rows[(rows.option_text == "name_def") & rows.encoder.isin(["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"])
          & (rows.K == rows.dataset.map(_KM))]
for _c in ["raw", "centring", "centring_inverted_softmax", "sinkhorn"]:
    put(f"secs_kmax_{_c}_open5", _t[_t.correction == _c].seconds.mean(), SRC_ROWS + " (seconds, K_max, open-5 mean)", 2)

# ---------------------------------------------------------------- design facts
put("n_encoders_data", 8, "prereg section 4")
put("n_open_data", 5, "prereg section 4")
put("n_api_data", 3, "prereg section 4")
put("n_corrections_data", 7, "prereg section 4")
for d in DS:
    put(f"kmax_{d}_data", KMAX[d], "prereg section 4")

# ---------------------------------------------------------------- gap(K) per fixed correction (Fig. 1 lines)
raw_by_k = sc[sc.correction == "centring"][["dataset", "encoder", "K", "accuracy", "gap"]].copy()
raw_by_k["raw"] = raw_by_k.accuracy - raw_by_k.gap
raw_by_k = raw_by_k[["dataset", "encoder", "K", "raw"]]
fig1 = {}
for scope, encs in SCOPES.items():
    s = sc[sc.encoder.isin(encs)]
    for d in DS:
        for c in CORR:
            g = s[(s.dataset == d) & (s.correction == c)].groupby("K").gap.mean() * 100
            fig1[(scope, d, c)] = g
            put(f"gap_{c}_{d}_k8_{scope}", g.loc[8], SRC_SC)
            put(f"gap_{c}_{d}_full_{scope}", g.loc[KMAX[d]], SRC_SC)
        put(f"raw_acc_{d}_full_{scope}", s[(s.dataset == d) & (s.correction == "raw") & (s.K == KMAX[d])].accuracy.mean() * 100, SRC_SC)
json.dump({f"{k[0]}|{k[1]}|{k[2]}": {int(kk): round(float(vv), 3) for kk, vv in v.items()} for k, v in fig1.items()},
          open(OUT / "data_fig1_lines.json", "w"), indent=1)

for scope in ["open5", "all8"]:
    vals = [N[f"gap_centring_{d}_full_{scope}"] for d in DS]
    put(f"centring_full_min_{scope}", min(vals), SRC_SC)
    put(f"centring_full_max_{scope}", max(vals), SRC_SC)

# ---------------------------------------------------------------- best-of-7 (H1 estimand), hero ranges
def best_table(encs, exclude=()):
    out = []
    for _, r in bg[(bg.option_text == "name_def") & bg.encoder.isin(encs)].iterrows():
        pass
    # recompute from scaling.csv so that exclusions are possible: best at K_max per (dataset, encoder)
    s = sc[sc.encoder.isin(encs) & ~sc.correction.isin(("raw",) + tuple(exclude))]
    for (d, e), g in s.groupby(["dataset", "encoder"]):
        full = g[g.K == KMAX[d]]
        best = full.loc[full.gap.idxmax(), "correction"]
        for k, gg in g[g.correction == best].groupby("K"):
            out.append(dict(dataset=d, encoder=e, K=k, best=best, gap=gg.gap.iloc[0] * 100))
    return pd.DataFrame(out)


bt = {}
for scope, encs in SCOPES.items():
    b = best_table(encs)
    bt[scope] = b
    m = b.groupby(["dataset", "K"]).gap.mean()
    k8 = [m.loc[(d, 8)] for d in DS]
    full = [m.loc[(d, KMAX[d])] for d in DS]
    put(f"best_gap_k8_min_{scope}", min(k8), SRC_SC + " (best of 7 at K_max per pair)")
    put(f"best_gap_k8_max_{scope}", max(k8), SRC_SC)
    put(f"best_gap_full_min_{scope}", min(full), SRC_SC)
    put(f"best_gap_full_max_{scope}", max(full), SRC_SC)
    for d in DS:
        put(f"best_gap_{d}_k8_{scope}", m.loc[(d, 8)], SRC_SC)
        put(f"best_gap_{d}_full_{scope}", m.loc[(d, KMAX[d])], SRC_SC)
# The H1/H8 estimand itself, averaged over the 4 datasets (review_v7 M1): the correction is chosen ONCE per encoder and
# dataset at the full set and tracked across K. Fig. 2a's solid line instead re-chooses the best correction at each K.
for scope in ["open5", "api3"]:
    _mh = bt[scope].groupby(["dataset", "K"]).gap.mean()
    put(f"h1_best_k8_mean_{scope}", float(np.mean([_mh.loc[(d, 8)] for d in DS])),
        SRC_SC + " (H1 quantity: best of 7 chosen at K_max per pair, tracked to K=8; mean over encoders, then the 4 datasets)", 1)
    put(f"h1_best_full_mean_{scope}", float(np.mean([_mh.loc[(d, KMAX[d])] for d in DS])),
        SRC_SC + " (H1 quantity at the full set; mean over encoders, then the 4 datasets)", 1)
assert _close_raw(N["h1_best_k8_mean_open5"], np.mean([N[f"best_gap_{d}_k8_open5"] for d in DS]), 0.051)
assert _close_raw(N["h1_best_full_mean_open5"], np.mean([N[f"best_gap_{d}_full_open5"] for d in DS]), 0.051)
b6 = best_table(OPEN5, exclude=("sinkhorn",)).groupby(["dataset", "K"]).gap.mean()
put("best6_full_min_open5", min(b6.loc[(d, KMAX[d])] for d in DS), SRC_SC + " (An11, best of 6 without Sinkhorn)")
put("best6_full_max_open5", max(b6.loc[(d, KMAX[d])] for d in DS), SRC_SC + " (An11)")
put("best6_k8_min_open5", min(b6.loc[(d, 8)] for d in DS), SRC_SC + " (An11)")
put("best6_k8_max_open5", max(b6.loc[(d, 8)] for d in DS), SRC_SC + " (An11)")
bfull = bt["open5"][bt["open5"].K == bt["open5"].dataset.map(KMAX)]
for d in DS:
    vc = bfull[bfull.dataset == d].best.value_counts()
    put(f"n_best_sinkhorn_{d}_open5", int(vc.get("sinkhorn", 0)), SRC_SC)
    put(f"n_best_centring_{d}_open5", int(vc.get("centring", 0)), SRC_SC)
put("n_best_sinkhorn_open5", int((bfull.best == "sinkhorn").sum()), SRC_SC)

# ---------------------------------------------------------------- H1 rule, robustness (An10, An13)
def h1_pass(curve: pd.Series, tol: float) -> bool:
    ks = sorted(curve.index)
    g = [curve[k] for k in ks]
    mono = all(g[i + 1] >= g[i] - tol for i in range(len(g) - 1))
    return mono and g[-1] > g[0]


def rule_counts(table_fn, tol=0.3):
    per = {}
    for e in ALL8:
        n = 0
        for d in DS:
            curve = table_fn(d, e)
            if h1_pass(curve, tol):
                n += 1
        per[e] = n
    return per


def best_curve(d, e):
    b = bt["all8"]
    return b[(b.dataset == d) & (b.encoder == e)].set_index("K").gap


for tol in [0.3, 0.1, 0.0]:
    per = rule_counts(best_curve, tol)
    tag = str(tol).replace(".", "p")
    put(f"h1_open_pass_tol{tag}_open5", sum(per[e] >= 3 for e in OPEN5), SRC_SC + f" (H1 rule, tolerance {tol})")
    put(f"h8_api_pass_tol{tag}_api3", sum(per[e] >= 3 for e in API3), SRC_SC + f" (H8 rule, tolerance {tol})")
for c in CORR:
    def fc(d, e, c=c):
        g = sc[(sc.dataset == d) & (sc.encoder == e) & (sc.correction == c)].set_index("K").gap * 100
        return g
    per = rule_counts(fc)
    put(f"fixed_rule_{c}_open5", sum(per[e] >= 3 for e in OPEN5), SRC_SC + " (An13, post hoc)")
    put(f"fixed_rule_{c}_all8", sum(per[e] >= 3 for e in ALL8), SRC_SC + " (An13, post hoc)")

# ---------------------------------------------------------------- credibility review 2026-12-03 (all POST HOC)
# (a) headroom: per-subset gain ~ raw error + log2 K + encoder (research_notes/api_unsat/headroom_vs_k.py)
SHK = "research_notes/api_unsat/headroom_vs_k.csv (POST HOC; OLS gain ~ raw_err + log2 K + C(encoder), K < K_max)"
hk = pd.read_csv(ROOT / "research_notes" / "api_unsat" / "headroom_vs_k.csv")
put("crv_hk_cells_data", len(hk), SHK)
put("crv_hk_neg_cells_data", int((hk.slope_logK_given_err < 0).sum()), SHK)
hc = hk[hk.dataset == "clinc150"]
put("crv_hk_clinc_slope_min_data", hc.slope_logK_given_err.min(), SHK, 1)
put("crv_hk_clinc_slope_max_data", hc.slope_logK_given_err.max(), SHK, 1)
put("crv_hk_perpt_min_data", hk.pts_per_pt_raw_err.min(), SHK, 2)
put("crv_hk_perpt_max_data", hk.pts_per_pt_raw_err.max(), SHK, 2)
# (b) the H1 rule applied to definitions vs bare names (raw accuracy; not a hub correction)
_r = rows[(rows.correction == "raw") & rows.encoder.isin(OPEN5) & rows.option_text.isin(["name", "name_def"])]
_w = _r.pivot_table(index=["dataset", "encoder", "K", "subset"], columns="option_text", values="accuracy").reset_index()
_w["d"] = (_w.name_def - _w.name) * 100
_dc = _w.groupby(["dataset", "encoder", "K"]).d.mean()
put("crv_def_rule_pass_open5", sum(h1_pass(_dc.loc[(d, e)], 0.3) for d in DS for e in OPEN5),
    SRC_ROWS + " (POST HOC: H1 rule, tolerance 0.3, on name_def minus name raw accuracy)")
_dm = _dc.groupby(["dataset", "K"]).mean()
put("crv_def_clinc_k8_open5", _dm.loc[("clinc150", 8)], SRC_ROWS + " (name_def minus name, raw)", 1)
put("crv_def_clinc_full_open5", _dm.loc[("clinc150", 150)], SRC_ROWS, 1)
# (c) the bank is the full-option bank at every K (hubharness/run.py: evaluate_subset gets the same bank)
SBO = "research_notes/api_unsat/bank_offsubset_share.json (bank_offsubset_share.py)"
bo = json.loads((ROOT / "research_notes" / "api_unsat" / "bank_offsubset_share.json").read_text())
for d in DS:
    put(f"crv_bank_off_k8_{d}_data", bo[d]["8"] * 100, SBO + " (mean over the 30 K=8 subsets)", 0)
put("crv_bank_off_k8_min_data", min(bo[d]["8"] for d in DS) * 100, SBO, 0)
put("crv_bank_off_k8_max_data", max(bo[d]["8"] for d in DS) * 100, SBO, 0)
put("crv_bank_oos_clinc_data", bo["clinc150"]["150"] * 100, SBO + " (out-of-scope training utterances in the CLINC150 bank)", 1)
# (d) H5 as a ratio, and the same top-10 options' share of in-scope errors (CLINC150, K=150, name_def, raw)
_t =rows[(rows.dataset == "clinc150") & (rows.K == 150) & (rows.correction == "raw") & (rows.option_text == "name_def")
          & rows.encoder.isin(OPEN5)].set_index("encoder")
put("crv_h5_err_share_min_open5", _t.top_err_share.min() * 100, SRC_ROWS + " (top-10 options' share of in-scope errors)", 0)
put("crv_h5_err_share_max_open5", _t.top_err_share.max() * 100, SRC_ROWS, 0)
assert np.allclose(sorted(_t.oos_absorbed), sorted(v2["H5"]["per_encoder"][e]["oos_absorbed"] for e in OPEN5))
put("crv_h5_ratio_min_open5", _t.oos_absorbed.min() / (10 / 150), SRC_ROWS + " (OOS absorbed / 10-of-150 share; = verdicts.json H5)", 1)
put("crv_h5_ratio_max_open5", _t.oos_absorbed.max() / (10 / 150), SRC_ROWS, 1)

# verdict files
put("h1_supported_data", int(v1["H1"]["supported"]), "results/phase1/analysis/verdicts.json H1")
put("h1_open_pass_open5", len(v1["H1"]["encoders_passing"]), "verdicts.json H1.encoders_passing")
put("h8_supported_data", int(v1["H8"]["supported"]), "verdicts.json H8")
put("gate_open_pass_open5", sum(1 for e in OPEN5 if v1["phase1_gate"]["per_encoder"][e]["datasets_ge_1.5pt"] >= 3), "verdicts.json phase1_gate")
put("gate_all_pass_all8", len(v1["phase1_gate"]["go_for_encoders"]), "verdicts.json phase1_gate")
put("h2_pass_open5", sum(v1["H2"]["per_encoder"][e]["pass"] for e in OPEN5), "verdicts.json H2")
put("h3_datasets_data", v1["H3"]["datasets_supporting"], "verdicts.json H3")
for e in ALL8:
    put(f"h1_datasets_{e.replace('-', '')}_data", v1["H1_per_encoder"][e]["datasets_supporting"], "verdicts.json H1_per_encoder")

# ---------------------------------------------------------------- what K costs (An5)
for scope, encs in [("open5", OPEN5), ("all8", ALL8)]:
    rb = raw_by_k[raw_by_k.encoder.isin(encs)]
    drops = []
    for d in DS:
        a8 = rb[(rb.dataset == d) & (rb.K == 8)].raw.mean()
        am = rb[(rb.dataset == d) & (rb.K == KMAX[d])].raw.mean()
        put(f"raw_drop_{d}_{scope}", (a8 - am) * 100, SRC_SC)
        put(f"raw_acc_{d}_k8_{scope}", a8 * 100, SRC_SC)
        drops.append((a8 - am) * 100)
    put(f"raw_drop_{scope}", float(np.mean(drops)), SRC_SC + " (mean of dataset means)")
rel = sc.merge(raw_by_k, on=["dataset", "encoder", "K"])
rel["share"] = rel.gap / (1 - rel.raw) * 100
for c in ["centring", "centring_inverted_softmax", "sinkhorn"]:
    for d in DS:
        r_ = rel[(rel.correction == c) & (rel.dataset == d) & rel.encoder.isin(OPEN5)].groupby("K").share.mean()
        put(f"share_{c}_{d}_k8_open5", r_.loc[8], SRC_SC + " (An5: gap / raw error, mean of encoder ratios)", 1)
        put(f"share_{c}_{d}_full_open5", r_.loc[KMAX[d]], SRC_SC + " (An5)", 1)

# ---------------------------------------------------------------- league at K_max
for scope, encs in SCOPES.items():
    k = kt[kt.encoder.isin(encs)]
    for c in CORR:
        x = k[k.correction == c]
        put(f"mean_gain_{c}_{scope}", x.gain.mean() * 100, SRC_KT)
        put(f"n_better_{c}_{scope}", int(((x.p_holm < .05) & (x.gain > 0)).sum()), SRC_KT + " (McNemar + Holm < .05)")
        put(f"n_worse_{c}_{scope}", int(((x.p_holm < .05) & (x.gain < 0)).sum()), SRC_KT)
        put(f"worst_{c}_{scope}", x.gain.min() * 100, SRC_KT)
        for d in DS:
            put(f"mean_gain_{c}_{d}_{scope}", x[x.dataset == d].gain.mean() * 100, SRC_KT)
            put(f"n_worse_{c}_{d}_{scope}", int(((x.dataset == d) & (x.p_holm < .05) & (x.gain < 0)).sum()), SRC_KT)
    worse = k[(k.p_holm < .05) & (k.gain < 0)]
    put(f"n_worse_total_{scope}", len(worse), SRC_KT)
    put(f"n_worse_massive_{scope}", int((worse.dataset == "massive_en").sum()), SRC_KT)
put("n_pairs_open5", len(OPEN5) * len(DS), "design")
put("n_pairs_all8", len(ALL8) * len(DS), "design")
put("n_centring_positive_open5", int((kt[(kt.correction == "centring") & kt.encoder.isin(OPEN5)].gain > 0).sum()), SRC_KT)
put("n_centring_positive_all8", int((kt[(kt.correction == "centring")].gain > 0).sum()), SRC_KT)

# An17: two-way bootstrap (datasets x encoders resampled independently) of pairwise mean differences, open5
piv = kt[kt.encoder.isin(OPEN5)].pivot_table(index="dataset", columns=["encoder", "correction"], values="gain") * 100
def boot_diff(a, b, B=4000):
    out = []
    for _ in range(B):
        ds = RNG.choice(DS, len(DS), replace=True)
        es = RNG.choice(OPEN5, len(OPEN5), replace=True)
        vals = [piv.loc[d, (e, a)] - piv.loc[d, (e, b)] for d in ds for e in es]
        out.append(np.mean(vals))
    return np.percentile(out, [2.5, 97.5])
for a, b in [("sinkhorn", "centring"), ("centring_inverted_softmax", "centring"), ("sinkhorn", "centring_inverted_softmax")]:
    lo, hi = boot_diff(a, b)
    obs = np.mean([piv.loc[d, (e, a)] - piv.loc[d, (e, b)] for d in DS for e in OPEN5])
    put(f"diff_{a}_vs_{b}_open5", obs, SRC_KT + " (An17)")
    put(f"diff_{a}_vs_{b}_lo_open5", lo, SRC_KT + " (An17 two-way bootstrap, 4000 draws)")
    put(f"diff_{a}_vs_{b}_hi_open5", hi, SRC_KT + " (An17)")

# An15: spread between corrections by K (open5)
for d in DS:
    s = sc[(sc.dataset == d) & sc.encoder.isin(OPEN5) & sc.correction.isin(CORR)].groupby(["K", "correction"]).gap.mean().unstack() * 100
    sp = s.max(axis=1) - s.min(axis=1)
    put(f"spread_{d}_k8_open5", sp.loc[8], SRC_SC + " (An15: max - min of 7 fixed open means)")
    put(f"spread_{d}_full_open5", sp.loc[KMAX[d]], SRC_SC + " (An15)")
    put(f"sink_minus_centring_{d}_k8_open5", (s.sinkhorn - s.centring).loc[8], SRC_SC + " (An15)")
    put(f"sink_minus_centring_{d}_full_open5", (s.sinkhorn - s.centring).loc[KMAX[d]], SRC_SC + " (An15)")

# ---------------------------------------------------------------- concentration (E1) and chance (An2)
km = rows[(rows.option_text == "name_def") & (rows.K == rows.dataset.map(KMAX))]
for scope, encs in [("open5", OPEN5), ("all8", ALL8)]:
    r = km[(km.correction == "raw") & km.encoder.isin(encs)]
    bal = r[r.dataset.isin(["clinc150", "banking77"])].busiest_ratio
    put(f"busiest_balanced_{scope}", bal.mean(), SRC_ROWS + " (raw, K_max, busiest_ratio)", 1)
    for d in DS:
        stat = "busiest_ratio" if d in ("clinc150", "banking77") else "max_vs_true"
        put(f"conc_raw_{d}_{scope}", r[r.dataset == d][stat].mean(), SRC_ROWS + f" ({stat})")
cl = km[(km.dataset == "clinc150") & (km.correction == "raw")]
put("clinc_busiest_picks_min_all8", int(cl.busiest_picks.min()), SRC_ROWS)
put("clinc_busiest_picks_max_all8", int(cl.busiest_picks.max()), SRC_ROWS)
put("clinc_true_count_data", int(cl.busiest_true.iloc[0]), SRC_ROWS)
pilot = rows[(rows.option_text == "name") & (rows.dataset == "clinc150") & (rows.K == 150) & (rows.encoder == "bge-large") & (rows.correction == "raw")]
put("pilot_busiest_picks_data", int(pilot.busiest_picks.iloc[0]), SRC_ROWS + " (bge-large, names, K=150)")
open_med = cl[cl.encoder.isin(OPEN5)].sort_values("busiest_ratio")
med = open_med.iloc[len(open_med) // 2]
put("median_encoder_name_data", med.encoder, SRC_ROWS + " (open-median busiest_ratio, CLINC150 raw)")
put("median_encoder_busiest_data", int(med.busiest_picks), SRC_ROWS)

# An2 null: correct with prob = observed accuracy, errors uniform over the other K-1 options; balanced test sets
def null_busiest(n_in, K, acc, reps=400):
    per = n_in // K
    out = np.empty(reps)
    for i in range(reps):
        correct = RNG.binomial(per, acc, size=K)
        n_err = per * K - correct.sum()
        true_of_err = np.repeat(np.arange(K), per - correct)
        shift = RNG.integers(1, K, size=n_err)
        picks = np.bincount((true_of_err + shift) % K, minlength=K) + correct
        out[i] = picks.max() / per
    return out.mean()

an2 = []
r_bal = rows[(rows.option_text == "name_def") & (rows.correction == "raw") & rows.dataset.isin(["clinc150", "banking77"]) & rows.encoder.isin(OPEN5)]
for (d, K), g in r_bal.groupby(["dataset", "K"]):
    sub = g.sample(n=min(len(g), 40), random_state=0)
    nulls = [null_busiest(int(r.n_in), int(K), float(r.accuracy), reps=200 if K < 150 else 300) for r in sub.itertuples()]
    obs = sub.busiest_ratio.values
    ex = obs / np.array(nulls)
    boot = [np.mean(RNG.choice(ex, len(ex))) for _ in range(1000)]
    an2.append(dict(dataset=d, K=int(K), observed=float(obs.mean()), null=float(np.mean(nulls)), excess=float(ex.mean()),
                    excess_lo=float(np.percentile(boot, 2.5)), excess_hi=float(np.percentile(boot, 97.5))))
an2 = pd.DataFrame(an2)
an2.to_csv(OUT / "data_an2_chance.csv", index=False)
for d in ["clinc150", "banking77"]:
    a = an2[an2.dataset == d].set_index("K")
    put(f"null_busiest_{d}_full_data", a.loc[KMAX[d], "null"], "paper/data_an2_chance.csv (An2 simulation)")
    put(f"excess_{d}_k8_open5", a.loc[8, "excess"], "paper/data_an2_chance.csv (An2)")
    put(f"excess_{d}_full_open5", a.loc[KMAX[d], "excess"], "paper/data_an2_chance.csv (An2)")
    put(f"obs_busiest_{d}_k8_open5", a.loc[8, "observed"], "paper/data_an2_chance.csv (An2)")
put("null_busiest_balanced_data", an2[an2.K == an2.dataset.map(KMAX)].null.mean(), "paper/data_an2_chance.csv (An2)", 1)
rises = all(an2[an2.dataset == d].set_index("K").loc[KMAX[d], "excess_lo"] > an2[an2.dataset == d].set_index("K").loc[8, "excess_hi"] for d in ["clinc150", "banking77"])
put("an2_rises_beyond_chance_data", int(rises), "An2 criterion (CIs of full set vs K=8 do not overlap, both balanced sets)")

# ---------------------------------------------------------------- option text (E4), H3 (E9)
raw_all = rows[(rows.correction == "raw") & (rows.K == rows.dataset.map(KMAX))]
for scope, encs in [("open5", OPEN5), ("all8", ALL8)]:
    x = raw_all[raw_all.encoder.isin(encs)].pivot_table(index="dataset", columns="option_text", values="accuracy") * 100
    dlt = x.name_def - x.name
    put(f"deftext_gain_min_{scope}", dlt.min(), SRC_ROWS + " (raw, K_max, name_def - name)", 1)
    put(f"deftext_gain_max_{scope}", dlt.max(), SRC_ROWS, 1)
for d in DS:
    stat = "busiest_ratio" if d in ("clinc150", "banking77") else "max_vs_true"
    for e in ["bge-small", "bge-large"]:
        put(f"conc_{e.replace('-', '')}_{d}_data", km[(km.encoder == e) & (km.dataset == d) & (km.correction == "raw")][stat].iloc[0], SRC_ROWS)

# Spearman: raw accuracy vs best-of-7 gain (8 encoders)
racc = km[km.correction == "raw"].groupby("encoder").accuracy.mean()
bgain = bt["all8"][bt["all8"].K == bt["all8"].dataset.map(KMAX)].groupby("encoder").gap.mean()
put("rho_rawacc_gain_all8", spearmanr(racc.loc[ALL8], bgain.loc[ALL8]).correlation, SRC_ROWS + " + " + SRC_SC)
put("best_gain_mean_open5", bgain.loc[OPEN5].mean(), SRC_SC)
put("best_gain_mean_api3", bgain.loc[API3].mean(), SRC_SC)

# ---------------------------------------------------------------- MASSIVE mechanism
mm = km[(km.dataset == "massive_en") & km.encoder.isin(OPEN5)].groupby("correction")[["busiest_ratio", "max_vs_true"]].mean()
for c in ["raw", "centring", "sinkhorn", "centring_inverted_softmax", "inverted_softmax"]:
    put(f"massive_br_{c}_open5", mm.loc[c, "busiest_ratio"], SRC_ROWS)
    put(f"massive_mvt_{c}_open5", mm.loc[c, "max_vs_true"], SRC_ROWS)

# ---------------------------------------------------------------- An14 split-half selection at the full set
agree, heldout_loss = 0, []
for d in DS:
    for e in OPEN5:
        arrs = {c: np.load(R / f"phase1/correct__{e}__{d}__name_def__{c}.npy").astype(float) for c in ["raw"] + CORR}
        n = len(arrs["raw"])
        idx = RNG.permutation(n)
        A, B = idx[: n // 2], idx[n // 2:]
        gA = {c: arrs[c][A].mean() - arrs["raw"][A].mean() for c in CORR}
        gB = {c: arrs[c][B].mean() - arrs["raw"][B].mean() for c in CORR}
        cA, cB = max(gA, key=gA.get), max(gB, key=gB.get)
        agree += cA == cB
        heldout_loss.append((gB[cB] - gB[cA]) * 100)
put("splithalf_agree_open5", agree, "results/phase1/correct__*.npy (An14: best chosen on a random half)")
put("splithalf_heldout_loss_open5", float(np.mean(heldout_loss)), "An14: mean shortfall on half B of the half-A choice, points")

# ---------------------------------------------------------------- Phase 2
h4 = v2["H4"]["cells"]
put("h4_pass_open5", v2["H4"]["n_pass"], "results/phase2/verdicts.json H4")
put("h4_cells_open5", v2["H4"]["n_required"], "verdicts.json H4")
put("h4_ratio_min_open5", min(c["conf_ratio"] for c in h4), "verdicts.json H4.cells")
put("h4_ratio_max_open5", max(c["conf_ratio"] for c in h4), "verdicts.json H4.cells")
put("h4_auroc_min_open5", min(c["auroc_correct_vs_hub_err"] for c in h4), "verdicts.json H4.cells")
put("h4_auroc_max_open5", max(c["auroc_correct_vs_hub_err"] for c in h4), "verdicts.json H4.cells")
put("h4_auroc_lo_min_open5", min(c["h4_auroc_lo"] for c in h4), "verdicts.json H4.cells", 3)
h5 = v2["H5"]["per_encoder"]
put("h5_pass_open5", sum(h5[e]["pass"] for e in OPEN5), "verdicts.json H5")
put("oos_absorbed_min_open5", min(h5[e]["oos_absorbed"] for e in OPEN5) * 100, "verdicts.json H5", 1)
put("oos_absorbed_max_open5", max(h5[e]["oos_absorbed"] for e in OPEN5) * 100, "verdicts.json H5", 1)
oa = kn["oos_absorbed_raw"]
put("oos_absorbed_min_api3", min(oa[e]["oos_absorbed"] for e in API3) * 100, "results/report/key_numbers.json oos_absorbed_raw", 1)
put("oos_absorbed_max_api3", max(oa[e]["oos_absorbed"] for e in API3) * 100, "key_numbers.json", 1)
put("oos_even_share_data", 10 / 150 * 100, "10/150", 1)
put("n_api_fail_absorb_api3", sum(oa[e]["oos_absorbed_lo"] <= 10 / 150 for e in API3), "key_numbers.json oos_absorbed_raw (CI lower bound vs 10/150)")
put("n_cis_holm_auroc_open5", sum("centring_inverted_softmax" in h5[e]["corrections_raising_auroc_holm"] for e in OPEN5), "verdicts.json H5")
cc = cells[(cells.option_text == "name_def") & (cells.dataset == "clinc150") & cells.encoder.isin(OPEN5)]
for c in ["raw", "centring_inverted_softmax", "sinkhorn", "centring"]:
    put(f"clinc_auroc_{c}_open5", cc[cc.correction == c].oos_auroc.mean(), "results/phase2/cells.csv", 3)
    put(f"clinc_acc_{c}_open5", cc[cc.correction == c].accuracy.mean() * 100, "results/phase2/cells.csv", 1)
h6 = v2["H6"]["per_encoder"]
put("h6_pass_open5", sum(h6[e]["pass"] for e in OPEN5), "verdicts.json H6")
put("h6_sink_best_acc_open5", sum(h6[e]["best"]["accuracy"] == ["sinkhorn"] for e in OPEN5), "verdicts.json H6")
put("h6_cis_best_auroc_open5", sum(h6[e]["best"]["oos_auroc"] == ["centring_inverted_softmax"] for e in OPEN5), "verdicts.json H6")
ece = v2["ECE"]
put("ece_raw_data", ece["raw"] * 100, "verdicts.json ECE (median over cells, %)", 1)
put("ece_min_data", min(v for k, v in ece.items() if k != "raw") * 100, "verdicts.json ECE", 1)
put("ece_max_data", max(v for k, v in ece.items() if k != "raw") * 100, "verdicts.json ECE", 1)

# ---------------------------------------------------------------- Phase 3
hb = v3["H7b_ema_drift"]["per_encoder"]
put("h7b_pass_open5", sum(hb[e]["pass"] for e in OPEN5), "results/phase3/verdicts.json H7b")
put("h7b_pass_api3", sum(hb[e]["pass"] for e in API3), "verdicts.json H7b")
hs = v3["H7b_ema_drift_excluding_bge-large_clinc150"]["per_encoder"]
put("h7b_pass_sens_open5", sum(hs[e]["pass"] for e in OPEN5), "verdicts.json H7b sensitivity")
put("h7b_centring_alone_open5", sum(hb[e]["datasets_passing_by_correction"]["centring"] >= 3 for e in OPEN5), "verdicts.json H7b (post hoc)")
for c in ["centring_inverted_softmax", "inverted_softmax"]:
    put(f"h7b_{c}_datasets_max_all8", max(hb[e]["datasets_passing_by_correction"][c] for e in ALL8), "verdicts.json H7b")
dr = online[(online.stream == "drift") & online.encoder.isin(OPEN5)]
st = dr[dr.variant == "static"].groupby(["dataset", "correction"]).accuracy.mean()
em = dr[dr.variant == "ema"].groupby(["dataset", "correction"]).accuracy.mean()
diff = ((em - st).dropna() * 100).rename("ema_minus_static").reset_index()
diff.to_csv(OUT / "data_fig6_ema.csv", index=False)
for c in ["centring", "option_prior", "centring_inverted_softmax", "inverted_softmax"]:
    put(f"ema_minus_static_{c}_open5", diff[diff.correction == c].ema_minus_static.mean(), "results/phase3/online.csv (drift, open)")
put("online_raw_drift_open5", st.xs("raw", level="correction").mean() * 100, "online.csv", 1)

cold_o = cold[cold.encoder.isin(OPEN5)]
true_share = cold_o.new_true_share.mean()
for scope, df in [("open5", cold_o), ("all8", cold)]:
    ts = df.new_true_share.mean()
    for c in ["centring", "option_prior", "whitening", "csls", "inverted_softmax", "centring_inverted_softmax", "sinkhorn"]:
        x = df[(df.correction == c) & (df.variant == "cold")]
        put(f"cold_ratio_{c}_{scope}", x.new_pick_share.mean() / ts, "results/phase3/coldstart.csv (mean pick share / mean true share)")
        put(f"cold_prec_{c}_{scope}", x.new_precision.mean() * 100, "coldstart.csv", 1)
        w = df[(df.correction == c) & (df.variant == "warm")]
        put(f"warm_prec_{c}_{scope}", w.new_precision.mean() * 100, "coldstart.csv", 1)
    warm = df[(df.variant == "warm") & (df.correction != "raw")]
    put(f"warm_ratio_{scope}", warm.new_pick_share.mean() / ts, "coldstart.csv")

# ---------------------------------------------------------------- H7a (pool size)
if "H7a_pool" in v3:
    hp = v3["H7a_pool"]["per_encoder"]
    SRCP = "results/phase3/verdicts.json H7a_pool"
    put("h7a_pass_open5", sum(hp[e]["pass"] for e in OPEN5), SRCP)
    put("h7a_pass_api3", sum(hp[e]["pass"] for e in API3), SRCP)
    put("h7a_supported_data", int(v3["H7a_pool"]["supported"]), SRCP)
    put("h7a_sens_supported_data", int(v3["H7a_pool_excluding_bge-large_clinc150"]["supported"]),
        "results/phase3/verdicts.json H7a_pool_excluding_bge-large_clinc150")
    put("h7a_centring_all4_open5", sum(hp[e]["datasets_passing_by_correction"]["centring"] == 4 for e in OPEN5), SRCP + " (centring passes on 4/4)")
    pool = pd.read_csv(R / "phase3/pool.csv")
    po = pool[pool.encoder.isin(OPEN5)].groupby(["dataset", "correction", "pool_requested"]).gain.mean().mul(100).reset_index()
    po.to_csv(OUT / "data_fig6_pool.csv", index=False)
    SRCPC = "results/phase3/pool.csv (open mean gain over raw, points)"
    for d in DS:
        for c in ["centring", "centring_inverted_softmax", "sinkhorn"]:
            x = po[(po.dataset == d) & (po.correction == c)].set_index("pool_requested").gain
            put(f"pool_{c}_{d}_100_open5", x.loc[100], SRCPC)
            put(f"pool_{c}_{d}_1000_open5", x.loc[1000], SRCPC)
            put(f"pool_{c}_{d}_max_open5", x.loc[x.index.max()], SRCPC + " (largest pool, capped by the training pool)")

# ---------------------------------------------------------------- Arm B (closed decision models; armb/)
AB = R / "arm_b"
if (AB / "cells.csv").exists() and (AB / "verdicts.json").exists():
    ab = pd.read_csv(AB / "cells.csv")
    vb = json.loads((AB / "verdicts.json").read_text())
    SRCB = "results/arm_b/cells.csv (armb/analyse.py)"
    models_b = sorted(ab.model.unique())
    put("armb_n_models_data", len(models_b), SRCB)
    for m in models_b:
        for d, K in [("clinc150", 150), ("massive_en", 60)]:
            x = ab[(ab.model == m) & (ab.dataset == d) & (ab.K == K)].set_index("correction")
            put(f"armb_{m}_{d}_raw_acc_data", x.loc["raw", "accuracy"] * 100, SRCB, 1)
            for c in ["option_prior", "csls", "inverted_softmax", "sinkhorn", "em_prior"]:
                put(f"armb_{m}_{d}_gain_{c}_data", x.loc[c, "gain"] * 100, SRCB, 1)
        x = ab[(ab.model == m) & (ab.dataset == "clinc150") & (ab.K == 150) & (ab.correction == "raw")].iloc[0]
        put(f"armb_{m}_busiest_raw_data", x.busiest_ratio, SRCB)
        # chance level: the cell's own gold labels, observed raw accuracy, errors uniform over the other options
        recs = [json.loads(l) for l in open(AB / m / "clinc150__K150__s0.jsonl", encoding="utf-8")]
        gold = np.array([r["gold"] for r in recs if r["role"] == "in" and r["probs"] is not None])
        acc = x.accuracy
        sims = []
        for _ in range(2000):
            ok = RNG.random(len(gold)) < acc
            pred = np.where(ok, gold, (gold + RNG.integers(1, 150, len(gold))) % 150)
            sims.append(np.bincount(pred, minlength=150).max() / (len(gold) / 150))
        put(f"armb_{m}_busiest_null_data", float(np.mean(sims)), "simulated from results/arm_b gold labels and raw accuracy (2000 draws)")
        put(f"armb_{m}_busiest_null_hi_data", float(np.percentile(sims, 97.5)), "same, 97.5th percentile")
        put(f"armb_{m}_h9_pass_data", int(bool((vb["H9"]["per_model"].get(m) or {}).get("pass"))), "results/arm_b/verdicts.json H9")
        dr = (vb.get("drift") or {}).get(m)
        if dr:
            put(f"armb_{m}_drift_agree_data", dr["argmax_agreement"] * 100, "results/arm_b/verdicts.json drift", 1)
        # refusals (abstentions), from the raw JSONL
        for d, K in [("clinc150", 150)]:
            rr = [json.loads(l) for l in open(AB / m / f"{d}__K{K}__s0.jsonl", encoding="utf-8")]
            last = {}
            for r in rr:
                if r["key"] not in last or r["probs"] is not None:
                    last[r["key"]] = r
            for role in ["in", "oos", "bank"]:
                xs = [r for r in last.values() if r["role"] == role]
                if xs:
                    put(f"armb_{m}_refuse_{role}_k150_data", 100 * np.mean([r["probs"] is None for r in xs]), f"results/arm_b/{m}/{d}__K{K}__s0.jsonl", 1)
    spend = vb.get("spend_usd", {})
    put("armb_spend_total_data", sum(spend.values()), "results/arm_b/run_log.jsonl (logged cost per call)")
    # ranges over the decision models (for the text)
    def rng_put(name, keys, nd):
        vals = [N[k] for k in keys]
        put(f"armb_{name}_min_data", min(vals), SRCB + " (min over models)", nd)
        put(f"armb_{name}_max_data", max(vals), SRCB + " (max over models)", nd)
    rng_put("clinc_raw_acc", [f"armb_{m}_clinc150_raw_acc_data" for m in models_b], 1)
    rng_put("massive_raw_acc", [f"armb_{m}_massive_en_raw_acc_data" for m in models_b], 1)
    rng_put("busiest_raw", [f"armb_{m}_busiest_raw_data" for m in models_b], 2)
    rng_put("busiest_null", [f"armb_{m}_busiest_null_data" for m in models_b], 2)
    for c in ["option_prior", "csls", "inverted_softmax", "sinkhorn", "em_prior"]:
        rng_put(f"massive_gain_{c}", [f"armb_{m}_massive_en_gain_{c}_data" for m in models_b], 1)
        rng_put(f"clinc_gain_{c}", [f"armb_{m}_clinc150_gain_{c}_data" for m in models_b], 1)
    put("armb_h9_pass_count_data", sum(N[f"armb_{m}_h9_pass_data"] for m in models_b), "results/arm_b/verdicts.json H9")
    for k in ["B1", "B2", "B3", "B4"]:
        kk = vb.get(k, {}).get("k_of_4")
        if isinstance(kk, dict):
            for c, v in kk.items():
                put(f"armb_{k}_{c}_k_data", v, "results/arm_b/verdicts.json")
        elif kk is not None:
            put(f"armb_{k}_k_data", kk, "results/arm_b/verdicts.json")
    for k in ["B1", "B2", "B3", "B4"]:
        if k in vb:
            put(f"armb_{k}_verdict_data", vb[k]["verdict"], "results/arm_b/verdicts.json")
    # review_v5 (audit_v5 F9): B3 and B4 need at least 3 of 4 models; the frozen script labels 1/4 and 2/4 "partly
    # supported", the ledger (rows 4.16, 7.4) applies the rule. Print the rule's verdict next to the frozen label.
    for k in ["B3", "B4"]:
        kk = vb.get(k, {}).get("k_of_4")
        if isinstance(kk, int):
            put(f"armb_{k}_rule_verdict_data", "supported" if kk >= 3 else "not supported",
                "results/arm_b/verdicts.json k_of_4 against the pre-registered 3-of-4 rule (research_notes/arm_b/DESIGN.md)")

# ---------------------------------------------------------------- D5 reject option (EXPLORATORY; test split only)
pd5 = R / "reject_test" / "rows.csv"
if pd5.exists():
    SRC5 = "results/reject_test/rows.csv (open-5 mean; scripts/reject_run.py)"
    SRC5S = "results/reject_test/scores.json (scripts/reject_score.py)"
    r5 = pd.read_csv(pd5)
    r5 = r5[r5.encoder.isin(OPEN5)]
    assert (r5["mode"] == "test").all(), "D5: only test rows may enter the paper"
    HOLD = ["clinc150_holdout", "banking77_holdout", "hwu64_holdout", "massive_en_holdout"]
    BASE5 = {"raw": "raw", "cis": "centring_inverted_softmax", "sink": "sinkhorn", "knn": "x_knn_smooth",
             "proto": "x_proto_refine", "centring": "centring"}

    def d5(variant, base, mech, col="oos_auroc", src="gen", n=100):
        q = (r5.variant == variant) & (r5.base == base) & (r5.mech == mech)
        if mech in ("M2", "M3", "M3p", "M5"):
            q &= (r5.pool_src == src) & (r5.pool_n == n)
        x = r5[q]
        assert x.encoder.nunique() == 5, (variant, base, mech, src, n)
        return float(x.groupby("encoder")[col].mean().mean())

    for k, b in BASE5.items():
        put(f"d5_{k}_m0_clinc_open5", d5("clinc_real", b, "M0"), SRC5, 3)
        put(f"d5_acc_{k}_clinc_open5", d5("clinc_real", b, "M0", "acc_in") * 100, SRC5 + " (in-scope accuracy)", 1)
        put(f"d5_op_{k}_m0_clinc_open5", d5("clinc_real", b, "M0", "op_oos_recall") * 100, SRC5 + " (OOS recall, 95% val in-scope kept)", 1)
    for m in ["M3p", "M3", "M4", "M5", "M6"]:
        put(f"d5_{m.lower()}_clinc_open5", d5("clinc_real", "sinkhorn", m), SRC5, 3)
        put(f"d5_op_{m.lower()}_clinc_open5", d5("clinc_real", "sinkhorn", m, "op_oos_recall") * 100,
            SRC5 + " (OOS recall at the operating point)", 1)
    put("d5_m3p_real_clinc_open5", d5("clinc_real", "sinkhorn", "M3p", src="real"), SRC5 + " (real CLINC train OOS pool)", 3)
    put("d5_m5_real_clinc_open5", d5("clinc_real", "sinkhorn", "M5", src="real"), SRC5 + " (real pool)", 3)
    for n in (50, 200):
        put(f"d5_m5_pool{n}_clinc_open5", d5("clinc_real", "sinkhorn", "M5", n=n), SRC5 + f" (pool of {n})", 3)
    put("d5_m5_minus_m6_clinc_open5", d5("clinc_real", "sinkhorn", "M5") - d5("clinc_real", "sinkhorn", "M6"), SRC5, 3)
    hv = {m: [d5(v, "sinkhorn", m) for v in HOLD] for m in ["M3", "M4", "M6"]}
    for v, ds in zip(HOLD, DS):
        for m in hv:
            put(f"d5_{m.lower()}_held_{ds}_open5", hv[m][HOLD.index(v)], SRC5 + " (held-out intents)", 3)
        put(f"d5_knn_m0_held_{ds}_open5", d5(v, "x_knn_smooth", "M0"), SRC5 + " (held-out intents)", 3)
        put(f"d5_sink_m0_held_{ds}_open5", d5(v, "sinkhorn", "M0"), SRC5 + " (held-out intents)", 3)
    for m in hv:
        put(f"d5_{m.lower()}_held_min_open5", min(hv[m]), SRC5 + " (held-out intents, min of 4 datasets)", 3)
        put(f"d5_{m.lower()}_held_max_open5", max(hv[m]), SRC5 + " (held-out intents, max of 4 datasets)", 3)
    drop = [a - b for a, b in zip(hv["M4"], hv["M6"])]
    put("d5_density_drop_held_min_open5", min(drop), SRC5 + " (M4 - M6, held-out)", 2)
    put("d5_density_drop_held_max_open5", max(drop), SRC5 + " (M4 - M6, held-out)", 2)
    put("d5_m1_disc_recall_max_open5",
        float(r5[r5.mech == "M1"].groupby(["variant", "base"]).disc_oos_recall.mean().max()) * 100,
        SRC5 + " (share of OOS queries sent to the text option, max over variants and bases)", 1)
    s5 = json.loads((R / "reject_test" / "scores.json").read_text())
    for v, c in s5["T4"]["bases_M1_below_M0"].items():
        put(f"d5_m1_below_m0_{v}_data", c, SRC5S + " (T4, of 6 bases)")
    put("d5_m1_below_m0_total_data", sum(s5["T4"]["bases_M1_below_M0"].values()), SRC5S + " (T4, of 30)")
    put("d5_t1_enc_sink_data", min(s5["T1"]["encoders_ge_cis"]["sinkhorn"].values()), SRC5S + " (T1, of 5)")
    put("d5_t1_enc_knn_data", min(s5["T1"]["encoders_ge_cis"]["x_knn_smooth"].values()), SRC5S + " (T1, of 5)")
    for t in ["T1", "T2", "T3", "T4", "T5"]:
        put(f"d5_{t}_data", "supported" if s5[t]["supported"] else "not supported", SRC5S)
    assert abs(N["d5_m4_clinc_open5"] - round(s5["T1"]["cis_M0"], 3)) < 1e-9

# ---------------------------------------------------------------- Beyond the frozen seven (EXPLORATORY; extension TEST_ADDENDUM.md)
pb7 = R / "ext_test" / "summary.json"
if pb7.exists():
    S7 = "results/ext_test/summary.json (scripts/ext_test.py; TEST_ADDENDUM.md hashed in prereg/EXTENSION.sha256, 453b4f9)"
    s7 = json.loads(pb7.read_text())
    d7 = json.loads((R / "ext_test" / "dedup_summary.json").read_text())
    assert s7["raw_identical_to_phase1"] and s7["max_raw_diff"] == 0.0
    D7 = "results/ext_test/dedup_summary.json (scripts/ext_dedup.py)"
    for pre, c in [("knn", "x_knn_smooth"), ("proto", "x_proto_refine")]:
        x = s7[c]
        put(f"b7_{pre}_vs_cis_open5", x["R1_mean_gain_vs_cIS_pts"], S7, 2)
        put(f"b7_{pre}_ge_cis_open5", x["R1_cells_ge_cIS"], S7)
        put(f"b7_{pre}_vs_raw_open5", x["mean_gain_vs_raw_pts"], S7, 2)
        put(f"b7_{pre}_below_raw_open5", x["cells_below_raw"], S7)
        put(f"b7_{pre}_massive_above_open5", x["R2_massive_encoders_above_raw"], S7)
        for ref, nm in [("centring_inverted_softmax", "cis"), ("raw", "raw")]:
            put(f"b7_{pre}_sigbetter_{nm}_open5", x["mcnemar_holm"][ref]["sig_better"], S7 + " (McNemar, Holm)")
            put(f"b7_{pre}_sigworse_{nm}_open5", x["mcnemar_holm"][ref]["sig_worse"], S7 + " (McNemar, Holm)")
        for d, g in x["per_dataset_gain_vs_raw_pts"].items():
            put(f"b7_{pre}_raw_{d}_open5", g, S7, 2)
        put(f"b7_{pre}_api_vs_raw_api3", x["api_mean_gain_vs_raw_pts"], S7 + " (API encoders, reported only)", 2)
        put(f"b7_{pre}_auroc_open5", s7["R3_clinc_oos_auroc_open"][c], S7 + " (CLINC150 OOS AUROC)", 3)
        for v in ["dedup", "random_drop"]:
            put(f"b7_{pre}_{v}_vs_raw_open5", d7[c][v]["gain_vs_raw_pts"], D7, 2)
            put(f"b7_{pre}_{v}_vs_cis_open5", d7[c][v]["gain_vs_cis_pts"] if "gain_vs_cis_pts" in d7[c][v] else d7[c][v]["gain_vs_cIS_pts"], D7, 2)
            put(f"b7_{pre}_{v}_ge_cis_open5", d7[c][v]["cells_ge_cIS"], D7)
            put(f"b7_{pre}_{v}_banking77_open5", d7[c][v]["per_dataset_gain_vs_raw_pts"]["banking77"], D7, 2)
        put(f"b7_{pre}_dedup_share_open5", 100 * d7[c]["dedup"]["gain_vs_raw_pts"] / d7[c]["full"]["gain_vs_raw_pts"], D7 + " (dedup / full gain vs raw)", 0)
    put("b7_cis_auroc_open5", s7["R3_clinc_oos_auroc_open"]["centring_inverted_softmax"], S7, 3)
    for d, v in d7["exact_rows_per_dataset"].items():
        put(f"b7_exact_rows_{d}_data", v, D7)
    for d, v in d7["dropped_rows_per_dataset_mean"].items():
        put(f"b7_dropped_rows_{d}_data", v, D7 + " (mean over open encoders)", 0)
    # R4 (H1 growth rule per correction), parsed from the plain-text report
    for line in (R / "ext_test" / "R4.txt").read_text().splitlines():
        m = re.match(r"x_(knn_smooth|proto_refine) (\w+) (\d)/5 K \[([^\]]*)\] mean gain pts \[([^\]]*)\]", line.strip())
        if m:
            pre = "knn" if m.group(1) == "knn_smooth" else "proto"
            gains = [float(g) for g in m.group(5).split(",")]
            put(f"b7_{pre}_r4_{m.group(2)}_open5", int(m.group(3)), "results/ext_test/R4.txt (frozen H1 rule)")
            put(f"b7_{pre}_k8_{m.group(2)}_open5", gains[0], "results/ext_test/R4.txt", 2)
            put(f"b7_{pre}_kmax_{m.group(2)}_open5", gains[-1], "results/ext_test/R4.txt", 2)

# ---------------------------------------------------------------- X5: neighbourhood baselines (2026-12-05)
px5 = R / "x5" / "summary.json"
if px5.exists():
    SX5 = "results/x5/summary.json (scripts/x5_test.py; design hashed in research_notes/x5_baselines/X5.sha256, ae2402e)"
    x5 = json.loads(px5.read_text())
    assert x5["n_pairs"] == 20 and all(v < 1e-12 for v in x5["validity_max_abs_diff"].values())
    assert abs(x5["x_knn_smooth"]["mean_gain_vs_raw_pts"] - N["b7_knn_vs_raw_open5"]) < 0.006
    for c, pre in [("x5_lame", "lame"), ("x5_label_spreading", "ls"), ("x5_t3a", "t3a"),
                   ("x5_lame_rawbase", "lameraw"), ("x5_label_spreading_rawbase", "lsraw"), ("x5_t3a_rawbase", "t3araw")]:
        r = x5[c]
        put(f"x5_{pre}_vs_raw_open5", r["mean_gain_vs_raw_pts"], SX5, 2)
        put(f"x5_{pre}_vs_knn_open5", r["mean_diff_vs_knn_pts"], SX5, 2)
        put(f"x5_{pre}_knnge_open5", r["pairs_knn_ge"], SX5)
        put(f"x5_{pre}_below_raw_open5", r["pairs_below_raw"], SX5)
        put(f"x5_{pre}_sigbetter_knn_open5", r["vs_knn_sig_better"], SX5 + " (McNemar vs kNN smoothing, Holm)")
        put(f"x5_{pre}_sigworse_knn_open5", r["vs_knn_sig_worse"], SX5 + " (McNemar vs kNN smoothing, Holm)")
        put(f"x5_{pre}_massive_open5", r["per_dataset_gain_vs_raw_pts"]["massive_en"], SX5, 2)
        put(f"x5_{pre}_massive_above_open5", r["massive_encoders_above_raw"], SX5)
        for d, g in r["per_dataset_gain_vs_raw_pts"].items():
            put(f"x5_{pre}_raw_{d}_open5", g, SX5, 2)
        if "clinc_oos_auroc_open" in r:
            put(f"x5_{pre}_auroc_open5", r["clinc_oos_auroc_open"], SX5 + " (CLINC150 OOS AUROC)", 3)
    for c, pre in [("x5_lame", "lame"), ("x5_label_spreading", "ls"), ("x5_t3a", "t3a"), ("x_knn_smooth", "knn")]:
        put(f"x5_{pre}_dedup_vs_raw_open5", x5["dedup"][c]["gain_vs_raw_pts"], SX5 + " (bank without near-copies)", 2)
        put(f"x5_{pre}_dedup_share_open5", x5["dedup"][c]["share_of_full_gain_pct"], SX5 + " (dedup / full gain)", 0)
    sel = x5["selection"]
    put("x5_lame_k_sel_data", sel["cis"]["lame"], "results/x5/selection.json")
    put("x5_ls_alpha_sel_data", sel["cis"]["label_spreading"], "results/x5/selection.json")
    put("x5_t3a_m_sel_data", "all" if sel["cis"]["t3a"] == -1 else sel["cis"]["t3a"], "results/x5/selection.json")
    put("abs_t3a_round_open5", int(round(x5["x5_t3a"]["mean_gain_vs_raw_pts"])), SX5 + " (abstract, rounded)")
    put("x5_knn_auroc_open5", x5["x_knn_smooth"]["clinc_oos_auroc_open"], SX5 + " (CLINC150 OOS AUROC)", 3)
    put("x5_cis_auroc_open5", x5["centring_inverted_softmax"]["clinc_oos_auroc_open"], SX5 + " (CLINC150 OOS AUROC)", 3)
    put("x5_npred_held_data", sum(bool(v) for v in x5["predictions"].values()), SX5 + " (X5-P1..P5)")
    put("x5_npred_data", len(x5["predictions"]), SX5)
    # size of the validation screen that chose kNN smoothing (review v9, wording fix 12)
    import sys  # noqa: E402
    sys.path.insert(0, str(ROOT))
    from hubharness.corrections_ext import GRIDS as _XG  # noqa: E402
    put("screen_ncorr_data", len(_XG), "hubharness/corrections_ext.py GRIDS (corrections screened on validation)")
    put("screen_nsettings_data", sum(len(g) for _, g in _XG.values()), "hubharness/corrections_ext.py GRIDS (settings)")

# ---------------------------------------------------------------- X5-ext: T3A on API encoders and under skew (2026-12-05)
pxe = R / "x5" / "ext_summary.json"
if pxe.exists():
    SXE = "results/x5/ext_summary.json (scripts/x5_skew.py; design hashed in research_notes/x5_baselines/X5_EXT.sha256, e551d58)"
    xe = json.loads(pxe.read_text())
    assert all(v < 1e-12 for v in xe["api"]["validity_max_abs_diff"].values())
    for c, pre in [("x_knn_smooth", "knn"), ("x5_t3a", "t3a"), ("x5_t3a_rawbase", "t3araw")]:
        r = xe["api"][c]
        put(f"xe_{pre}_vs_raw_api3", r["mean_gain_vs_raw_pts"], SXE, 2)
        put(f"xe_{pre}_below_raw_api3", r["pairs_below_raw"], SXE)
        for e, v in r["per_encoder_gain_vs_raw_pts"].items():
            put(f"xe_{pre}_{e.replace('-', '')}_api3", v, SXE, 2)
        if c != "x_knn_smooth":
            put(f"xe_{pre}_vs_knn_api3", r["mean_diff_vs_knn_pts"], SXE, 2)
            put(f"xe_{pre}_sigbetter_knn_api3", r["vs_knn_sig_better"], SXE + " (McNemar vs kNN smoothing, Holm over 12)")
            put(f"xe_{pre}_sigworse_knn_api3", r["vs_knn_sig_worse"], SXE + " (McNemar vs kNN smoothing, Holm over 12)")
    _sg = xe["skew_mean_gain_vs_raw_pts"]
    for key, row in _sg.items():
        d, sv = key.split("|")
        st = {"0.0": "0", "0.5": "05", "1.0": "1", "1.5": "15"}[sv]
        for c, pre in [("x_knn_smooth", "knn"), ("x5_t3a", "t3a"), ("x5_t3a_rawbase", "t3araw")]:
            put(f"xe_{pre}_{d}_s{st}_open5", row[c], SXE + " (mean gain over raw, 5 open encoders x 3 seeds)", 1)
    for pre, c in [("t3a", "x5_t3a"), ("t3araw", "x5_t3a_rawbase"), ("knn", "x_knn_smooth")]:
        for st, sv in [("0", "0.0"), ("05", "0.5"), ("1", "1.0"), ("15", "1.5")]:
            vals = [_sg[f"{d}|{sv}"][c] for d in ("clinc150", "banking77")]
            put(f"xe_{pre}_s{st}_min_open5", min(vals), SXE, 1)
            put(f"xe_{pre}_s{st}_max_open5", max(vals), SXE, 1)
    put("xe_npred_held_data", sum(bool(v) for v in xe["predictions"].values()), SXE + " (XA1, XA2, XS1-XS3)")
    put("xe_npred_data", len(xe["predictions"]), SXE)

# ---------------------------------------------------------------- T3A on decision models (2026-12-05)
pdt = R / "x5" / "decision_t3a_summary.json"
if pdt.exists():
    SDT = ("results/x5/decision_t3a_summary.json (copied from hub-options aaaa182 results/decision/; "
           "scripts/t3a_decision.py; prereg docs/t3a_decision_prereg.md, hashed in docs/t3a_decision.sha256)")
    dt = json.loads(pdt.read_text())
    assert all(v < 1e-12 for v in dt["validity_max_abs_diff"].values())
    for smp in ["open", "hosted"]:
        r = dt[smp]
        put(f"dt_{smp}_npairs_data", r["n_pairs"], SDT)
        put(f"dt_{smp}_nmodels_data", len(r["models"]), SDT)
        for c, pre in [("knn_smooth", "knn"), ("knn_smooth_raw", "knnraw"), ("knn_smooth+prior", "knnprior"),
                       ("t3a", "t3a"), ("t3a_raw", "t3araw"), ("t3a+prior", "t3aprior")]:
            put(f"dt_{smp}_{pre}_vs_raw_data", r["mean_gain_vs_raw_pts"][c], SDT + " (mean gain over raw, dev)", 2)
            put(f"dt_{smp}_{pre}_below_raw_data", r["pairs_below_raw"][c], SDT)
        for t, k, pre in [("t3a", "knn_smooth", "t3a"), ("t3a_raw", "knn_smooth_raw", "t3araw"),
                          ("t3a+prior", "knn_smooth+prior", "t3aprior")]:
            q = r[f"{t}_vs_{k}"]
            put(f"dt_{smp}_{pre}_vs_knn_data", q["mean_diff_pts"], SDT, 2)
            put(f"dt_{smp}_{pre}_sigbetter_data", q["sig_better"], SDT + " (McNemar vs the kNN partner, Holm)")
            put(f"dt_{smp}_{pre}_sigworse_data", q["sig_worse"], SDT + " (McNemar vs the kNN partner, Holm)")
    put("dt_npred_held_data", sum(bool(v) for v in dt["predictions"].values()), SDT + " (D1-D4)")
    put("dt_npred_data", len(dt["predictions"]), SDT)

# ---------------------------------------------------------------- Pre-specified follow-up (SCORING.md; scripts/ext_score.py)
pext = R / "ext_datasets" / "scores.json"
if pext.exists():
    SRCX = "results/ext_datasets/scores.json (scripts/ext_score.py, SCORING.md; commit 67eb73e)"
    sx = json.loads(pext.read_text())
    vx = sx["verdicts"]
    put("ext_P1_mtop_verdict_data", vx["P1_mtop_en"], SRCX)
    for p in ("P2", "P3"):
        put(f"ext_{p}_verdict_data", vx[p].split(" (")[0], SRCX)
    PRETTY_N = {"centring": "centring", "whitening": "whitening", "option_prior": "the option prior", "csls": "CSLS",
                "inverted_softmax": "inverted softmax", "centring_inverted_softmax": "centring + IS",
                "sinkhorn": "Sinkhorn"}
    for p in ("P1_jobbert_esco",):
        if p in vx:
            put(f"ext_{p.replace('jobbert_esco', 'job')}_verdict_data", vx[p].split(" (")[0], SRCX)
    for pre, ds in [("mtop", "mtop_en"), ("job", "jobbert_esco"), ("jobbal", "jobbert_esco_bal")]:
        if ds not in sx["datasets"]:
            continue
        mx = sx["datasets"][ds]
        assert not mx["missing_encoders"], ds
        put(f"ext_{pre}_kmax_data", mx["K_max"], SRCX)
        put(f"ext_{pre}_P1_pass_open5", mx["P1_encoders_pass"], SRCX)
        for k, v in mx["best_gain_by_K_mean_pts"].items():
            put(f"ext_{pre}_best_k{k}_open5", v, SRCX + " (best of 7, mean over open encoders)")
        put(f"ext_{pre}_raw_acc_open5", mx["mean_acc_at_kmax"]["raw"] * 100, SRCX, 1)
        for c in CORR:
            put(f"ext_{pre}_gain_{c}_open5", mx["mean_gain_at_kmax_pts"][c], SRCX + " (mean gain at K_max)")
            put(f"ext_{pre}_acc_{c}_open5", mx["mean_acc_at_kmax"][c] * 100, SRCX + " (mean accuracy at K_max)")
            put(f"ext_{pre}_below_{c}_open5", mx["below_raw_at_kmax"][c], SRCX)
            put(f"ext_{pre}_above_{c}_open5", mx["above_raw_at_kmax"][c], SRCX)
            mc = {e: mx["mcnemar_holm_kmax"][e][c] for e in OPEN5}
            put(f"ext_{pre}_sigworse_{c}_open5", sum(m["net"] < 0 and m["p_holm"] < 0.05 for m in mc.values()),
                SRCX + " (McNemar, Holm, net < 0)")
            put(f"ext_{pre}_sigbetter_{c}_open5", sum(m["net"] > 0 and m["p_holm"] < 0.05 for m in mc.values()),
                SRCX + " (McNemar, Holm, net > 0)")
            nets = [m["net"] for m in mc.values()]
            put(f"ext_{pre}_netmin_{c}_open5", min(nets), SRCX)
            put(f"ext_{pre}_netmax_{c}_open5", max(nets), SRCX)
            g = [mx["gain_at_kmax_pts"][c][e] for e in OPEN5]
            put(f"ext_{pre}_gainmin_{c}_open5", min(g), SRCX)
            put(f"ext_{pre}_gainmax_{c}_open5", max(g), SRCX)
        best = max(CORR, key=lambda c: mx["mean_acc_at_kmax"][c])
        put(f"ext_{pre}_best_corr_data", PRETTY_N.get(best, best), SRCX + " (highest mean accuracy at K_max)")
    pc = vx.get("paired_bal_minus_nat_kmax", {})
    if pc:
        # review_v5 M1: scores.json takes this difference of gains already rounded to 2 dp (6.08 for a true 6.0736), so
        # recompute it unrounded from the per-row CSVs with ext_score.py's recipe (name_def, mean over subsets at K_max)
        _xr = pd.concat([pd.read_csv(p) for p in sorted((R / "ext_datasets" / "parts").glob("jobbert_esco*/*/rows.csv"))])
        _xa = _xr[(_xr.option_text == "name_def") & _xr.encoder.isin(OPEN5)].groupby(
            ["dataset", "encoder", "correction", "K"]).accuracy.mean()
        _xg = lambda ds, c, e: (_xa[(ds, e, c, sx["datasets"][ds]["K_max"])] - _xa[(ds, e, "raw", sx["datasets"][ds]["K_max"])]) * 100
    for c, d in pc.items():
        d = {e: _xg("jobbert_esco_bal", c, e) - _xg("jobbert_esco", c, e) for e in OPEN5}
        assert all(abs(d[e] - pc[c][e]) < 0.011 for e in OPEN5), (c, d, pc[c])  # agrees with scores.json up to its rounding
        SRCP = "results/ext_datasets/parts/jobbert_esco*/*/rows.csv (balanced minus natural gain at K_max, same encoder; unrounded)"
        put(f"ext_paired_{c}_min_open5", min(d.values()), SRCP)
        put(f"ext_paired_{c}_max_open5", max(d.values()), SRCP)
    if "jobbert_esco" in sx["datasets"]:
        put("ext_job_test_cv_data", 3.35, "research_notes/extension/DESIGN.md §8 (computed before scoring)")
        put("ext_job_test_max_data", 65, "research_notes/extension/DESIGN.md §8 (computed before scoring)")
    if "mtop_en" in sx["datasets"]:
        mx = sx["datasets"]["mtop_en"]
        put("ext_mtop_centring_bgesmall_gain_open5", mx["gain_at_kmax_pts"]["centring"]["bge-small"], SRCX)
        put("ext_mtop_centring_bgesmall_net_open5", mx["mcnemar_holm_kmax"]["bge-small"]["centring"]["net"], SRCX)
        put("ext_mtop_centring_modernbert_gain_open5", mx["gain_at_kmax_pts"]["centring"]["modernbert"], SRCX)
        # imbalance of the MTOP test set, computed from the data before any scoring and recorded in the design
        put("ext_mtop_test_cv_data", 2.19, "research_notes/extension/DESIGN.md §8 (computed before scoring)")
        put("ext_massive_test_cv_design_data", 0.95, "research_notes/extension/DESIGN.md §8 (same computation as MTOP)")
        put("ext_mtop_test_max_data", 12.2, "research_notes/extension/DESIGN.md §8 (computed before scoring)", 1)

# ---------------------------------------------------------------- An6 / An9 (from paper/scripts/an6_an9.py)
p69 = OUT / "data_an6_an9.json"
if p69.exists():
    a69 = json.loads(p69.read_text())
    SRC69 = "paper/data_an6_an9.json (paper/scripts/an6_an9.py)"
    for d in DS:
        x = a69[d]["train_max_over_mean"]
        put(f"imb_{d}_data", x, SRC69 + " (train max / mean)")
        put(f"imbcv_{d}_data", a69[d]["test_cv"], SRC69 + " (test CV)")
        word = "even" if x < 1.25 else ("near-even" if x < 2 else "skewed")
        put(f"imbword_{d}_data", word, SRC69 + " (thresholds pre-committed in OUTLINE.md ground rule 8)")
    for c in CORR:
        put(f"an9_even_{c}_open5", float(np.mean([a69["an9_massive"][c][e]["even"] for e in OPEN5])), SRC69 + " (An9, even test prior)")
        put(f"an9_natural_{c}_open5", float(np.mean([a69["an9_massive"][c][e]["natural"] for e in OPEN5])), SRC69 + " (An9, natural)")

# ---------------------------------------------------------------- Decision models off the ceiling (EXPLORATORY; DEV splits)
# Copied read-only from the C:\repos\hub-options harness into results/api_dev/ (see results/api_dev/PROVENANCE.md).
APD = R / "api_dev"
if (APD / "cross_pair.csv").exists():
    from scipy.stats import spearmanr
    SMALL = ["kev-0.8b", "openjev-1.7b", "or-kev-4b"]  # small open-weight models, served as decision APIs
    SD = "results/api_dev/arm_b_dev*.csv (hub-options d307108)"
    dev = pd.concat([pd.read_csv(APD / f"arm_b_dev{s}.csv") for s in ["", "_banking77", "_hwu64", "_massive_en"]])
    put("dapi_n_routes_clinc_data", dev[dev.dataset == "clinc150"].model.nunique(), SD)
    put("dapi_n_models_other_data", dev[dev.dataset == "banking77"].model.nunique(), SD)
    rw = dev[dev.correction == "raw"]
    put("dapi_n_dev_data", int(rw.n_dev.max()), SD)
    put("dapi_n_bank_data", int(rw.n_bank.max()), SD)
    cl = rw[~rw.model.isin(SMALL)]
    put("dapi_closed_clinc_raw_min_data", cl[cl.dataset == "clinc150"].acc.min() * 100, SD, 1)
    put("dapi_closed_clinc_raw_max_data", cl[cl.dataset == "clinc150"].acc.max() * 100, SD, 1)
    put("dapi_closed_other_raw_min_data", cl[cl.dataset != "clinc150"].acc.min() * 100, SD, 1)
    put("dapi_closed_other_raw_max_data", cl[cl.dataset != "clinc150"].acc.max() * 100, SD, 1)
    sm = rw[rw.model.isin(SMALL) & (rw.dataset == "clinc150")]
    put("dapi_small_clinc_raw_min_data", sm.acc.min() * 100, SD, 1)
    put("dapi_small_clinc_raw_max_data", sm.acc.max() * 100, SD, 1)
    sig = dev[(dev.p_holm < 0.05) & (dev.gain > 0)]
    put("dapi_holm_cells_data", len(sig), SD + " (Holm p < 0.05, gain > 0)")
    put("dapi_holm_cells_small_data", int(sig.model.isin(SMALL).sum()), SD)
    sc_ = sig[~sig.model.isin(SMALL)]
    put("dapi_holm_cells_closed_data", len(sc_), SD)
    assert set(sc_.dataset) == {"hwu64"}, sc_
    put("dapi_holm_closed_gain_max_data", sc_.gain.max() * 100, SD, 1)
    put("dapi_holm_small_gain_max_data", sig[sig.model.isin(SMALL)].gain.max() * 100, SD, 1)
    SA = "results/api_dev/arm_b_all_methods.csv (hub-options 8a194a5)"
    am = pd.read_csv(APD / "arm_b_all_methods.csv")
    rawacc = am[am.method == "raw"].set_index(["dataset", "model"]).acc
    put("dapi_pairs_data", len(rawacc), SA)
    for meth, kk in [("sinkhorn", "sink"), ("csls", "csls"), ("inverted_softmax", "is")]:
        x = am[am.method == meth].set_index(["dataset", "model"])
        put(f"dapi_{kk}_hurt_data", int((x.gain_hi < 0).sum()), SA + " (95% CI below 0)")
        put(f"dapi_{kk}_help_data", int((x.gain_lo > 0).sum()), SA + " (95% CI above 0)")
        put(f"dapi_{kk}_rho_acc_data", spearmanr(rawacc.loc[x.index], x.gain).statistic, SA + " (Spearman, raw acc vs gain)")
    put("dapi_rawprior_massive_data", am[(am.method == "raw+prior") & (am.dataset == "massive_en")].gain.mean() * 100, SA, 1)
    SI = "results/api_dev/arm_b_imbalance.csv (hub-options 8a194a5)"
    im = pd.read_csv(APD / "arm_b_imbalance.csv")
    mi = im[im.dataset == "massive_en"]
    put("dapi_massive_models_data", mi.model.nunique(), SI)
    for v, kk in [("raw", "raw"), ("sinkhorn", "sink"), ("sinkhorn_prior", "sinkprior"),
                  ("inverted_softmax", "is"), ("inverted_softmax_prior", "isprior")]:
        put(f"dapi_massive_{kk}_data", mi[mi.variant == v].acc.mean() * 100, SI + " (mean over models)", 1)
    put("dapi_sinkprior_wins_data", int((mi[mi.variant == "sinkhorn_prior"].vs_sinkhorn_lo > 0).sum()), SI)
    put("dapi_isprior_wins_data", int((mi[mi.variant == "inverted_softmax_prior"].vs_inverted_softmax_lo > 0).sum()), SI)
    bal = im[im.dataset != "massive_en"]
    bm = max(bal[bal.variant == "sinkhorn_prior"].groupby("dataset").vs_sinkhorn.mean().abs().max(),
             bal[bal.variant == "inverted_softmax_prior"].groupby("dataset").vs_inverted_softmax.mean().abs().max())
    put("dapi_bal_prior_change_max_data", bm * 100, SI + " (largest |mean prior-aware minus uniform| per balanced dataset)", 1)
    SU = "results/api_dev/unsat_*.csv (hub-options 5592bb4)"
    us = pd.read_csv(APD / "unsat_screen.csv")
    uc = pd.read_csv(APD / "unsat_corrections.csv")
    ur = pd.read_csv(APD / "unsat_replication.csv").set_index("id")
    put("dapi_unsat_n_data", us.dataset.nunique(), SU)
    put("dapi_unsat_raw_min_data", us.acc.min() * 100, SU, 1)
    put("dapi_unsat_raw_max_data", us.acc.max() * 100, SU, 1)
    for d in us.dataset.unique():
        put(f"dapi_unsat_K_{d}_data", int(us[us.dataset == d].K.iloc[0]), SU)
    put("dapi_unsat_pick_ed_max_data", us[us.dataset == "empathetic"].max_pick_over_true.max(), SU, 1)
    put("dapi_unsat_pick_wos_min_data", us[us.dataset == "wos"].max_pick_over_true.min(), SU, 0)
    put("dapi_unsat_pick_wos_max_data", us[us.dataset == "wos"].max_pick_over_true.max(), SU, 0)
    # review_v5 (audit_v5 F5): LEDGAR's dev max ratio, printed in App. J as the same value "for each API"
    _ul = us[us.dataset == "ledgar"].max_pick_over_true
    assert _ul.min() == _ul.max(), _ul.tolist()
    put("dapi_unsat_pick_ledgar_max_data", _ul.max(), SU + " (largest picks / true count over options; equal for the 3 APIs)", 0)
    SKEW = sorted(us[us.prior_max_over_min >= 100].dataset.unique())  # every pilot set but EmpatheticDialogues
    put("dapi_unsat_n_skew_data", len(SKEW), SU)
    put("dapi_unsat_prior_ed_data", us[us.dataset == "empathetic"].prior_max_over_min.iloc[0], SU, 1)
    put("dapi_unsat_prior_skew_min_data", us[us.dataset.isin(SKEW)].prior_max_over_min.min(), SU + " (train max/min label frequency)", 0)
    for meth, kk in [("sinkhorn", "sink"), ("sinkhorn+prior", "sinkprior"), ("inverted_softmax+prior", "isprior")]:
        g = uc[(uc.method == meth) & uc.dataset.isin(SKEW)].gain * 100
        put(f"dapi_unsat_{kk}_skew_min_data", g.min(), SU, 1)
        put(f"dapi_unsat_{kk}_skew_max_data", g.max(), SU, 1)
    jc = uc[(uc.model == "jev-1.14") & (uc.method == "csls") & uc.dataset.isin(["ledgar", "mtop_en"])].gain * 100
    put("dapi_jev_csls_min_data", jc.min(), SU + " (Jev 1.14, CSLS, LEDGAR and MTOP; 1e-12 probability floor)", 1)
    put("dapi_jev_csls_max_data", jc.max(), SU, 1)
    hard = uc[uc.dataset.isin(["ledgar", "empathetic"])]
    put("dapi_hard_cells_data", len(hard), SU)
    put("dapi_hard_help_data", int((hard.gain_lo > 0).sum()), SU + " (95% CI above 0, unadjusted)")
    put("dapi_hard_help_gain_data", hard[hard.gain_lo > 0].gain.max() * 100, SU, 1)
    for rid in ur.index:
        r = ur.loc[rid]
        put(f"dapi_{rid}_diff_data", r["diff"] * 100, SU + " replication", 1)
        put(f"dapi_{rid}_lo_data", r["lo"] * 100, SU + " replication", 1)
        put(f"dapi_{rid}_hi_data", r["hi"] * 100, SU + " replication", 1)
        put(f"dapi_{rid}_n_data", int(r["n_pairs"]), SU + " replication")
        for api, kk in [("jev-1.14", "jev"), ("openai-decisions", "openai"), ("gemini-decision-1", "gemini")]:
            put(f"dapi_{rid}_{kk}_data", r[f"{api}_diff"] * 100, SU + " replication", 1)
        if pd.notna(r["p_holm"]):
            if r["p_holm"] >= 0.01:
                put(f"dapi_{rid}_pholm_data", float(r["p_holm"]), SU + " replication", 2)
            put(f"dapi_{rid}_pexp_data", int(np.floor(np.log10(r["p_holm"]))) + 1, SU + " replication (Holm p < 10^value)")
        put(f"dapi_{rid}_verdict_data", "supported" if str(r["supported"]) == "True" else "not supported", SU)
    rx = pd.read_csv(APD / "unsat_corrections.csv")
    put("dapi_R3_explor_data", ((rx[(rx.dataset == "massive_sw") & (rx.method == "knn_smooth+prior")].vs_rawprior).mean()) * 100,
        SU + " (exploratory 600-query pass, mean over APIs)", 1)
    # WoS test split: CONFIRMATORY under its own pre-registration (hub-options docs/wos_test_prereg.md, 5249170)
    SWT = "results/api_dev/wos_test_confirm.csv (hub-options 4905eda; CONFIRMATORY, separate pre-registration, test split)"
    wt = pd.read_csv(APD / "wos_test_confirm.csv").set_index("id")
    APIS = [("jev-1.14", "jev"), ("openai-decisions", "openai"), ("gemini-decision-1", "gemini")]
    put("dapi_wos_test_npairs_data", int(wt.loc["C1", "n_pairs"]), SWT)
    put("dapi_wos_test_nq_data", int(wt.loc["C1", "jev-1.14_n"]), SWT + " (queries per API)")
    put("dapi_wos_test_refused_data", int(sum(wt.loc["C1", f"{a}_refused"] for a, _ in APIS)), SWT)
    for a, kk in APIS:
        put(f"dapi_wos_test_raw_{kk}_data", wt.loc["C1", f"{a}_acc_raw"] * 100, SWT, 1)
    for cid in ("C1", "C2"):
        r = wt.loc[cid]
        for f in ("diff", "lo", "hi"):
            put(f"dapi_wos_{cid}_{f}_data", r[f] * 100, SWT, 2)
        for a, kk in APIS:
            for f in ("diff", "lo", "hi"):
                put(f"dapi_wos_{cid}_{kk}_{f}_data", r[f"{a}_{f}"] * 100, SWT, 1)
        put(f"dapi_wos_{cid}_aonly_data", int(r["a_only"]), SWT + " (baseline right, method wrong)")
        put(f"dapi_wos_{cid}_bonly_data", int(r["b_only"]), SWT + " (method right, baseline wrong)")
        put(f"dapi_wos_{cid}_pexp_data", int(np.floor(np.log10(r["p_holm"]))) + 1, SWT + " (Holm p < 10^value)")
        put(f"dapi_wos_{cid}_verdict_data", "supported" if str(r["supported"]) == "True" else "not supported", SWT)
        # size relative to the dev replication (R1 for C1, R2 for C2)
        put(f"dapi_wos_{cid}_vs_dev_data", r["diff"] / ur.loc["R1" if cid == "C1" else "R2", "diff"] * 100, SWT + " / unsat_replication.csv", 0)
    # query-clustered bootstrap: POST HOC sensitivity (resamples distinct queries with all their API rows;
    # hub-options 1c623f4 scripts/wos_clustered_bootstrap.py). The pre-registered pair intervals stay confirmatory.
    SCL = "results/api_dev/wos_clustered_bootstrap.csv (hub-options 1c623f4; POST HOC, query-clustered)"
    cl = pd.read_csv(APD / "wos_clustered_bootstrap.csv").set_index("id")
    for cid in ["C1", "C2", "G1", "G2"]:
        for f in ["clu_lo", "clu_hi"]:
            put(f"dapi_wos_{cid}_{f}_data", cl.loc[cid, f] * 100, SCL, 2)
    # four more decision models, dev split, predictions fixed before any call (hub-options 1cd4ef1)
    SWM ="results/api_dev/wos_more_models_{pooled,per_model}.csv (hub-options 6447a43; dev split, predictions fixed before any call)"
    wp = pd.read_csv(APD / "wos_more_models_pooled.csv").set_index("id")
    wm = pd.read_csv(APD / "wos_more_models_per_model.csv")
    new = wm[wm.group == "new"]
    put("dapi_wos_g_nmodels_data", len(new), SWM)
    put("dapi_wos_g_nq_data", int(new.n.iloc[0]), SWM + " (dev queries per model)")
    put("dapi_wos_g_npairs_data", int(wp.loc["C1", "n_pairs"]), SWM)
    for cid, gid in (("C1", "G1"), ("C2", "G2")):
        r = wp.loc[cid]
        for f in ("diff", "lo", "hi"):
            put(f"dapi_wos_{gid}_{f}_data", r[f] * 100, SWM, 2)
        put(f"dapi_wos_{gid}_pexp_data", int(np.floor(np.log10(r["p_holm"]))) + 1, SWM + " (Holm p < 10^value)")
        put(f"dapi_wos_{gid}_verdict_data", "supported" if str(r["supported"]) == "True" else "not supported", SWM)
        put(f"dapi_wos_{gid}_min_data", new[f"{cid}_diff"].min() * 100, SWM + " (per new model)", 1)
        put(f"dapi_wos_{gid}_max_data", new[f"{cid}_diff"].max() * 100, SWM, 1)
        assert (new[f"{cid}_lo"] > 0).all()
    put("dapi_wos_g_raw_min_data", new.acc_raw.min() * 100, SWM, 1)
    put("dapi_wos_g_raw_max_data", new.acc_raw.max() * 100, SWM, 1)
    put("dapi_wos_7_nmodels_data", len(wm), SWM)
    put("dapi_wos_7_ci_pos_data", int(sum((wm[f"{c}_lo"] > 0).sum() for c in ("C1", "C2"))), SWM + " (model x contrast CIs above 0; originals on dev)")
    put("dapi_wos_7_cells_data", 2 * len(wm), SWM)
    assert (wm.C1_diff > 0).all() and (wm.C2_diff > 0).all()
    for c in ("C1", "C2"):
        put(f"dapi_wos_7_rho_{c}_data", float(wm.max_pick_over_true.corr(wm[f"{c}_diff"], method="spearman")),
            SWM + " (Spearman, busiest option's picks / true count vs gain, n = 7; secondary, descriptive)", 2)
    clef = wm[wm.model == "or-clef-flash"].iloc[0]
    put("dapi_wos_clef_raw_data", clef.acc_raw * 100, SWM, 1)
    put("dapi_wos_clef_pick_data", clef.max_pick_over_true, SWM, 1)
    put("dapi_wos_7_pick_max_data", wm.max_pick_over_true.max(), SWM, 1)
    # LEDGAR test split: CONFIRMATORY boundary test under its own pre-registration (hub-options
    # docs/ledgar_test_prereg.md; design and frozen script a9ae579, sign-off d556e74, results b9ff945)
    SLT = "results/api_dev/ledgar_test_confirm.csv (hub-options b9ff945; CONFIRMATORY boundary test, separate pre-registration, test split)"
    SLM = "results/api_dev/ledgar_test_mechanism.csv (hub-options b9ff945; M1, CONFIRMATORY)"
    lt = pd.read_csv(APD / "ledgar_test_confirm.csv").set_index("id")
    lm = pd.read_csv(APD / "ledgar_test_mechanism.csv").set_index("model")
    put("dapi_led_test_nq_data", int(lt.loc["C1", "jev-1.14_n"]), SLT + " (queries per API)")
    put("dapi_led_test_npairs_data", int(lt.loc["C1", "n_pairs"]), SLT)
    assert int(sum(lt.loc["C1", f"{a}_refused"] for a, _ in APIS)) == 0
    for a, kk in APIS:
        put(f"dapi_led_test_raw_{kk}_data", lm.loc[a, "ledgar_acc_raw"] * 100, SLM, 1)
    for cid in ("C1", "C2"):
        r = lt.loc[cid]
        for f in ("diff", "lo", "hi"):
            put(f"dapi_led_{cid}_{f}_data", r[f] * 100, SLT, 2)
        for a, kk in APIS:
            for f in ("diff", "lo", "hi"):
                put(f"dapi_led_{cid}_{kk}_{f}_data", r[f"{a}_{f}"] * 100, SLT, 1)
        put(f"dapi_led_{cid}_aonly_data", int(r["a_only"]), SLT + " (baseline right, method wrong)")
        put(f"dapi_led_{cid}_bonly_data", int(r["b_only"]), SLT + " (method right, baseline wrong)")
        put(f"dapi_led_{cid}_verdict_data", "supported" if str(r["supported"]) == "True" else "not supported", SLT)
    put("dapi_led_C1_p_data", float(lt.loc["C1", "p_mcnemar"]), SLT + " (exact McNemar)", 2)
    put("dapi_led_C2_pexp_data", int(np.floor(np.log10(lt.loc["C2", "p_mcnemar"]))) + 1, SLT + " (McNemar p < 10^value)")
    assert -2 < lt.loc["C1", "lo"] * 100 and lt.loc["C1", "hi"] * 100 < 2 and lt.loc["C2", "hi"] < 0
    for a, kk in APIS:
        put(f"dapi_led_m1_{kk}_led_data", lm.loc[a, "ledgar_top10_err_share"], SLM + " (share of raw errors on the 10 most-picked options)", 2)
        put(f"dapi_led_m1_{kk}_wos_data", lm.loc[a, "wos_top10_err_share"], SLM + " (WoS test, same statistic)", 2)
    put("dapi_led_m1_verdict_data", "supported" if bool(lm.M1_supported.all()) else "not supported", SLM)
    put("dapi_led_busiest_min_data", lm.ledgar_busiest_vs_true.min(), SLM + " (most-picked option's picks / its true count)", 2)
    put("dapi_led_busiest_max_data", lm.ledgar_busiest_vs_true.max(), SLM, 2)
    put("dapi_led_wos_busiest_min_data", lm.wos_busiest_vs_true.min(), SLM + " (WoS test)", 1)
    put("dapi_led_wos_busiest_max_data", lm.wos_busiest_vs_true.max(), SLM, 1)
    _ab = pd.read_csv(APD / "arm_b_dev.csv")
    put("dapi_clef_clinc_raw_data", _ab[(_ab.dataset == "clinc150") & (_ab.model == "or-clef-flash") & (_ab.correction == "raw")].acc.iloc[0] * 100,
        "results/api_dev/arm_b_dev.csv (Clef-flash, CLINC150 dev, raw)", 1)
    SX = "results/api_dev/cross_pair.csv (research_notes/api_unsat/cross_pair.py; POST HOC)"
    cp = pd.read_csv(APD / "cross_pair.csv")
    cc = cp[cp.closed_api.astype(str) == "True"].copy()
    put("dapi_cross_n_data", len(cc), SX)
    put("dapi_cross_n_std_data", int((cc.source == "armB_dev").sum()), SX)
    put("dapi_cross_n_pilot_data", int((cc.source == "unsat_pilot").sum()), SX)
    for y, kk in [("bank_knn", "bank"), ("csls", "csls")]:
        for xv, xk in [("acc", "acc"), ("max_pick_over_true", "pick")]:
            r = spearmanr(cc[xv], cc[y], nan_policy="omit")
            put(f"dapi_cross_{kk}_{xk}_rho_data", float(r.statistic), SX, 2)
            put(f"dapi_cross_{kk}_{xk}_pexp_data", int(np.floor(np.log10(r.pvalue))) + 1, SX + " (p < 10^value)")
    for src, kk in [("armB_dev", "std"), ("unsat_pilot", "pilot")]:
        s_ = cc[cc.source == src]
        put(f"dapi_cross_bank_acc_rho_{kk}_data", float(spearmanr(s_.acc, s_.bank_knn).statistic), SX + f" (within {src})", 2)
    bins = [(0.95, 1.01, "gt95"), (0.85, 0.95, "b85"), (0.75, 0.85, "b75"), (0.0, 0.75, "le75")]
    for lo_, hi_, kk in bins:
        b_ = cc[(cc.acc > lo_) & (cc.acc <= hi_)]
        put(f"dapi_bin_{kk}_n_data", len(b_), SX)
        put(f"dapi_bin_{kk}_bank_data", b_.bank_knn.mean() * 100, SX + " (mean, pooled over sources)", 1)
    put("dapi_bin_le75_pilot_share_data", int((cc[cc.acc <= 0.75].source == "unsat_pilot").sum()), SX)

# ---------------------------------------------------------------- credibility analyses E1-E4 (EXPLORATORY; hashed 97e991b, results 5ea135a)
SCR = ROOT / "results" / "credibility"
# E1: gain ~ raw_err + log2K + excess + C(encoder), CLINC150 and BANKING77, centring / cIS / Sinkhorn
SE1 = "results/credibility/e1_fits.csv (E1, EXPLORATORY; OLS gain ~ raw_err + log2K + excess + C(encoder))"
e1 = pd.read_csv(SCR / "e1_fits.csv")
e1v = json.loads((SCR / "e1_verdict.json").read_text())
put("crv_e1_pass_data", e1v["cells_positive_sig"], "results/credibility/e1_verdict.json")
put("crv_e1_cells_data", e1v["cells"], "results/credibility/e1_verdict.json")
_b = e1[e1.dataset == "banking77"]
_c = e1[e1.dataset == "clinc150"]
assert (_b.p_excess < 0.05).all() and (_b.b_excess > 0).all() and (_c.p_excess >= 0.05).all()
put("crv_e1_bank_b_min_data", _b.b_excess.min(), SE1, 2)
put("crv_e1_bank_b_max_data", _b.b_excess.max(), SE1, 2)
put("crv_e1_bank_pexp_data", int(np.floor(np.log10(_b.p_excess.max()))) + 1, SE1 + " (p < 10^this, BANKING77 max p)")
put("crv_e1_clinc_pmin_data", _c.p_excess.min(), SE1, 2)
put("crv_e1_clinc_r_data", _c.corr_excess_raw_err.iloc[0], SE1 + " (corr of excess with raw error)", 2)
put("crv_e1_banking_r_data", _b.corr_excess_raw_err.iloc[0], SE1, 2)
put("crv_e1_logk_neg_data", int((e1.b_logK < 0).sum()), SE1)
# E2: matched vs unmatched 500-row bank, OOS out of the batch
SE2 = "results/credibility/e2_verdict.json (E2, EXPLORATORY; 500-row bank, matched = subset's own intents)"
e2v = json.loads((SCR / "e2_verdict.json").read_text())
put("crv_e2_h1_matched_open5", e2v["H1_encoders_pass"]["matched"], SE2)
put("crv_e2_h1_unmatched_open5", e2v["H1_encoders_pass"]["unmatched"], SE2)
_pd = e2v["per_dataset"]
put("crv_e2_k8_up_data", sum(_pd[d]["k8_best_gain_matched"] > _pd[d]["k8_best_gain_unmatched"] for d in DS), SE2)
put("crv_e2_logk_lower_data", sum(_pd[d]["logK_coef_matched"] < _pd[d]["logK_coef_unmatched"] for d in DS), SE2)
for d in DS:
    put(f"crv_e2_k8_m_{d}_open5", _pd[d]["k8_best_gain_matched"], SE2, 2)
    put(f"crv_e2_k8_u_{d}_open5", _pd[d]["k8_best_gain_unmatched"], SE2, 2)
    put(f"crv_e2_logk_m_{d}_data", _pd[d]["logK_coef_matched"], SE2, 2)
    put(f"crv_e2_logk_u_{d}_data", _pd[d]["logK_coef_unmatched"], SE2, 2)
# E3: controlled Zipf skew on CLINC150 / BANKING77 at the full set; means recomputed from the per-run CSVs
SE3 = "results/credibility/e3/<dataset>.csv (E3, EXPLORATORY; mean over 3 seeds, then over 5 open encoders)"
e3v = json.loads((SCR / "e3_verdict.json").read_text())
E3DS, E3S = ["clinc150", "banking77"], [0.0, 0.5, 1.0, 1.5]
E3M = ["centring", "inverted_softmax", "centring_inverted_softmax", "sinkhorn", "x_knn_smooth",
       "sinkhorn+oracle", "sinkhorn+est", "inverted_softmax+oracle", "centring_inverted_softmax+oracle",
       "inverted_softmax+est", "centring_inverted_softmax+est"]
E3G = {}  # (dataset, s, method) -> mean gain in points
for d in E3DS:
    t = pd.read_csv(SCR / "e3" / f"{d}.csv")
    w = t.pivot_table(index=["encoder", "s", "seed"], columns="method", values="accuracy")
    for m in E3M:
        g = ((w[m] - w["raw"]) * 100).groupby(["encoder", "s"]).mean().groupby("s").mean()
        for s in E3S:
            E3G[(d, s, m)] = g.loc[s]
            assert abs(g.loc[s] - e3v["mean_gain_pts"][f"{d}|s={s}"][m]) < 0.006, (d, s, m)
SK = {0.0: "s0", 0.5: "s05", 1.0: "s1", 1.5: "s15"}
MK = {"centring": "cent", "inverted_softmax": "is", "centring_inverted_softmax": "cis", "sinkhorn": "sink",
      "x_knn_smooth": "knn", "sinkhorn+oracle": "sinkor", "sinkhorn+est": "sinkest",
      "inverted_softmax+oracle": "isor", "centring_inverted_softmax+oracle": "cisor",
      "inverted_softmax+est": "isest", "centring_inverted_softmax+est": "cisest"}
for (d, s, m), v in E3G.items():
    put(f"crv_e3_{d}_{MK[m]}_{SK[s]}_open5", v, SE3, 1)
for d in E3DS:
    for s in E3S:
        put(f"crv_e3_{d}_top_{SK[s]}_data", e3v["top_over_mean"][f"{d}|s={s}"], "e3_verdict.json top_over_mean", 1)
    put(f"crv_e3_{d}_sinkbelow_s1_open5", e3v["sinkhorn_below_raw_encoders_s1"][d], "e3_verdict.json", 0)
    _o = [E3G[(d, s, "sinkhorn+oracle")] for s in E3S]
    put(f"crv_e3_{d}_sinkor_min_open5", min(_o), SE3, 1)
    put(f"crv_e3_{d}_sinkor_max_open5", max(_o), SE3, 1)
_rec = e3v["est_recovery_share_s1"]
put("crv_e3_rec_sink_min_data", min(_rec[f"{d}:sinkhorn"] for d in E3DS) * 100, "e3_verdict.json est_recovery_share_s1", 0)
put("crv_e3_rec_sink_max_data", max(_rec[f"{d}:sinkhorn"] for d in E3DS) * 100, "e3_verdict.json", 0)
put("crv_e3_rec_all_min_data", min(_rec.values()) * 100, "e3_verdict.json (all 6 correction x dataset)", 0)
put("crv_e3_rec_all_max_data", max(_rec.values()) * 100, "e3_verdict.json", 0)
# review_v7 M2: the estimate closes most of the gap between plain and true-prior Sinkhorn (crv_e3_rec_*), but keeps only
# part of the true-prior GAIN OVER RAW: 100 x (Sinkhorn + estimate - raw) / (Sinkhorn + true prior - raw), per dataset.
_keep = {}
for d in E3DS:
    for s_, sn in [(1.0, "s1"), (1.5, "s15")]:
        assert E3G[(d, s_, "sinkhorn+oracle")] > 0
        _keep[(d, sn)] = 100 * E3G[(d, s_, "sinkhorn+est")] / E3G[(d, s_, "sinkhorn+oracle")]
        put(f"estkeep_{d}_{sn}_open5", _keep[(d, sn)],
            SE3 + f" (Sinkhorn + estimated prior gain / Sinkhorn + true prior gain over raw, s={s_}, %)", 0)
put("estkeep_e3_min_open5", min(_keep.values()), SE3 + " (min over CLINC150/BANKING77 x s=1, 1.5, %)", 0)
put("estkeep_e3_max_open5", max(_keep.values()), SE3 + " (max over CLINC150/BANKING77 x s=1, 1.5, %)", 0)
_ise = [E3G[(d, 0.0, m)] for d in E3DS for m in ("inverted_softmax+est", "centring_inverted_softmax+est")]
put("crv_e3_isest_s0_min_open5", min(_ise), SE3, 1)
put("crv_e3_isest_s0_max_open5", max(_ise), SE3, 1)
# tab_skew.tex (choice.tex, 2026-12-04): raw accuracy per dataset and s, the reference row of the skew table
for d in E3DS:
    t = pd.read_csv(SCR / "e3" / f"{d}.csv")
    _ra = (t[t.method == "raw"].groupby(["encoder", "s"]).accuracy.mean() * 100).groupby("s").mean()
    for s in E3S:
        assert 0 < _ra.loc[s] < 100 and abs(_ra.loc[s] - e3v["raw_acc_mean"][f"{d}|s={s}"]) < 0.006, (d, s)
        put(f"crv_e3_{d}_rawacc_{SK[s]}_open5", _ra.loc[s], SE3 + " (raw accuracy, %)", 1)
# post hoc: raw + log prior alone (added after E3/E4 were seen)
SPH = "results/credibility/posthoc_prior_control.json (POST HOC, added after E3/E4 results were seen)"
ph = json.loads((SCR / "posthoc_prior_control.json").read_text())
_po = {(d, s): ph["e3_raw_plus_prior_gain_pts"][f"{d}|s={s}"]["raw_prior_oracle"] for d in E3DS for s in E3S}
_mid = [_po[(d, s)] for d in E3DS for s in (0.5, 1.0)]
put("crv_ph_mid_min_open5", min(_mid), SPH + " (s = 0.5 and 1, both datasets, oracle prior)", 1)
put("crv_ph_mid_max_open5", max(_mid), SPH, 1)
put("crv_ph_clinc_s15_open5", _po[("clinc150", 1.5)], SPH, 1)
put("crv_ph_bank_s15_open5", _po[("banking77", 1.5)], SPH + " (stored at 2 decimals; printed at 2 to avoid double rounding)", 2)
put("crv_ph_job_open5", ph["e4_raw_plus_prior_gain_pts"]["NB/NT"], SPH + " (JobBERT natural bank and test, label-count prior)", 1)
# E4: 2x2 bank prior x test composition on JobBERT->ESCO, K = 1,554
SE4 = "results/credibility/e4_verdict.json (E4, EXPLORATORY; open-encoder means)"
e4v = json.loads((SCR / "e4_verdict.json").read_text())
assert e4v["reproduction_max_abs_diff"] == 0.0
_dec = e4v["decomposition_pts"]
SE4C = "results/credibility/e4/<encoder>.csv (E4, EXPLORATORY; gain over raw, mean of 5 open encoders)"
_e4 = pd.concat(pd.read_csv(f) for f in sorted((SCR / "e4").glob("*.csv")))
_e4w = _e4.pivot_table(index=["encoder", "cell"], columns="method", values="accuracy")
E4G = {m: ((_e4w[m] - _e4w["raw"]) * 100).groupby("cell").mean() for m in _e4w.columns}
for m, k in (("inverted_softmax", "is"), ("centring_inverted_softmax", "cis"), ("sinkhorn", "sink")):
    g = E4G[m]
    parts = {"full": g["CB/CT"] - g["NB/NT"], "bank_only": g["CB/NT"] - g["NB/NT"], "test_only": g["NB/CT"] - g["NB/NT"]}
    for part, v in parts.items():
        assert abs(v - _dec[m][part]) < 0.006, (m, part)
        put(f"crv_e4_{k}_{part}_open5", v, SE4C, 2)
    _pv = E4G[m + "+prior"]["NB/NT"]
    assert abs(_pv - e4v["mean_gain_pts"]["NB/NT"][m + "+prior"]) < 0.006
    put(f"crv_e4_{k}_prior_open5", _pv, SE4C + " (NB/NT, label-count prior)", 1)
    put(f"crv_e4_{k}_prior_ge_raw_open5", e4v["prior_aware_at_or_above_raw_NB_NT"][m], SE4)
    # the uniform versions on NB/NT are the frozen natural cells (reproduced exactly)
    assert abs(e4v["mean_gain_pts"]["NB/NT"][m] - N[f"ext_job_gain_{m}_open5"]) < 0.006, m
put("crv_e4_sink_bank_beyond_prior_open5", E4G["sinkhorn+prior"]["NB/NT"] - ph["e4_raw_plus_prior_gain_pts"]["NB/NT"],
    SE4 + " minus " + SPH, 0)
_jp = ROOT / "results" / "ext_datasets" / "parts"
put("crv_e4_nat_test_n_data", len(np.load(_jp / "jobbert_esco" / "bge-large" / "correct__bge-large__jobbert_esco__name_def__raw.npy")),
    "results/ext_datasets/parts/jobbert_esco/bge-large/correct__...__raw.npy (length = natural test queries)")

# ---------------------------------------------------------------- review_v1 experiments (EXPLORATORY; predictions and
# script hashed in 86380a9 before any run, research_notes/review_v1/DESIGN.md; results 389a51f, each run once)
SRV = "results/review_v1/verdicts.json (389a51f; design 86380a9)"
rv = json.loads((R / "review_v1" / "verdicts.json").read_text())
_H = rv["E-held"]
for _v in ["V1", "V2", "V3"]:
    put(f"rv1_held_{_v.lower()}_pass_open5", _H[_v]["open_encoders_passing"], SRV)
    put(f"rv1_held_{_v.lower()}_h8_api3", sum(_H[_v]["per_encoder"][e] for e in ["openai-large", "openai-small", "gemini"]), SRV)
put("rv1_held_v1_differs_open5", _H["V1"]["choice_differs_from_test_choice_open"], SRV)
put("rv1_held_v3_differs_open5", _H["V3"]["choice_differs_from_test_choice_open"], SRV)
put("rv1_held_verdict_data", _H["E-held-1"], SRV)
_B = rv["E-batch"]
for _d, _dn in [("clinc150", "clinc"), ("banking77", "banking")]:
    for _b in ["16", "64", "256", "1024", "full"]:
        put(f"rv1_batch_{_dn}_b{_b}_open5", _B["mean_gap_pts"][f"{_d}|b={_b}"], SRV, 2)
put("rv1_batch_clinc_full_nooos_open5", _B["E-batch-3"]["clinc150_full_batch_no_oos_gap"], SRV, 2)
put("rv1_batch_clinc_full_oos_open5", _B["E-batch-3"]["clinc150_frozen_kmax_gap_oos_in_batch"], SRV, 2)
_Nl = rv["E-null"]
# Excess ranges are computed from the unrounded per-subset rows (verdicts.json stores them rounded to 3 decimals, and
# rounding those again to 2 gave 1.07 for a value of 1.07539; audit_v4 M3). Same statistic as score_null() in the
# frozen review_v1 script: mean excess over subsets per (dataset, encoder, K), at K = 8 and at K_max.
SNR = "results/review_v1/null/null_rows.csv (389a51f; mean excess over subsets, unrounded; design 86380a9)"
_nr = pd.read_csv(R / "review_v1" / "null" / "null_rows.csv")
_nr = _nr[_nr.encoder.isin(OPEN5)].groupby(["dataset", "encoder", "K"]).excess.mean()
for _d, _dn in [("clinc150", "clinc"), ("banking77", "banking")]:
    pe = _Nl["per_encoder"][_d]
    _ks = sorted(_nr.xs(_d, level="dataset").index.get_level_values("K").unique())
    _ekmax = _nr.xs((_d, _ks[-1]), level=("dataset", "K"))
    _ek8 = _nr.xs((_d, _ks[0]), level=("dataset", "K"))
    assert all(abs(_ekmax[e] - pe[e]["excess_kmax"]) < 6e-4 and abs(_ek8[e] - pe[e]["excess_k8"]) < 6e-4 for e in OPEN5)
    put(f"rv1_null_{_dn}_kmax_min_open5", _ekmax.min(), SNR, 2)
    put(f"rv1_null_{_dn}_kmax_max_open5", _ekmax.max(), SNR, 2)
    put(f"rv1_null_{_dn}_k8_min_open5", _ek8.min(), SNR, 2)
    put(f"rv1_null_{_dn}_k8_max_open5", _ek8.max(), SNR, 2)
    put(f"rv1_null_{_dn}_nk_pass_open5", sum(x["skew_n5_kmax"] > x["null_p95"] for x in pe.values()), SRV)
for _k in ["E-null-1", "E-null-2", "E-null-3"]:
    put(f"rv1_null_{_k[-1]}_verdict_data", _Nl[_k], SRV)
_P = rv["E-hubs+E-prior"]
for _c, _cn in [("raw", "raw"), ("centring_inverted_softmax", "cis"), ("x_knn_smooth", "knn"), ("x_mutual_proximity", "mp"),
                ("x_nicdm", "nicdm"), ("x_dis", "dis")]:
    put(f"rv1_hubs_bal_acc_{_cn}_open5", _P["balanced_mean_acc_pts"][_c], SRV, 2)
    put(f"rv1_hubs_bal_beat_{_cn}_open5", _P["balanced_cells_beating_raw"].get(_c, 0), SRV)
_SG = _P["skew_mean_gain_pts"]
for _d, _dn in [("clinc150", "clinc"), ("banking77", "banking")]:
    for _s, _sn in [("1.0", "s1"), ("1.5", "s15")]:
        g = _SG[f"{_d}|s={_s}"]
        for _c, _cn in [("x_mutual_proximity", "mp"), ("x_nicdm", "nicdm"), ("x_dis", "dis"), ("sinkhorn+oracle", "sinkor"),
                        ("sinkhorn+est", "sinkest"), ("raw+prior_tempered+oracle", "tempor")]:
            put(f"rv1_skew_{_dn}_{_sn}_{_cn}_open5", g[_c], SRV, 2)
put("rv1_hubs1_verdict_data", _P["E-hubs-1"], SRV)
put("rv1_hubs2_verdict_data", _P["E-hubs-2"], SRV)
for _k in ["E-prior-1", "E-prior-2", "E-prior-3"]:
    put(f"rv1_prior{_k[-1]}_verdict_data", _P[_k], SRV)
for _c, _cn in [("sinkhorn+prior", "sinkprior"), ("raw+prior_tempered", "tempered"), ("raw+prior_untempered", "untempered")]:
    put(f"rv1_prior_job_{_cn}_open5", _P["jobbert_mean_gain_pts"][_c], SRV, 2)
put("rv1_prior_job_recovery_pct_open5", int(round(_P["jobbert_mean_gain_pts"]["raw+prior_tempered"] / _P["jobbert_mean_gain_pts"]["sinkhorn+prior"] * 100)), SRV)
_E5 = rv["E-H5"]
_o5 = {e: r for e, r in _E5["rows"].items() if e in ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]}
put("rv1_h5_pass_open5", _E5["open_encoders_lo_above_6.7pct"], SRV)
put("rv1_h5_abs_min_open5", min(r["absorbed"] for r in _o5.values()) * 100, SRV, 1)
put("rv1_h5_abs_max_open5", max(r["absorbed"] for r in _o5.values()) * 100, SRV, 1)
put("rv1_h5_overlap_min_open5", int(min(r["hub_overlap_val_test"] for r in _o5.values())), SRV)
put("rv1_h5_overlap_max_open5", int(max(r["hub_overlap_val_test"] for r in _o5.values())), SRV)
put("rv1_h5_verdict_data", _E5["E-H5-1"], SRV)
SA3 = "results/review_v1/an3/an3.csv (389a51f; open encoders, K_max, raw, test split)"
a3 = pd.read_csv(R / "review_v1" / "an3" / "an3.csv")
a3t, a3v = a3[a3.hubs_from == "test"], a3[a3.hubs_from == "val"]
put("an3_cells_open5", len(a3t), SA3)
put("an3_auroc_med_open5", a3t.auroc_hub_gt_nonhub.median(), SA3, 2)
put("an3_auroc_min_open5", a3t.auroc_hub_gt_nonhub.min(), SA3, 2)
put("an3_auroc_max_open5", a3t.auroc_hub_gt_nonhub.max(), SA3, 2)
put("an3_auroc_below_half_open5", int((a3t.auroc_hub_gt_nonhub < 0.5).sum()), SA3)
put("an3_ratio_med_open5", a3t.median_ratio_hub_over_nonhub.median(), SA3, 2)
put("an3_ratio_min_open5", a3t.median_ratio_hub_over_nonhub.min(), SA3, 2)
put("an3_ratio_max_open5", a3t.median_ratio_hub_over_nonhub.max(), SA3, 2)
put("an3_share_all_open5", a3t.hub_share_all_errors.mean() * 100, SA3, 1)
put("an3_share_cov90_open5", a3t.hub_share_retained_errors_cov90.mean() * 100, SA3, 1)
put("an3_share_cov80_open5", a3t.hub_share_retained_errors_cov80.mean() * 100, SA3, 1)
put("an3_share_drops_cov80_open5", int((a3t.hub_share_retained_errors_cov80 < a3t.hub_share_all_errors).sum()), SA3)
put("an3_val_auroc_below_half_open5", int((a3v.auroc_hub_gt_nonhub < 0.5).sum()), SA3 + " (hubs from validation picks)")
put("an3_val_share_drops_cov80_open5", int((a3v.hub_share_retained_errors_cov80 < a3v.hub_share_all_errors).sum()), SA3)
put("an3_1_verdict_data", rv["An3"]["An3-1"], SRV)
put("an3_2_verdict_data", rv["An3"]["An3-2"], SRV)
# consistency with the frozen counts in verdicts.json
assert N["an3_auroc_below_half_open5"] == rv["An3"]["test"]["cells_auroc_below_half"]
assert N["an3_share_drops_cov80_open5"] == rv["An3"]["test"]["cells_share_drops_at_cov80"]
assert N["an3_val_auroc_below_half_open5"] == rv["An3"]["val"]["cells_auroc_below_half"]

# ---------------------------------------------------------------- review_v2 experiments (EXPLORATORY; design, predictions
# and script hashed in 4d26c9f before any run, research_notes/review_v2/DESIGN.md; results f8fdbf3, each run once)
SRV2 = "results/review_v2/verdicts.json (f8fdbf3; design 4d26c9f)"
rv2 = json.loads((R / "review_v2" / "verdicts.json").read_text())


def _num(v, nd=2):
    v = float(v)
    return int(v) if v.is_integer() else round(v, nd)


# 1. labelled baseline and label budget (open encoders, 4 datasets; K_max table from the post hoc all-dataset summary,
#    because the K_max entries of verdicts.json's two descriptive tables are CLINC150 only; see DESIGN.md dated note)
_L = rv2["label"]
put("rv2_l1_cells_open5", _L["L1_cells"], SRV2)
put("rv2_l1_verdict_data", _L["L1"], SRV2)
put("rv2_l3_gain_cells_open5", _L["L3_cells_cis_gains_on_m10"], SRV2)
put("rv2_l3_subadd_cells_open5", _L["L3_cells_subadditive"], SRV2)
put("rv2_l3_verdict_data", _L["L3"], SRV2)
for _k, _kn in [("K_max", "kmax"), ("K=8", "k8")]:
    for _ref in ["raw", "cis", "best7", "knn"]:
        put(f"rv2_mstar_{_kn}_{_ref}_open5", _num(_L["median_m_star"][f"opt+utt|{_k}|{_ref}"]), SRV2, 1)
        put(f"rv2_mstar_utt_{_kn}_{_ref}_open5", _num(_L["median_m_star"][f"utt|{_k}|{_ref}"]), SRV2, 1)
SLAB = "results/review_v2/label/summary_kmax_all.csv (post hoc table over all 4 datasets; f8fdbf3)"
_lab = pd.read_csv(R / "review_v2" / "label" / "summary_kmax_all.csv")
for _, _r in _lab.iterrows():
    _kn = "kmax" if _r.Kc == "K_max" else "k8"
    _vn = {"none": "none", "opt+utt": "ou", "utt": "u"}[_r.variant]
    _tag = f"rv2_lab_{_kn}_{_vn}{int(_r.m)}"
    put(f"{_tag}_acc_open5", _r.proto_acc, SLAB)
    for _c, _cn in [("gain_centring", "cent"), ("gain_cis", "cis"), ("gain_knn", "knn")]:
        put(f"{_tag}_{_cn}_open5", _r[_c], SLAB)
assert abs(N["rv2_lab_kmax_none0_acc_open5"] - N["rv1_hubs_bal_acc_raw_open5"]) < 0.01

# 3a. placebo centring
_Pa = rv2["placebo"]
put("rv2_placebo_pass_open5", _Pa["open_encoders_passing_H1_placebo"], SRV2)
put("rv2_placebo_real_pass_open5", _Pa["open_encoders_passing_H1_real_centring"], SRV2)
put("rv2_placebo_dir_pct_open5", _Pa["share_of_cell_directions_passing_h1_cell"] * 100, SRV2, 1)
# K_max cell gains from the unrounded per-subset, per-direction rows (verdicts.json stores them rounded to 3 decimals;
# rounding those again gave -10.24 for -10.24513; audit_v4 M1). Same statistic as score_placebo() in the frozen script.
SPL = "results/review_v2/placebo/placebo.csv (f8fdbf3; K_max gain per encoder-dataset pair, mean over subsets and directions)"
_pl = pd.read_csv(R / "review_v2" / "placebo" / "placebo.csv")
_plraw = _pl[_pl.method == "raw"].set_index(["dataset", "encoder", "K", "subset"]).accuracy
_plp = _pl[_pl.method == "placebo"].copy()
_plp["gain"] = (_plp.accuracy.values - _plraw.reindex(pd.MultiIndex.from_frame(_plp[["dataset", "encoder", "K", "subset"]])).values) * 100
_plk = _plp[_plp.K == _plp.groupby("dataset").K.transform("max")]
_plc = _plk[_plk.encoder.isin(OPEN5)].groupby(["dataset", "encoder"]).gain.mean()
assert len(_plc) == 20 and abs(_plc.mean() - _Pa["kmax_mean_gain_pts"]) < 6e-4
assert abs(_plc.min() - _Pa["kmax_cell_gain_range_pts"][0]) < 6e-4 and abs(_plc.max() - _Pa["kmax_cell_gain_range_pts"][1]) < 6e-4
put("rv2_placebo_kmax_gain_open5", _plc.mean(), SPL, 2)
put("rv2_placebo_cell_min_open5", _plc.min(), SPL, 2)
put("rv2_placebo_cell_max_open5", _plc.max(), SPL, 2)
put("rv2_placebo_dir_min_open5", _Pa["kmax_direction_gain_range_pts"][0], SRV2, 2)
put("rv2_placebo_dir_max_open5", _Pa["kmax_direction_gain_range_pts"][1], SRV2, 2)
put("rv2_pa1_verdict_data", _Pa["Pa-1"], SRV2)
put("rv2_pa2_verdict_data", _Pa["Pa-2"], SRV2)

# 3b. planted hub
_Pb = rv2["plant"]
for _m in [1, 5]:
    for _c in ["centring", "cis", "sinkhorn", "csls"]:
        put(f"rv2_plant_m{_m}_{_c}_open5", _Pb["median_recovery"][f"m={_m}|{_c}"], SRV2, 2)
    put(f"rv2_plant_m{_m}_loss_open5", _Pb["mean_planted_loss_pts"][f"m={_m}"], SRV2, 2)
    put(f"rv2_plant_m{_m}_cells_open5", _Pb["eligible_cells"][f"m={_m}"], SRV2)
_rec3 = [_Pb["median_recovery"][f"m={_m}|{_c}"] for _m in [1, 5] for _c in ["centring", "cis", "sinkhorn"]]
put("rv2_plant_rec3_min_open5", min(_rec3), SRV2, 2)
put("rv2_plant_rec3_max_open5", max(_rec3), SRV2, 2)
put("rv2_plant_csls_min_open5", min(_Pb["median_recovery"][f"m={_m}|csls"] for _m in [1, 5]), SRV2, 2)
put("rv2_plant_csls_max_open5", max(_Pb["median_recovery"][f"m={_m}|csls"] for _m in [1, 5]), SRV2, 2)
put("rv2_plant_delta_min_data", _Pb["delta_range"][0], SRV2, 2)
put("rv2_plant_delta_max_data", _Pb["delta_range"][1], SRV2, 2)
put("rv2_pb1_verdict_data", _Pb["Pb-1"], SRV2)

# 2. banks other than the frozen one (median retention over eligible cells; mean gains per dataset from banks.csv)
_B = rv2["banks"]
_BN = {"a_disjoint": "disj", "a_val": "val", "c_contam": "contam", "d_zipf0.5": "zipfh", "d_zipf1.0": "zipf1", "b_wrong": "wrong"}
_BM = ["centring", "cis", "sinkhorn", "knn"]
# Median retention from the unrounded per-cell rows (verdicts.json stores it rounded to 3 decimals; rounding again gave
# -0.30 for -0.30538 and 0.96 for 0.96522; audit_v4 M2, M4). Same statistic as score_banks() in the frozen script.
SBR = "results/review_v2/banks/banks.csv (f8fdbf3; median retention over cells with frozen gain >= 0.5 points, unrounded)"
_br = pd.read_csv(R / "review_v2" / "banks" / "banks.csv")
_br = _br[_br.encoder.isin(OPEN5)]
_brraw = _br[_br.method == "raw"].set_index(["dataset", "encoder"]).accuracy
_brb = _br[_br.method != "raw"].copy()
_brb["bank"] = _brb.bank.str.replace(r"_seed\d$", "", regex=True)
_brb = _brb.groupby(["dataset", "encoder", "bank", "method"]).accuracy.mean().reset_index()
_brb["gain"] = (_brb.accuracy - _brraw.reindex(pd.MultiIndex.from_frame(_brb[["dataset", "encoder"]])).values) * 100
_brref = _brb[_brb.bank == "e_frozen"].set_index(["dataset", "encoder", "method"]).gain
_brb["ref_gain"] = _brref.reindex(pd.MultiIndex.from_frame(_brb[["dataset", "encoder", "method"]])).values
_bre = _brb[_brb.ref_gain >= 0.5].copy()
_bre["retention"] = _bre.gain / _bre.ref_gain
_brmed = _bre.groupby(["bank", "method"]).retention.median()
assert all(abs(_brmed[(_b, _c)] - _B["median_retention"][f"{_b}|{_c}"]) < 6e-4 for _b in _BN for _c in _BM)
for _b, _bn in _BN.items():
    for _c in _BM:
        put(f"rv2_bank_{_bn}_{_c}_open5", _brmed[(_b, _c)], SBR, 2)
_ok = [_brmed[(_b, _c)] for _b in ["a_disjoint", "a_val", "c_contam", "d_zipf0.5"] for _c in _BM]
put("rv2_bank_ok_min_open5", min(_ok), SBR, 2)
put("rv2_bank_ok_max_open5", max(_ok), SBR, 2)
for _c in _BM:
    put(f"rv2_bank_elig_{_c}_open5", _B["eligible_cells_per_method"][_c], SRV2)
for _id in ["B1", "B2", "B3"]:
    put(f"rv2_{_id.lower()}_verdict_data", _B[_id], SRV2)
SBK = "results/review_v2/banks/banks.csv (f8fdbf3; mean over open encoders, Zipf banks also over 3 seeds)"
_bk = pd.read_csv(R / "review_v2" / "banks" / "banks.csv")
_bk["bank"] = _bk.bank.str.replace(r"_seed\d$", "", regex=True)
_raw = _bk[_bk.method == "raw"].set_index(["dataset", "encoder"]).accuracy
_bk = _bk[_bk.method != "raw"].copy()
_bk["gain"] = (_bk.accuracy - _bk.set_index(["dataset", "encoder"]).index.map(_raw)) * 100
_bkg = _bk.groupby(["dataset", "bank", "method"]).gain.mean()
for _ds in ["clinc150", "banking77", "hwu64", "massive_en"]:
    for _b, _bn in [("e_frozen", "frozen"), ("b_wrong", "wrong"), ("d_zipf1.0", "zipf1")]:
        for _c in _BM:
            put(f"rv2_bkgain_{_ds}_{_bn}_{_c}_open5", _bkg[(_ds, _b, _c)], SBK, 2)
assert abs(N["rv2_bkgain_clinc150_wrong_cis_open5"] - (-3.48)) < 0.01  # RESULTS.md table

# 5. calibrated prior-only control
_F = rv2["prior"]
_SN = {0.0: "s0", 0.5: "s05", 1.0: "s1", 1.5: "s15"}
for _ds in ["clinc150", "banking77"]:
    for _s, _sn in _SN.items():
        for _mth, _mn in [("calprior+oracle", "calor"), ("sinkhorn+oracle", "sinkor"), ("calprior+est", "calest"),
                          ("sinkhorn+est", "sinkest"), ("calprior+em", "calem"), ("sinkhorn+em", "sinkem")]:
            put(f"rv2_prior_{_ds}_{_sn}_{_mn}_open5", _F["mean_gain_over_raw_pts"][f"{_ds}|s={_s}"][_mth], SRV2, 2)
        # tab_skew.tex (2026-12-04): the calibrated control at 1 decimal, to sit beside the crv_e3_* rows
        _v = _F["mean_gain_over_raw_pts"][f"{_ds}|s={_s}"]["calprior+oracle"]
        assert abs(_F["mean_gain_over_raw_pts"][f"{_ds}|s={_s}"]["sinkhorn+oracle"] - E3G[(_ds, _s, "sinkhorn+oracle")]) < 0.006
        put(f"rv2_calor1_{_ds}_{_sn}_open5", _v, SRV2 + " (calprior+oracle, 1 decimal for tab_skew)", 1)
_f1 = {(_ds, _e): _v for _ds in ["clinc150", "banking77"] for _e, _v in _F["F1_detail"][_ds]["per_encoder_pts"].items()}
_cal_ahead = [-_v for _v in _f1.values() if _v < 0]
put("rv2_f1_calahead_pairs_open5", len(_cal_ahead), SRV2)
put("rv2_f1_calahead_min_open5", min(_cal_ahead), SRV2, 2)
put("rv2_f1_calahead_max_open5", max(_cal_ahead), SRV2, 2)
put("rv2_f1_mbert_clinc_open5", _f1[("clinc150", "modernbert")], SRV2, 2)
put("rv2_f1_mbert_banking_open5", _f1[("banking77", "modernbert")], SRV2, 2)
assert all(_v > 0 for (_d, _e), _v in _f1.items() if _e == "modernbert") and len(_cal_ahead) == 8
_J = _F["jobbert_mean_gain_pts"]
put("rv2_job_calor_open5", _J["calprior+oracle"], SRV2, 2)
put("rv2_job_sinkor_open5", _J["sinkhorn+oracle"], SRV2, 2)
put("rv2_job_calem_open5", _J["calprior+em"], SRV2, 2)
put("rv2_job_sinkem_open5", _J["sinkhorn+em"], SRV2, 2)
put("rv2_job_diff_open5", _J["sinkhorn+oracle"] - _J["calprior+oracle"], SRV2, 2)
put("rv2_beta_min_data", 1 / _F["T_range"][1], SRV2, 0)
put("rv2_beta_max_data", 1 / _F["T_range"][0], SRV2, 0)
for _id in ["F1", "F2", "F3"]:
    put(f"rv2_{_id.lower()}_verdict_data", _F[_id], SRV2)
_G = _F["mean_gain_over_raw_pts"]
put("rv2_em_cells_data", len(_G), SRV2)
put("rv2_em_worse_sink_open5", sum(_v["sinkhorn+em"] < _v["sinkhorn+est"] for _v in _G.values()), SRV2)
put("rv2_em_worse_cal_open5", sum(_v["calprior+em"] < _v["calprior+est"] for _v in _G.values()), SRV2)
SEM = "results/review_v2/prior/em_diagnostic.csv (post hoc diagnostic; f8fdbf3; mean over open encoders and 3 seeds)"
_em = pd.read_csv(R / "review_v2" / "prior" / "em_diagnostic.csv").groupby(["dataset", "s"]).mean(numeric_only=True)
for _ds in ["clinc150", "banking77"]:
    put(f"rv2_em_{_ds}_s0_top10_open5", _em.loc[(_ds, 0.0), "em_mass_on_raw_top10"] * 100, SEM, 1)
    put(f"rv2_em_{_ds}_s0_true10_data", _em.loc[(_ds, 0.0), "true_mass_on_raw_top10"] * 100, SEM, 1)
_lo = _em.xs(0.0, level="s")._append(_em.xs(0.5, level="s")) if hasattr(_em, "_append") else pd.concat([_em.xs(0.0, level="s"), _em.xs(0.5, level="s")])
put("rv2_em_tv_min_open5", _lo.tv_em.min(), SEM, 2)
put("rv2_em_tv_max_open5", _lo.tv_em.max(), SEM, 2)
put("rv2_est_tv_min_open5", _lo.tv_est.min(), SEM, 2)
put("rv2_est_tv_max_open5", _lo.tv_est.max(), SEM, 2)

# ---------------------------------------------------------------- review_v8 (EXPLORATORY; design and analysis script hashed
# in research_notes/review_v8/FROZEN.sha256 before any run, 2026-12-05T03:30:27Z: DESIGN.md 6555d77c..., experiments.py
# 21defd9d...; no commit. Each analysis run once; verdicts written by score_fix.py after an over-strict reproduction
# assert, see DESIGN.md dated note.) D9: split-half (cross-fitted) headroom regression; S6: standard prior estimators.
RV8 = R / "review_v8"
rv8 = json.loads((RV8 / "verdicts.json").read_text())
SRV8 = "results/review_v8/verdicts.json (review_v8, EXPLORATORY; hashed in research_notes/review_v8/FROZEN.sha256)"
# D9. Per correction x dataset (12 cells): OLS gain ~ raw error + log2 K + encoder FE; crossfit = mean of the two
# direction estimates (raw error on one hash half, gain on the other); same_half = the original (crv_hk_*).
SD9 = "results/review_v8/d9/coefs.csv (review_v8 D9, EXPLORATORY; 2,000-rep cluster bootstrap, percentile 95%)"
d9 = pd.read_csv(RV8 / "d9" / "coefs.csv")
_d9 = {(r.correction, r.dataset, r.estimator, r.term): r for r in d9.itertuples()}
_D9C = {"centring": "cent", "centring_inverted_softmax": "cis", "sinkhorn": "sink"}
_D9E = {"crossfit": "split", "same_half": "same"}
_D9T = {"log2K": "logk", "raw_err": "rawerr"}
_cells = [(c, d) for c in _D9C for d in DS]
assert all((c, d, e, t) in _d9 for c, d in _cells for e in _D9E for t in _D9T)
# the same-half coefficients reproduce the source regression behind crv_hk_* (headroom_vs_k.csv, 4-dp rounding)
for c, d in _cells:
    _h = hk[(hk.correction == c) & (hk.dataset == d)].iloc[0]
    assert abs(_d9[(c, d, "same_half", "log2K")].estimate - _h.slope_logK_given_err) < 1e-4, (c, d)
    assert abs(_d9[(c, d, "same_half", "raw_err")].estimate - _h.pts_per_pt_raw_err) < 1e-4, (c, d)
_sh = d9[(d9.estimator == "same_half")]
assert len(_cells) == N["crv_hk_cells_data"]
assert int((_sh[_sh.term == "log2K"].estimate < 0).sum()) == N["crv_hk_neg_cells_data"]
assert round(_sh[_sh.term == "raw_err"].estimate.min(), 2) == N["crv_hk_perpt_min_data"]
assert round(_sh[_sh.term == "raw_err"].estimate.max(), 2) == N["crv_hk_perpt_max_data"]
_shc = _sh[(_sh.term == "log2K") & (_sh.dataset == "clinc150")].estimate
assert round(_shc.min(), 1) == N["crv_hk_clinc_slope_min_data"] and round(_shc.max(), 1) == N["crv_hk_clinc_slope_max_data"]
# per-cell values for tables/tab_headroom_split.tex: rv8_d9_<corr>_<ds>_<split|same>_<logk|rawerr>_{est,lo,hi}_open5
for c, d in _cells:
    for e, en in _D9E.items():
        for t, tn in _D9T.items():
            _r = _d9[(c, d, e, t)]
            for _f, _v in [("est", _r.estimate), ("lo", _r.ci_lo), ("hi", _r.ci_hi)]:
                put(f"rv8_d9_{_D9C[c]}_{d}_{en}_{tn}_{_f}_open5", _v, SD9 + f" ({e}, {t}, {_f})", 2)
# verdict counts, recomputed from coefs.csv and checked against verdicts.json
def _d9_counts(est):
    _l = [_d9[(c, d, est, "log2K")] for c, d in _cells]
    _w = [_d9[(c, d, est, "raw_err")] for c, d in _cells]
    return (sum(r.estimate <= 0 for r in _l), sum(r.ci_hi < 0.25 for r in _l), sum(r.ci_lo > 0 for r in _w))
for est, en in [("crossfit", "split"), ("same_half", "same"), ("avg_unit", "avg")]:
    _cn = _d9_counts(est)
    _vj = rv8["D9"]["counts_by_estimator"][est]
    assert _cn == (_vj["D9-1_cells_logK_le_0"], _vj["D9-2_cells_logK_ci_hi_below_0.25"], _vj["D9-3_cells_rawerr_ci_lo_above_0"]), est
    put(f"rv8_d9_{en}_logk_le0_open5", int(_cn[0]), SRV8 + f" ({est}: cells with log2 K coefficient <= 0, of 12)")
    put(f"rv8_d9_{en}_logk_hi_below_open5", int(_cn[1]), SRV8 + f" ({est}: cells with CI upper bound < +0.25, of 12)")
    put(f"rv8_d9_{en}_rawerr_pos_open5", int(_cn[2]), SRV8 + f" ({est}: cells with raw-error CI above 0, of 12)")
put("rv8_d9_cells_data", len(_cells), SD9 + " (correction x dataset cells)")
assert N["rv8_d9_avg_logk_le0_open5"] == N["rv8_d9_avg_logk_hi_below_open5"] == N["rv8_d9_avg_rawerr_pos_open5"] == 12
_xl = [_d9[(c, d, "crossfit", "log2K")] for c, d in _cells]
_xw = [_d9[(c, d, "crossfit", "raw_err")] for c, d in _cells]
_sl = [_d9[(c, d, "same_half", "log2K")] for c, d in _cells]
_sw = [_d9[(c, d, "same_half", "raw_err")] for c, d in _cells]
put("rv8_d9_split_logk_min_open5", min(r.estimate for r in _xl), SD9 + " (crossfit log2 K coefficient, min over 12 cells)", 2)
put("rv8_d9_split_logk_max_open5", max(r.estimate for r in _xl), SD9 + " (crossfit log2 K coefficient, max over 12 cells)", 2)
put("rv8_d9_split_logk_hi_max_open5", max(r.ci_hi for r in _xl), SD9 + " (crossfit log2 K, largest CI upper bound)", 2)
put("rv8_d9_split_rawerr_min_open5", min(r.estimate for r in _xw), SD9 + " (crossfit raw-error coefficient, min)", 2)
put("rv8_d9_split_rawerr_max_open5", max(r.estimate for r in _xw), SD9 + " (crossfit raw-error coefficient, max)", 2)
_up = [x.estimate - s.estimate for x, s in zip(_xl, _sl)]
assert all(u > 0 for u in _up)  # removing the shared noise moves every log2 K coefficient up
put("rv8_d9_shift_min_open5", min(_up), SD9 + " (crossfit minus same-half log2 K coefficient, min)", 2)
put("rv8_d9_shift_max_open5", max(_up), SD9 + " (crossfit minus same-half log2 K coefficient, max)", 2)
_att = [x.estimate / s.estimate for x, s in zip(_xw, _sw)]
put("rv8_d9_atten_min_open5", min(_att), SD9 + " (crossfit / same-half raw-error coefficient, min)", 2)
put("rv8_d9_atten_max_open5", max(_att), SD9 + " (crossfit / same-half raw-error coefficient, max)", 2)
put("rv8_d9_npos_open5", int(sum(r.estimate > 0 for r in _xl)), SD9 + " (cells with a positive crossfit log2 K coefficient)")
assert N["rv8_d9_npos_open5"] == 12 - N["rv8_d9_split_logk_le0_open5"]
for _id in ["D9-1", "D9-2", "D9-3"]:
    put(f"rv8_{_id.lower().replace('-', '_')}_verdict_data", rv8["D9"][_id], SRV8)
assert (rv8["D9"]["D9-1"], rv8["D9"]["D9-2"], rv8["D9"]["D9-3"]) == ("not supported", "supported", "supported")

# S6. E3 grid (CLINC150, BANKING77; s in {0, 0.5, 1, 1.5}; 3 seeds x 5 open encoders). Estimators of the traffic prior:
# est = centring picks (the paper's), bbse (Lipton et al. 2018, unregularised lstsq), mlls = EM (Saerens et al. 2002) on
# bias-corrected temperature-scaled posteriors (BCTS; Alexandari et al. 2020), oracle = true prior.
SS6 = "results/review_v8/s6/cells.csv (review_v8 S6, EXPLORATORY; mean over 5 open encoders x 3 seeds)"
s6 = pd.read_csv(RV8 / "s6" / "cells.csv")
_s6 = {(r.dataset, float(r.s), r.method): r for r in s6.itertuples()}
_SK6 = {0.0: "s0", 0.5: "s05", 1.0: "s1", 1.5: "s15"}
_g6 = lambda d, s, m: _s6[(d, s, m)].mean_gain_pts
for d in E3DS:
    for s in E3S:
        # reproduction: Sinkhorn + centring picks and + true prior equal E3 (crv_e3_*); calibrated + true prior equals review_v2
        assert abs(_g6(d, s, "sinkhorn+est") - E3G[(d, s, "sinkhorn+est")]) < 1e-9, (d, s)
        assert abs(_g6(d, s, "sinkhorn+oracle") - E3G[(d, s, "sinkhorn+oracle")]) < 1e-9, (d, s)
        assert abs(_g6(d, s, "calprior+oracle") - _F["mean_gain_over_raw_pts"][f"{d}|s={s}"]["calprior+oracle"]) < 0.006, (d, s)
        assert abs(_g6(d, s, "calprior+est") - _F["mean_gain_over_raw_pts"][f"{d}|s={s}"]["calprior+est"]) < 0.006, (d, s)
        for m in ["sinkhorn+mlls", "calprior+mlls", "sinkhorn+bbse", "calprior+bbse"]:
            assert abs(_g6(d, s, m) - rv8["S6"]["mean_gain_pts"][f"{d}|s={s}"][m]) < 0.001, (d, s, m)
        # tab_skew.tex rows: 1 decimal, beside the crv_e3_* rows
        put(f"rv8_s6_{d}_sinkmlls_{_SK6[s]}_open5", _g6(d, s, "sinkhorn+mlls"), SS6 + " (Sinkhorn + MLLS/BCTS estimate, gain over raw, pts)", 1)
        put(f"rv8_s6_{d}_calmlls_{_SK6[s]}_open5", _g6(d, s, "calprior+mlls"), SS6 + " (calibrated log prior + MLLS/BCTS estimate, gain, pts)", 1)
        for e in ["est", "bbse", "mlls"]:
            _tv = _s6[(d, s, f"sinkhorn+{e}")].mean_tv
            assert abs(_tv - rv8["S6"]["mean_tv"][f"{d}|s={s}"][e]) < 1e-4, (d, s, e)
            put(f"rv8_s6_tv_{d}_{e}_{_SK6[s]}_open5", _tv, SS6 + f" (total variation of the {e} estimate from the true prior)", 2)
_cells6 = [(d, s) for d in E3DS for s in E3S]
_tv6 = {e: [_s6[(d, s, f"sinkhorn+{e}")].mean_tv for d, s in _cells6] for e in ["est", "bbse", "mlls"]}
for e in ["est", "bbse", "mlls"]:
    put(f"rv8_s6_tv_{e}_min_open5", min(_tv6[e]), SS6 + f" (TV of the {e} estimate, min over 8 dataset x s cells)", 2)
    put(f"rv8_s6_tv_{e}_max_open5", max(_tv6[e]), SS6 + f" (TV of the {e} estimate, max over 8 cells)", 2)
_tv15 = [_s6[(d, 1.5, "sinkhorn+mlls")].mean_tv for d in E3DS]
put("rv8_s6_tv_mlls_s15_min_open5", min(_tv15), SS6 + " (TV of MLLS at s = 1.5, min over datasets)", 2)
put("rv8_s6_tv_mlls_s15_max_open5", max(_tv15), SS6 + " (TV of MLLS at s = 1.5, max over datasets)", 2)
put("rv8_s6_cells_data", len(_cells6), SS6 + " (dataset x s cells)")
_n1 = sum(m < c for m, c in zip(_tv6["mlls"], _tv6["est"]))
_n2 = sum(b < c for b, c in zip(_tv6["bbse"], _tv6["est"]))
assert (_n1, _n2) == (rv8["S6"]["S6-1_cells"], rv8["S6"]["S6-2_cells"])
put("rv8_s6_1_cells_open5", int(_n1), SRV8 + " (S6-1: cells where TV(MLLS) < TV(centring picks), of 8)")
put("rv8_s6_2_cells_open5", int(_n2), SRV8 + " (S6-2: cells where TV(BBSE) < TV(centring picks), of 8)")
_pe = pd.read_csv(RV8 / "s6" / "per_encoder.csv")
_pe = _pe[_pe.method.isin(["sinkhorn+mlls", "sinkhorn+est"])].pivot_table(index=["dataset", "s", "encoder"], columns="method", values="mean_tv")
put("rv8_s6_1_enc_cells_open5", int((_pe["sinkhorn+mlls"] < _pe["sinkhorn+est"]).sum()), "results/review_v8/s6/per_encoder.csv (TV(MLLS) < TV(centring picks), dataset x s x encoder cells)")
put("rv8_s6_enc_cells_open5", len(_pe), "results/review_v8/s6/per_encoder.csv (dataset x s x encoder cells)")
# BBSE plugged in: gain over raw, every cell (Sinkhorn and calibrated log prior)
_bb = [_g6(d, s, m) for d, s in _cells6 for m in ["sinkhorn+bbse"]]
put("rv8_s6_sinkbbse_min_open5", min(_bb), SS6 + " (Sinkhorn + BBSE gain over raw, min over 8 cells)", 1)
put("rv8_s6_sinkbbse_max_open5", max(_bb), SS6 + " (Sinkhorn + BBSE gain over raw, max over 8 cells)", 1)
assert max(_bb) < 0
# S6-3: keep share of Sinkhorn + MLLS at s >= 1 (gain / true-prior gain, %)
_k3 = {}
for d in E3DS:
    for s in (1.0, 1.5):
        _k = _g6(d, s, "sinkhorn+mlls") / _g6(d, s, "sinkhorn+oracle")
        assert abs(_k - rv8["S6"]["S6-3_keep_share_sinkhorn_mlls"][f"{d}|s={s}"]) < 1e-4
        _k3[(d, s)] = 100 * _k
        put(f"rv8_s6_keep_sinkmlls_{d}_{_SK6[s]}_open5", 100 * _k, SS6 + " (Sinkhorn + MLLS gain / Sinkhorn + true prior gain, %)", 0)
put("rv8_s6_keep_sinkmlls_min_open5", min(_k3.values()), SS6 + " (min over s >= 1 cells, %)", 0)
put("rv8_s6_keep_sinkmlls_max_open5", max(_k3.values()), SS6 + " (max over s >= 1 cells, %)", 0)
put("rv8_s6_3_cells_open5", int(sum(v >= 50 for v in _k3.values())), SRV8 + " (S6-3: s >= 1 cells keeping >= 50%, of 4)")
assert N["rv8_s6_3_cells_open5"] == rv8["S6"]["S6-3_cells"]
# S6-4: Sinkhorn + MLLS minus uniform Sinkhorn on even traffic (accuracy points)
_d4 = {d: _s6[(d, 0.0, "sinkhorn+mlls")].mean_acc_pts - _s6[(d, 0.0, "sinkhorn_uniform")].mean_acc_pts for d in E3DS}
for d in E3DS:
    assert abs(_d4[d] - rv8["S6"]["S6-4_diff_pts_sinkhorn_mlls_minus_uniform_s0"][d]) < 1e-3
    put(f"rv8_s6_4_diff_{d}_open5", _d4[d], SS6 + " (S6-4: Sinkhorn + MLLS minus uniform Sinkhorn at s = 0, pts)", 1)
# calibrated log prior + MLLS keeps (descriptive): % of the calibrated control's true-prior gain at s >= 1
_kc = {(d, s): 100 * _g6(d, s, "calprior+mlls") / _g6(d, s, "calprior+oracle") for d in E3DS for s in (1.0, 1.5)}
_ke = {(d, s): 100 * _g6(d, s, "calprior+est") / _g6(d, s, "calprior+oracle") for d in E3DS for s in (1.0, 1.5)}
put("rv8_s6_keep_calmlls_min_open5", min(_kc.values()), SS6 + " (calibrated log prior + MLLS / + true prior gain, s >= 1, min %)", 0)
put("rv8_s6_keep_calmlls_max_open5", max(_kc.values()), SS6 + " (calibrated log prior + MLLS / + true prior gain, s >= 1, max %)", 0)
put("rv8_s6_keep_calest_min_open5", min(_ke.values()), SS6 + " (calibrated log prior + centring picks / + true prior gain, s >= 1, min %)", 0)
put("rv8_s6_keep_calest_max_open5", max(_ke.values()), SS6 + " (calibrated log prior + centring picks / + true prior gain, s >= 1, max %)", 0)
put("rv8_s6_calmlls_beats_est_open5", int(sum(_kc[k] > _ke[k] for k in _kc)), SS6 + " (s >= 1 cells where MLLS keeps more than centring picks with the calibrated control, of 4)")
for _id in ["S6-1", "S6-2", "S6-3", "S6-4"]:
    put(f"rv8_{_id.lower().replace('-', '_')}_verdict_data", rv8["S6"][_id], SRV8)
assert [rv8["S6"][i] for i in ["S6-1", "S6-2", "S6-3", "S6-4"]] == ["supported", "not supported", "not supported", "not supported"]
# design facts (dataset split sizes): labelled in-scope validation queries per class used by BBSE and BCTS
# (hubharness.splits.val_in; CLINC150 20 per intent, BANKING77 4-19; research_notes/review_v8/DESIGN.md preflight,
# re-counted 2026-12-04 with the hubness venv). Typed here because the datasets package is not a dependency of this script.
put("rv8_s6_valpc_min_data", 4, "hubharness.splits.val_in: BANKING77 in-scope validation, fewest queries per intent (DESIGN.md preflight)")
put("rv8_s6_valpc_max_data", 20, "hubharness.splits.val_in: CLINC150 in-scope validation, 20 queries per intent (DESIGN.md preflight)")

# ---------------------------------------------------------------- main-text Figures 1-5 (figures plan, commit bc8c819)
# Values plotted by research_notes/figures_plan/scripts/fig{1..5}_*.py (final render), copied unchanged to
# paper/latex/figs/main_fig*_values.json. Sources behind them: results/consolidated/all_results_long.csv (e42b70a),
# hub-options results/embed_dev/embed_all_methods*.csv (d1a82b1), results/skew_dev/skew_dev.csv (77004d8),
# results/decision/full_dev_all_methods.csv, results/review_v1/{an3,h5}, paper/data_an2_chance.csv, results/api_dev.
# Scope suffix: _open5 (2025 open encoders, test), _api3 (API encoders, test), _all8 (all 8), _data (2026 encoders,
# decision models, dev-split groups). Every dev-split value is EXPLORATORY with no hashed prediction (ledger tier P).
FIGS = OUT / "latex" / "figs"
_mf = {n: json.loads((FIGS / f"main_fig{n}_values.json").read_text(encoding="utf-8"))
       for n in ["1_advice", "2_headroom", "3_skew", "4_hubs", "5_decision"]}
SMF = {n: f"paper/latex/figs/main_fig{n}_values.json (figures plan bc8c819)" for n in _mf}
TSHORT = {"option_prior": "optprior", "csls": "csls", "inverted_softmax": "is", "sinkhorn": "sink", "knn_smooth": "knn",
          "centring": "cent", "whitening": "white", "centring_inverted_softmax": "cis", "proto_refine": "proto",
          "em_prior": "em", "raw+prior": "rawprior", "inverted_softmax+prior": "isprior", "sinkhorn+prior": "sinkprior",
          "knn_smooth+prior": "knnprior", "ot_unbalanced": "otu", "ot_unbalanced+prior": "otuprior",
          "t3a": "t3a", "t3a+prior": "t3aprior", "t3a_raw": "t3araw"}
_close = lambda a, b, tol: abs(float(a) - float(b)) <= tol  # noqa: E731

# Fig 1 (verdict matrix): per column and correction, mean gain over raw at the full option set, model-cluster 95% CI,
# cells that gain / cells, models. Columns: 2025 open (test), 2026 open (dev, probability space), API embedders (test),
# open decision <= 4B (dev), API decision (dev, 58 model x dataset pairs).
F1COL = {"emb_open_test": ("open25", "open5"), "emb_open_dev": ("open26", "data"), "emb_api": ("apiemb", "api3"),
         "dec_open": ("decopen", "data"), "dec_api": ("decapi", "data")}
_f1v = _mf["1_advice"]
for _col, (_cn, _sc) in F1COL.items():
    _c = _f1v[_col]
    _w = _c["stats"][_c["best"]]
    put(f"mf1_{_cn}_nmodels_{_sc}", int(_c["n_models"]), SMF["1_advice"] + f" ({_col})")
    put(f"mf1_{_cn}_ndatasets_{_sc}", int(_w["n_datasets"]), SMF["1_advice"] + f" ({_col}, winner row)")
    put(f"mf1_{_cn}_ncells_{_sc}", int(_w["n_cells"]), SMF["1_advice"] + f" ({_col}, winner row)")
    for _t, _s in _c["stats"].items():
        _k = f"mf1_{_cn}_{TSHORT[_t]}"
        assert _s["lo"] <= _s["mean"] <= _s["hi"] and abs(_s["mean"]) < 100, (_col, _t)
        put(f"{_k}_{_sc}", float(_s["mean"]), SMF["1_advice"] + f" ({_col}, {_t}, mean gain pts)", 1)
        put(f"{_k}_lo_{_sc}", float(_s["lo"]), SMF["1_advice"] + f" ({_col}, {_t}, model-cluster 95% CI)", 1)
        put(f"{_k}_hi_{_sc}", float(_s["hi"]), SMF["1_advice"] + f" ({_col}, {_t}, model-cluster 95% CI)", 1)
        put(f"{_k}_ngain_{_sc}", int(_s["n_gain"]), SMF["1_advice"] + f" ({_col}, {_t}, cells with gain > 0)")
        put(f"{_k}_ncells_{_sc}", int(_s["n_cells"]), SMF["1_advice"] + f" ({_col}, {_t}, cells)")
# the verdicts the figure prints follow from these stats
assert _f1v["emb_open_test"]["best"] == "t3a" and _f1v["emb_api"]["best"] == "t3a"   # X5 (kNN smoothing before)
assert _f1v["emb_open_dev"]["best"] == "sinkhorn+prior" and _f1v["dec_open"]["best"] == "inverted_softmax+prior"
assert set(_f1v["dec_open"]["ties"]) == {"knn_smooth+prior", "sinkhorn+prior"} and not _f1v["dec_api"]["has_winner"]
assert max(s["mean"] for s in _f1v["dec_api"]["stats"].values()) < 1.0  # "no gain >= 1 point"
# the 2025 test columns agree with the frozen extension test (b7_*) and the WoS note with the WoS test confirmation
assert _close(_f1v["emb_open_test"]["stats"]["knn_smooth"]["mean"], N["b7_knn_vs_raw_open5"], 0.006)
assert _close(_f1v["emb_api"]["stats"]["knn_smooth"]["mean"], N["b7_knn_api_vs_raw_api3"], 0.006)
assert _close(_f1v["_wos_test_knn_prior_vs_raw_prior_pts"], N["dapi_wos_C1_diff_data"], 0.006)

HUBOPT = Path("C:/repos/hub-options")
_LONG = pd.read_csv(R / "consolidated" / "all_results_long.csv")
# The main figures were rendered from the consolidated table at e42b70a. bdc3b9c later added harrier-27B on dev as a
# > 4B reference row that no figure plots; keep the figure-backed keys on the figures' model set.
_LONG = _LONG[~_LONG["model"].astype(str).str.lower().str.contains("harrier-27b")].copy()


def _drop_suspect(d):
    """EmbeddingGemma-2 on BANKING77 (dev) is excluded everywhere (likely train contamination), as in the figure scripts."""
    rule = (d["model"].astype(str).str.lower().str.contains("embeddinggemma-2")
            & (d["dataset"].astype(str).str.lower() == "banking77") & d["split"].astype(str).str.startswith("dev"))
    if "flag" in d.columns:
        rule = rule | d["flag"].fillna("").astype(str).str.contains("suspect")
    # harrier-27B (> 4B reference row, consolidated bdc3b9c / hub-options d3b8e1f) postdates the figure renders
    rule = rule | d["model"].astype(str).str.lower().str.contains("harrier-27b")
    return d[~rule].copy()


def _f2b_medians(col, tech):
    """Fig 2b: median share of raw errors fixed (100 x gain / raw error) by a group's pick, per intent dataset, at the
    full option set; cells with raw error < 3% dropped (research_notes/figures_plan/scripts/fig2_headroom.py)."""
    f = _drop_suspect(_LONG)
    f = f[f["full_K"] & ~f["model"].str.contains("d256")]
    if col == "emb_open_dev":
        p = pd.concat([pd.read_csv(HUBOPT / "results" / "embed_dev" / fn) for fn in
                       ("embed_all_methods.csv", "embed_all_methods_topic.csv")], ignore_index=True)
        p = p.rename(columns={"encoder": "model", "method": "technique"})
        p["gain_pts"] = 100 * p["gain"].fillna(0.0)
        p["split"] = "dev (full)"
        p = _drop_suspect(p)
    else:
        p = {"emb_open_test": f[(f["type"] == "Embedding (open)") & (f["split"] == "test")],
             "emb_api": f[f["type"] == "Embedding (API)"],
             "dec_open": f[(f["type"] == "Decision model (open weights)") & (f["split"] == "dev (full)")],
             "dec_api": f[f["type"] == "Decision model (API)"]}[col]
    raw = p[p["technique"] == "raw"].drop_duplicates(["model", "dataset"]).set_index(["model", "dataset"])["acc"]
    q = p[(p["technique"] == tech) & p["dataset"].isin(DS)].drop_duplicates(["model", "dataset"]).copy()
    q["raw_err"] = [100 * (1 - raw.get((m, d), np.nan)) for m, d in zip(q["model"], q["dataset"])]
    q = q.dropna(subset=["raw_err"])
    q = q[q["raw_err"] >= 3.0]
    q["share"] = 100 * q["gain_pts"] / q["raw_err"]
    out = q.groupby("dataset")["share"].median().to_dict()
    out["_all"], out["_n"] = float(q["share"].median()), len(q)
    return out


# Fig 2 (headroom): (a) mean gain of the best pre-registered correction per K bucket (1..4 = K 8, 16, 32, full set);
# (b) median share of raw errors fixed by each group's Fig 1 pick on the 4 shared intent datasets.
_f2 = _mf["2_headroom"]
BUCKET = {"1.0": "k8", "2.0": "k16", "3.0": "k32", "4.0": "full"}
for _g, _gn, _sc in [("Embedding (open)", "open25", "open5"), ("Embedding (API)", "apiemb", "api3"),
                     ("Embedding (open) 2026 dev", "open26", "data"), ("Decision model (API)", "decapi", "data")]:
    for _b, _v in _f2["a"][_g]["mean_by_bucket"].items():
        put(f"mf2a_{_gn}_{BUCKET[_b]}_{_sc}", float(_v), SMF["2_headroom"] + f" (a, {_g}, mean gain pts)", 1)
    put(f"mf2a_{_gn}_nmodels_{_sc}", int(_f2["a"][_g]["n_models"]), SMF["2_headroom"] + f" (a, {_g})")
assert _f2["a"]["Embedding (open) 2026 dev"]["implementation"].startswith("embedding space")
assert _close(_f2["a"]["Embedding (open)"]["mean_by_bucket"]["4.0"], np.mean([N[f"best_gap_{d}_full_open5"] for d in DS]), 0.006)
# review_v7 M1: panel (a)'s solid line takes the best correction separately at each K; H1 tracks the one chosen at the
# full set. The two agree at the full set and the per-K maximum is never below the tracked value.
for _g, _sc in [("Embedding (open)", "open5"), ("Embedding (API)", "api3")]:
    _mh = bt[_sc].groupby(["dataset", "K"]).gap.mean()
    assert _close(_f2["a"][_g]["mean_by_bucket"]["4.0"], np.mean([_mh.loc[(d, KMAX[d])] for d in DS]), 0.006), _g
    assert _f2["a"][_g]["mean_by_bucket"]["1.0"] >= np.mean([_mh.loc[(d, 8)] for d in DS]) - 1e-9, _g
for _g, _gn, _sc in [("Embedding (open)", "open25", "open5"), ("Embedding (API)", "apiemb", "api3")]:
    _vv = _f2["a"]["V1_val_selected_means"][_g]
    put(f"mf2a_v1_{_gn}_k8_{_sc}", float(_vv["gap_k8"]), SMF["2_headroom"] + f" (a, E-held V1, {_g})", 1)
    put(f"mf2a_v1_{_gn}_full_{_sc}", float(_vv["gap_kmax"]), SMF["2_headroom"] + f" (a, E-held V1, {_g})", 1)
for _col, (_cn, _sc) in F1COL.items():
    _b2 = _f2["b"][_col]
    assert _b2["technique"] == _f1v[_col]["best"], (_col, _b2["technique"])
    put(f"mf2b_{_cn}_median_{_sc}", float(_b2["median_share_fixed_pct"]), SMF["2_headroom"] + f" (b, {_col}, median % of raw errors fixed)", 0)
    put(f"mf2b_{_cn}_npoints_{_sc}", int(_b2["n_points"]), SMF["2_headroom"] + f" (b, {_col}, cells)")
    put(f"mf2b_{_cn}_ndropped_{_sc}", int(_b2["n_dropped_raw_err_lt_3pct"]), SMF["2_headroom"] + f" (b, {_col}, raw error < 3% dropped)")
    put(f"mf2b_{_cn}_nbelow_{_sc}", int(_b2["n_below_axis"]), SMF["2_headroom"] + f" (b, {_col}, below the axis)")
    # the JSON stores these medians rounded to 1 dp; rounding that again to 0 dp double-rounds (review_v7 N14), so
    # recompute them unrounded from the same rows the figure script used and check against the JSON
    _md = _f2b_medians(_col, _b2["technique"])
    assert _close(_md["_all"], _b2["median_share_fixed_pct"], 1e-6) and _md["_n"] == _b2["n_points"], _col
    for _d, _v in _b2["median_by_dataset_pct"].items():
        assert _close(_md[_d], _v, 0.051), (_col, _d)
        put(f"mf2b_{_cn}_{_d}_{_sc}", float(_md[_d]), SMF["2_headroom"] + f" (b, {_col}, {_d} median %; recomputed unrounded from "
            "results/consolidated/all_results_long.csv and hub-options embed_dev as the figure script does)", 0)

# Fig 3 (skew): row 1 = E3 (test resampled, 2025 open, embedding space; already in crv_e3_*); row 2 = dev, probability
# space, pooled over CLINC150 and BANKING77 (hub-options skew_dev, 77004d8). Keys: mf3_<dev26|dec>_<tech>[_or|_est]_s<..>.
_f3 = _mf["3_skew"]
SKS = {"0.0": "s0", "0.5": "s05", "1.0": "s1", "1.5": "s15"}
_sd = pd.read_csv(HUBOPT / "results" / "skew_dev" / "skew_dev.csv")
_sd["split"] = "dev"
_sd = _drop_suspect(_sd)
_k3 = ["kind", "dataset", "model", "s", "seed"]
_raw3 = _sd[_sd.method == "raw"].set_index(_k3)["acc"]
_sd = _sd[_sd.method != "raw"].copy()
_sd["gain"] = 100 * (_sd["acc"].to_numpy() - _raw3.reindex(pd.MultiIndex.from_frame(_sd[_k3])).to_numpy())
_pool3 = (_sd.groupby(["kind", "dataset", "model", "method", "s"])["gain"].mean()
          .groupby(["kind", "method", "s"]).mean())  # per model x dataset cell over seeds, then pooled over cells
POOL3 = {}  # (row, method, s string) -> unrounded pooled mean gain
for _row, _rn in [("dev_embedding", "dev26"), ("dev_decision", "dec")]:
    for _t, _byS in _f3[_row]["pooled_mean"].items():
        _base, _, _pr = _t.partition(":")
        _tn = TSHORT[_base] + {"oracle": "_or", "est": "_est", "": ""}[_pr]
        for _s, _v in _byS.items():
            _u = float(_pool3.loc[(_row.split("_")[1], _t, float(_s))])
            assert _close(_u, _v, 0.006), (_row, _t, _s)
            POOL3[(_row, _t, _s)] = _u
            put(f"mf3_{_rn}_{_tn}_{SKS[_s]}_data", _u, SMF["3_skew"] + f" ({_row}, {_t}, s={_s}, pooled mean gain pts; "
                "recomputed unrounded from hub-options results/skew_dev/skew_dev.csv as the figure script does)", 1)
    for _d, _n in _f3[_row]["n_models_by_dataset"].items():
        put(f"mf3_{_rn}_nmodels_{_d}_data", int(_n), SMF["3_skew"] + f" ({_row}, models on {_d})")
assert _f3["dev_embedding"]["pick"] == _f1v["emb_open_dev"]["best"] and _f3["dev_decision"]["pick"] == _f1v["dec_open"]["best"]
# row 1 agrees with the E3 keys already in the paper
for _d in ["clinc150", "banking77"]:
    for _t, _tn in [("sinkhorn", "sink"), ("x_knn_smooth", "knn"), ("sinkhorn+oracle", "sinkor"), ("sinkhorn+est", "sinkest")]:
        for _s, _sn in [("0.0", "s0"), ("1.5", "s15")]:
            assert _close(_f3[_d][_t][_s], N[f"crv_e3_{_d}_{_tn}_{_sn}_open5"], 0.051), (_d, _t, _s)
# an estimated prior on even traffic (worst over every prior-aware line drawn with it) and at the strongest skew (best)
_EST1 = ["sinkhorn+est", "inverted_softmax+est", "centring_inverted_softmax+est"]
_EST2 = ["sinkhorn+prior:est", "inverted_softmax+prior:est", "knn_smooth+prior:est", "ot_unbalanced+prior:est"]
_e0 = [_f3[d][t]["0.0"] for d in ["clinc150", "banking77"] for t in _EST1] + \
      [POOL3[(r, t, "0.0")] for r in ["dev_embedding", "dev_decision"] for t in _EST2]
_e15 = [_f3[d][t]["1.5"] for d in ["clinc150", "banking77"] for t in _EST1] + \
       [POOL3[(r, t, "1.5")] for r in ["dev_embedding", "dev_decision"] for t in _EST2]
put("mf3_est_s0_worst_data", float(min(_e0)), SMF["3_skew"] + " (estimated prior, s=0, worst line in either row)", 1)
put("mf3_est_s15_best_data", float(max(_e15)), SMF["3_skew"] + " (estimated prior, s=1.5, best line in either row)", 1)
_trueall = [POOL3[(r, t, s)] for r in ["dev_embedding", "dev_decision"]
            for t in ["sinkhorn+prior:oracle", "inverted_softmax+prior:oracle", "knn_smooth+prior:oracle", "ot_unbalanced+prior:oracle"]
            for s in ["0.0", "0.5", "1.0", "1.5"]]
put("mf3_true_max_data", float(max(_trueall)), SMF["3_skew"] + " (true prior, dev rows, best pooled gain)", 1)
put("mf3_worst_balancing_data", float(min(_f3["clinc150"]["worst_at_1.5"], _f3["banking77"]["worst_at_1.5"],
                                            min(POOL3[(r, t, "1.5")] for r in ["dev_embedding", "dev_decision"]
                                                for t in ["sinkhorn", "inverted_softmax", "knn_smooth", "csls", "ot_unbalanced"]))),
    SMF["3_skew"] + " (worst balancing correction at s=1.5, either row)", 1)
assert all(v >= 0 for v in _trueall[::4])  # the true-prior lines start at or above raw on even traffic
# review_v7 M2: on dev, the share of each group's true-prior gain over raw that the label-free estimate keeps
_kd = {}
for _row, _rn, _pk in [("dev_embedding", "dev26", "sinkhorn+prior"), ("dev_decision", "dec", "inverted_softmax+prior")]:
    assert _f3[_row]["pick"] == _pk
    for _s, _sn in [("1.0", "s1"), ("1.5", "s15")]:
        _kd[(_rn, _sn)] = 100 * POOL3[(_row, _pk + ":est", _s)] / POOL3[(_row, _pk + ":oracle", _s)]
        put(f"estkeep_{_rn}_{_sn}_data", _kd[(_rn, _sn)], SMF["3_skew"] + f" ({_row}, {_pk}: estimated / true prior gain over raw, s={_s}, %)", 0)
put("estkeep_dev_min_data", min(_kd.values()), SMF["3_skew"] + " (min over both dev rows x s=1, 1.5, %)", 0)
put("estkeep_dev_max_data", max(_kd.values()), SMF["3_skew"] + " (max over both dev rows x s=1, 1.5, %)", 0)
assert N["estkeep_dev_max_data"] < N["estkeep_e3_max_open5"]

# Fig 4 (hubs in open embedders, test): (a) An2 excess with an encoder x subset row bootstrap CI at the full set;
# (b) An3 with hubs from validation picks: change in hub share of errors when abstaining, encoder-clustered CI;
# (c) E-H5 hubs (validation picks): OOS share vs the in-scope share on the same options (post hoc reference).
_f4 = _mf["4_hubs"]
for _d, _K in [("clinc150", 150), ("banking77", 77)]:
    _a = _f4["a"][_d]
    assert _close(_a["excess_by_K"]["8"], N[f"excess_{_d}_k8_open5"], 0.006) and _close(_a["excess_by_K"][str(_K)], N[f"excess_{_d}_full_open5"], 0.006)
    put(f"mf4a_{_d}_full_lo_open5", float(_a["ci_at_full"][0]), SMF["4_hubs"] + f" (a, {_d}, row-bootstrap 95% CI)", 2)
    put(f"mf4a_{_d}_full_hi_open5", float(_a["ci_at_full"][1]), SMF["4_hubs"] + f" (a, {_d}, row-bootstrap 95% CI)", 2)
for _c, _cn in [("keep 90%", "cov90"), ("keep 80%", "cov80")]:
    _b = _f4["b"][_c]
    put(f"mf4b_{_cn}_change_open5", float(_b["mean_change_pts"]), SMF["4_hubs"] + f" (b, {_c}, mean change in hub share of errors, pts)", 1)
    put(f"mf4b_{_cn}_lo_open5", float(_b["encoder_clustered_ci"][0]), SMF["4_hubs"] + f" (b, {_c}, encoder-clustered 95% CI)", 1)
    put(f"mf4b_{_cn}_hi_open5", float(_b["encoder_clustered_ci"][1]), SMF["4_hubs"] + f" (b, {_c}, encoder-clustered 95% CI)", 1)
    put(f"mf4b_{_cn}_nrise_open5", int(_b["n_rise"]), SMF["4_hubs"] + f" (b, {_c}, pairs whose share rises)")
    assert _b["n"] == 20
assert _f4["b"]["keep 80%"]["n"] - _f4["b"]["keep 80%"]["n_rise"] >= N["an3_val_share_drops_cov80_open5"]
put("mf4b_base_open5", float(_f4["b"]["mean_share_all_errors_pct"]), SMF["4_hubs"] + " (b, hub share of all errors, %)", 1)
_c4 = _f4["c"]
_o8 = list(_c4["oos_absorbed_pct"].values())
_i8 = list(_c4["inscope_share_pct"].values())
put("mf4c_oos_min_all8", float(min(_o8)), SMF["4_hubs"] + " (c, OOS share on the 10 validation hubs, %)", 1)
put("mf4c_oos_max_all8", float(max(_o8)), SMF["4_hubs"] + " (c, OOS share on the 10 validation hubs, %)", 1)
put("mf4c_ins_min_all8", float(min(_i8)), SMF["4_hubs"] + " (c, in-scope share on the same options, %; post hoc)", 1)
put("mf4c_ins_max_all8", float(max(_i8)), SMF["4_hubs"] + " (c, in-scope share on the same options, %; post hoc)", 1)
put("mf4c_uniform_data", float(_c4["uniform_pct"]), SMF["4_hubs"] + " (c, 10/150, %)", 1)
put("mf4c_ncontain0_all8", int(_c4["n_diff_ci_contains_0"]), SMF["4_hubs"] + " (c, Newcombe CI of OOS minus in-scope contains 0)")
put("mf4c_nbelow0_all8", int(_c4["n_diff_ci_below_0"]), SMF["4_hubs"] + " (c, Newcombe CI below 0)")
put("mf4c_nabove0_all8", int(_c4["n_diff_ci_above_0"]), SMF["4_hubs"] + " (c, Newcombe CI above 0)")
put("mf4c_nenc_all8", len(_o8), SMF["4_hubs"] + " (c, encoders)")
_bs = _c4["oos_minus_inscope_newcombe_ci_pts"]["bge-small"]
for _i, _nm in enumerate(["diff", "lo", "hi"]):
    put(f"mf4c_bgesmall_{_nm}_open5", float(_bs[_i]), SMF["4_hubs"] + " (c, BGE-small OOS minus in-scope, Newcombe, pts)", 1)
for _i, _nm in enumerate(["diff", "lo", "hi"]):
    put(f"mf4c_meandiff_{_nm}_all8", float(_c4["mean_oos_minus_inscope_pts_encoder_boot"][_i]), SMF["4_hubs"] + " (c, mean OOS minus in-scope, encoder bootstrap, pts)", 1)
assert _c4["n_diff_ci_contains_0"] + _c4["n_diff_ci_below_0"] + _c4["n_diff_ci_above_0"] == len(_o8) == 8
assert _close(min(_c4["oos_absorbed_pct"][e] for e in OPEN5), N["rv1_h5_abs_min_open5"], 0.051)
assert _close(max(_c4["oos_absorbed_pct"][e] for e in OPEN5), N["rv1_h5_abs_max_open5"], 0.051)

# Fig 5 (decision models): (a) open decision models <= 4B on the full dev split of 6 datasets (exploratory);
# (b) WoS and LEDGAR test contrasts (separate pre-registrations; already dapi_*), asserted equal here.
_f5 = _mf["5_decision"]
_s5 = _f5["a"]["_summary"]
for _k, _nm, _nd in [("mean_gain_knn", "knn", 1), ("mean_gain_knn_prior", "knnprior", 1), ("max_gain_knn_prior", "knnprior_max", 1),
                     ("mean_gain_sinkhorn", "sink", 1), ("mean_gain_sinkhorn_prior", "sinkprior", 1)]:
    put(f"mf5a_{_nm}_data", float(_s5[_k]), SMF["5_decision"] + f" (a, {_k}, pts)", _nd)
for _k, _nm in [("n_rows", "nrows"), ("n_prior_adds", "prioradds"), ("n_em_below_axis", "em_below12"),
                ("n_em_acc_below_5pct", "em_acc5"), ("n_em_all_on_one_option", "em_one")]:
    put(f"mf5a_{_nm}_data", int(_s5[_k]), SMF["5_decision"] + f" (a, {_k})")
_rows5 = {k: v for k, v in _f5["a"].items() if not k.startswith("_")}
assert len(_rows5) == _s5["n_rows"] == 24
assert _close(np.mean([v["gain_knn"] for v in _rows5.values()]), _s5["mean_gain_knn"], 1e-6)
assert sum(v["em_all_on_one_option"] for v in _rows5.values()) == _s5["n_em_all_on_one_option"]
assert _close(_s5["mean_gain_knn"], _f1v["dec_open"]["stats"]["knn_smooth"]["mean"], 1e-6) and _close(_s5["mean_gain_knn_prior"], _f1v["dec_open"]["stats"]["knn_smooth+prior"]["mean"], 1e-6)
put("mf5a_em_min_data", float(min(v["gain_em"] for v in _rows5.values())), SMF["5_decision"] + " (a, worst EM gain, pts)", 1)
_b5 = {(r["ds"], r["contrast"][:3], r["who"]): r for r in _f5["b"]}
for (_ds, _ct, _who), _key in [(("WoS", "kNN", "pooled"), "dapi_wos_C1"), (("WoS", "CSL", "pooled"), "dapi_wos_C2"),
                               (("LEDGAR", "kNN", "pooled"), "dapi_led_C1"), (("LEDGAR", "CSL", "pooled"), "dapi_led_C2")]:
    _r = _b5[(_ds, _ct, _who)]
    assert _close(_r["diff"], N[_key + "_diff_data"], 0.006) and _close(_r["lo"], N[_key + "_lo_data"], 0.006) and _close(_r["hi"], N[_key + "_hi_data"], 0.006), _key
assert _close(_b5[("WoS", "kNN", "OpenAI")]["diff"], N["dapi_wos_C1_openai_diff_data"], 0.051)
# apis.tex: the LEDGAR L1 interval's upper end lies below the WoS C1 gain (review_v7 R1 W7)
assert N["dapi_led_C1_hi_data"] < N["dapi_wos_C1_diff_data"]
assert _close(_b5[("LEDGAR", "CSL", "Jev")]["diff"], N["dapi_led_C2_jev_diff_data"], 0.051)

# ---------------------------------------------------------------- main-text Figure 1 (per-model bars, Benjy 2026-12-04)
# research_notes/figures_plan/drafts/final/fig1_alt_bars_all.* (script scripts/fig1_alt_bars.py), copied unchanged to
# paper/latex/figs/main_fig1_bars*. One bar per model: raw accuracy and the gain of that model's best correction (chosen
# per model after the fact, so an upper bound), each averaged with equal weight over CLINC150, BANKING77, HWU64 and
# MASSIVE at the full option set (EmbeddingGemma-2 without BANKING77). Groups and scope suffixes as Fig. A (mf1_*).
SMFB = "paper/latex/figs/main_fig1_bars_values.json (figures plan, fig1_alt_bars.py, variant rec)"
# Since the 16-page plan (2026-12-05) the cap is each group's recommended correction (Fig. A verdict, the same
# technique for every model of the group), not each model's post hoc best; a model whose pick loses shows a loss.
_fb = json.loads((FIGS / "main_fig1_bars_values.json").read_text(encoding="utf-8"))
assert _fb["variant"] == "rec" and _fb["datasets"] == ["clinc150", "banking77", "hwu64", "massive_en"]
put("mfb_nmodels_data", len(_fb["per_model"]), SMFB + " (models, all groups)")
put("mfb_ndatasets_data", len(_fb["datasets"]), SMFB + " (datasets averaged)")
for _col, (_cn, _sc) in F1COL.items():
    _g = _fb["per_group"][_col]
    _ms = [m for m in _fb["per_model"] if m["group"] == _col]
    assert len(_ms) == _g["n_models"] == _f1v[_col]["n_models"], _col
    assert _close(np.mean([m["best_gain"] for m in _ms]), _g["mean_gain"], 0.001) and _close(np.mean([m["base_acc"] for m in _ms]), _g["mean_base"], 0.001)
    assert len({m["best_technique"] for m in _ms}) == 1, _col  # one recommended pick per group
    put(f"mfb_{_cn}_nmodels_{_sc}", int(_g["n_models"]), SMFB + f" ({_col}, models)")
    put(f"mfb_{_cn}_base_{_sc}", float(_g["mean_base"]), SMFB + f" ({_col}, mean raw accuracy %)", 1)
    put(f"mfb_{_cn}_gain_{_sc}", float(_g["mean_gain"]), SMFB + f" ({_col}, mean gain of the group's recommended correction, pts)", 1)
    put(f"mfb_{_cn}_gainmin_{_sc}", float(min(m["best_gain"] for m in _ms)), SMFB + f" ({_col}, smallest per-model gain of the recommended correction, pts)", 1)
    put(f"mfb_{_cn}_gainmax_{_sc}", float(max(m["best_gain"] for m in _ms)), SMFB + f" ({_col}, largest per-model gain of the recommended correction, pts)", 1)
    for _t in sorted({m["best_technique"] for m in _ms}):
        put(f"mfb_{_cn}_n{TSHORT.get(_t, _t)}_{_sc}", sum(m["best_technique"] == _t for m in _ms),
            SMFB + f" ({_col}, models whose best correction is {_t})")
# Where every model of a group has the same best correction, the group mean equals Fig. A's cell mean for it (same
# datasets, 4 per model, so model and cell weights agree): 2025 open and API embedders (T3A since X5, 2026-12-05;
# kNN smoothing before). The T3A means also equal the hashed X5 / X5-ext summaries.
assert {m["best_technique"] for m in _fb["per_model"] if m["group"] == "emb_open_test"} == {"t3a"}
assert {m["best_technique"] for m in _fb["per_model"] if m["group"] == "emb_api"} == {"t3a"}
assert _close(_fb["per_group"]["emb_open_test"]["mean_gain"], _f1v["emb_open_test"]["stats"]["t3a"]["mean"], 0.006)
assert _close(_fb["per_group"]["emb_api"]["mean_gain"], _f1v["emb_api"]["stats"]["t3a"]["mean"], 0.006)
assert N["mfb_open25_gain_open5"] == N["mf1_open25_t3a_open5"] and N["mfb_apiemb_gain_api3"] == N["mf1_apiemb_t3a_api3"]
assert _close(N["mfb_open25_gain_open5"], N["x5_t3a_vs_raw_open5"], 0.06) and _close(N["mfb_apiemb_gain_api3"], N["xe_t3a_vs_raw_api3"], 0.06)
# The 2026 encoders all pick Sinkhorn + prior, as Fig. A's verdict; the bar mean differs from mf1_open26_sinkprior_data
# because Fig. A also averages WoS and LEDGAR and weights cells, not models.
assert {m["best_technique"] for m in _fb["per_model"] if m["group"] == "emb_open_dev"} == {_f1v["emb_open_dev"]["best"]}
assert N["mfb_nmodels_data"] == sum(N[f"mfb_{_cn}_nmodels_{_sc}"] for _cn, _sc in F1COL.values())

# Fig. A's dev picks restricted to the 4 intent datasets of Fig. 1 (review_v8 M2/E: the bars average these 4 datasets,
# Fig. A also WoS and LEDGAR, and for the API decision models 10 datasets). Same cell selection as
# research_notes/figures_plan/scripts/fig1_advice.py column_cells(); cell-weighted mean over model x dataset cells, as
# Fig. A. Asserted: over all datasets the same code reproduces Fig. A's means (mf1_*).
SMF4 = ("all_results_long.csv (e42b70a) and hub-options embed_dev/embed_all_methods{,_topic}.csv; Fig. A cell selection "
        "(fig1_advice.py column_cells), restricted to CLINC150, BANKING77, HWU64, MASSIVE; cell-weighted mean gain pts")
_fa = _drop_suspect(_LONG)
_fa = _fa[_fa["full_K"] & (_fa["technique"] != "raw")]
_p26 = pd.concat([pd.read_csv(HUBOPT / "results" / "embed_dev" / fn) for fn in
                  ("embed_all_methods.csv", "embed_all_methods_topic.csv")], ignore_index=True)
_p26 = _p26.rename(columns={"encoder": "model", "method": "technique"})
_p26["gain_pts"] = 100 * _p26["gain"].fillna(0.0)
_p26["split"] = "dev (full)"
_p26 = _drop_suspect(_p26)
_p26 = _p26[_p26["technique"] != "raw"]
_dapi = _fa[_fa["type"] == "Decision model (API)"]
_dapi = _dapi.merge(_dapi[_dapi["technique"] == "knn_smooth+prior"][["model", "dataset"]].drop_duplicates(),
                    on=["model", "dataset"])
_FA = {"emb_open_dev": _p26,
       "dec_open": _fa[(_fa["type"] == "Decision model (open weights)") & (_fa["split"] == "dev (full)")],
       "dec_api": _dapi}
for _col, _t in [("emb_open_dev", "sinkhorn+prior"), ("dec_open", "inverted_softmax+prior"),
                 ("dec_open", "knn_smooth+prior"), ("dec_open", "sinkhorn+prior"), ("dec_api", "knn_smooth+prior")]:
    _cn, _sc = F1COL[_col]
    _ct = _FA[_col][_FA[_col]["technique"] == _t]
    assert _close(_ct["gain_pts"].mean(), _f1v[_col]["stats"][_t]["mean"], 0.006), (_col, _t)  # reproduces Fig. A
    assert len(_ct) == _f1v[_col]["stats"][_t]["n_cells"], (_col, _t)
    _c4 = _ct[_ct["dataset"].isin(DS)]
    assert set(_c4["dataset"]) == set(DS), (_col, _t)
    put(f"mf1_{_cn}_{TSHORT[_t]}_int4_{_sc}", float(_c4["gain_pts"].mean()), SMF4 + f" ({_col}, {_t})", 1)
    put(f"mf1_{_cn}_{TSHORT[_t]}_int4_ncells_{_sc}", int(len(_c4)), SMF4 + f" ({_col}, {_t}, cells)")
    # on the 4 intent datasets the per-model best (Fig. 1 bars) is at least the fixed pick, up to weighting
    assert N[f"mf1_{_cn}_{TSHORT[_t]}_int4_{_sc}"] < N[f"mf1_{_cn}_{TSHORT[_t]}_{_sc}"], (_col, _t)
# Fig. 1 bars now show these same picks (variant rec): equal up to model vs cell weighting
for _k, _g in [("open26_sinkprior", "open26"), ("decopen_isprior", "decopen"), ("decapi_knnprior", "decapi")]:
    assert abs(N[f"mf1_{_k}_int4_data"] - N[f"mfb_{_g}_gain_data"]) <= 0.2, (_k, N[f"mf1_{_k}_int4_data"], N[f"mfb_{_g}_gain_data"])

# ---------------------------------------------------------------- prediction ledger counts (paper/ledger/predictions.csv)
# One row per prediction or reported analysis; tiers C (confirmatory), F (pre-specified follow-up), X (exploratory,
# prediction hashed before the run), P (post hoc or unplanned). See paper/ledger/README.md.
SLG = "paper/ledger/predictions.csv (prediction ledger; counts of rows)"
_lg = pd.read_csv(OUT / "ledger" / "predictions.csv", dtype=str, keep_default_na=False)
assert set(_lg.tier) <= {"C", "F", "X", "P"}, set(_lg.tier)
assert set(_lg.verdict) <= {"supported", "not supported", "descriptive", "equivalent", "withdrawn"}, set(_lg.verdict)
assert all(_lg.deviation[_lg.verdict == "withdrawn"] == "yes")  # a withdrawn row is a deviation (README)
assert set(_lg.deviation) <= {"yes", "no"} and _lg.row.is_unique
assert all(_k == "none" or _k in N for _k in _lg.result_key), [_k for _k in _lg.result_key if _k != "none" and _k not in N]
put("ledger_n_total_data", len(_lg), SLG)
for _t in ["C", "F", "X", "P"]:
    _lt = _lg[_lg.tier == _t]
    put(f"ledger_n_{_t}_data", len(_lt), SLG + f" (tier {_t})")
    put(f"ledger_n_supported_{_t}_data", int(_lt.verdict.isin(["supported", "equivalent"]).sum()), SLG + f" (tier {_t}, supported)")
    put(f"ledger_n_notsupported_{_t}_data", int((_lt.verdict == "not supported").sum()), SLG + f" (tier {_t}, not supported)")
    put(f"ledger_n_tested_{_t}_data", int(_lt.verdict.isin(["supported", "equivalent", "not supported"]).sum()),
        SLG + f" (tier {_t}, rows with a verdict)")
# Confirmatory rows split by pre-registration (review_v8 C): the main freeze (prereg-v1: Phase 1 gate and H1-H9) and
# the two later decision-API test pre-registrations (WoS C1/C2, LEDGAR C1/C2/M1 = L1-L3).
_lc = _lg[_lg.tier == "C"]
_lc_main = _lc[_lc.family.str.startswith("prereg-v1")]
_lc_late = _lc[~_lc.family.str.startswith("prereg-v1")]
assert set(_lc_late.family) == {"WoS test pre-registration", "LEDGAR test pre-registration"}, set(_lc_late.family)
put("ledger_n_C_main_data", len(_lc_main), SLG + " (tier C, main pre-registration prereg-v1 incl. the gate)")
put("ledger_n_supported_C_main_data", int(_lc_main.verdict.isin(["supported", "equivalent"]).sum()),
    SLG + " (tier C, prereg-v1, supported)")
put("ledger_n_notsupported_C_main_data", int((_lc_main.verdict == "not supported").sum()),
    SLG + " (tier C, prereg-v1, not supported: the hub-specific hypotheses)")
put("ledger_n_C_later_data", len(_lc_late), SLG + " (tier C, WoS and LEDGAR test pre-registrations)")
put("ledger_n_supported_C_later_data", int(_lc_late.verdict.isin(["supported", "equivalent"]).sum()),
    SLG + " (tier C, WoS and LEDGAR test pre-registrations, supported)")
assert N["ledger_n_C_main_data"] + N["ledger_n_C_later_data"] == N["ledger_n_C_data"]
assert N["ledger_n_supported_C_main_data"] + N["ledger_n_supported_C_later_data"] == N["ledger_n_supported_C_data"]
assert N["ledger_n_notsupported_C_main_data"] == N["ledger_n_notsupported_C_data"]  # every failure is in prereg-v1
assert set(_lc_main[_lc_main.verdict == "not supported"].registered_id) == {"H2", "H3", "H4", "H6", "H9"}
put("ledger_n_deviation_data", int((_lg.deviation == "yes").sum()), SLG + " (rows that deviated from their plan)")
put("ledger_n_withdrawn_data", int((_lg.verdict == "withdrawn").sum()), SLG + " (rows withdrawn after the run)")

# ---------------------------------------------------------------- Figure 1 (two axes): values computed and asserted by
# paper/scripts/make_fig1_axes.py against numbers.tex; panel (a) fit is DESCRIPTIVE (no clustering), panel (b) is E3 (exploratory)
SF1 = "paper/latex/figs/fig1_values.json (make_fig1_axes.py)"
_f1 = json.loads((OUT / "latex" / "figs" / "fig1_values.json").read_text(encoding="utf-8"))
for _k, _v in _f1.items():
    if _k.startswith("_") or not isinstance(_v, dict) or not isinstance(_v.get("value"), (int, float)):
        continue
    _val = _v["value"]
    _nd = 0 if isinstance(_val, int) else (1 if _k.startswith("c2_") and "ratio" in _k or "realised" in _k else 2)
    put(_k, _val if isinstance(_val, int) else float(_val), SF1 + " -- " + _v.get("source", "")[:160], _nd)
    if "ci95" in _v:
        put(_k.replace("_open5", "_lo_open5").replace("_data", "_lo_data"), float(_v["ci95"][0]), SF1 + " (95% CI, descriptive)", 2)
        put(_k.replace("_open5", "_hi_open5").replace("_data", "_hi_data"), float(_v["ci95"][1]), SF1 + " (95% CI, descriptive)", 2)

# ---------------------------------------------------------------- abstract: rounded values (review_v6 V6: no 0.1-point
# skew magnitudes from 3 seeds in the abstract). Derived from keys above; the body keeps the unrounded values.
SAB = "rounded for the abstract from "
_s1 = [N["crv_e3_clinc150_sink_s1_open5"], N["crv_e3_banking77_sink_s1_open5"]]
put("abs_sink_s1_round_open5", int(round(abs(sum(_s1) / len(_s1)))), SAB + "crv_e3_{clinc150,banking77}_sink_s1_open5 (mean, absolute)")
put("abs_top_s1_lo_data", int(round(N["crv_e3_banking77_top_s1_data"])), SAB + "crv_e3_banking77_top_s1_data")
put("abs_top_s1_hi_data", int(round(N["crv_e3_clinc150_top_s1_data"])), SAB + "crv_e3_clinc150_top_s1_data")
assert all(x < 0 for x in _s1) and N["abs_top_s1_lo_data"] <= N["abs_top_s1_hi_data"]
put("abs_knn_round_open5", int(round(N["b7_knn_vs_raw_open5"])), SAB + "b7_knn_vs_raw_open5")  # 16-page abstract, 2026-12-05
put("mfb_ndev_models_data", int(N["mfb_open26_nmodels_data"]) + int(N["mfb_decopen_nmodels_data"]) + int(N["mfb_decapi_nmodels_data"]),
    SMFB + " (dev-split models: 2026 open encoders + open and API decision models)")
assert N["mfb_ndev_models_data"] + int(N["mfb_open25_nmodels_open5"]) + int(N["mfb_apiemb_nmodels_api3"]) == N["mfb_nmodels_data"]

# ---------------------------------------------------------------- write outputs
(OUT / "numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False), encoding="utf-8")
bad = [k for k in N if not re.search(r"_(open5|all8|api3|data)$", k)]
assert not bad, f"keys without a scope suffix: {bad}"

lines = ["% generated by paper/scripts/make_paper_numbers.py -- do not edit", ]
for k, v in N.items():
    val = f"{v:.{ND[k]}f}" if isinstance(v, float) else str(v)  # fixed decimals for every float (see FIXED_PREFIXES)
    if isinstance(v, float) and v < 0:
        val = "$-$" + val.lstrip("-")
    lines.append(f"\\expandafter\\def\\csname nv@{k}\\endcsname{{{val}}}")
(OUT / "latex" / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

ledger = ["# Numbers ledger (generated)", "",
          "Every value the paper prints through `\\nv{key}` comes from this table. Regenerate with "
          "`paper/scripts/make_paper_numbers.py`; never edit by hand.", "",
          "| Key | Value | Source |", "|---|---|---|"]
ledger += [f"| `{k}` | {v} | {s} |" for k, v, s in LEDGER]
(OUT / "numbers_ledger.md").write_text("\n".join(ledger) + "\n", encoding="utf-8")
print(f"{len(N)} numbers written")
