# PAPER COPY (2026-12-04) of research_notes/figures_plan/scripts/fig2_headroom.py: only the panel badge/legend
# strings changed ("post hoc (dev)"; Fig. 2a solid line); output goes to paper/latex/figs/main_*.
# Run from this folder: python fig2_headroom.py final
"""Figure 2 (v3): headroom sets how much a correction can recover.

(a) Gain of the best pre-registered correction vs number of options K, test split (H1 quantity: best of the 7 frozen
    corrections per model x dataset x K, chosen per cell on test; solid). Dashed: the same best correction chosen on
    validation (E-held V1; K = 8 and the full set only). API decision models (H9 arm): best of the 4 score-only
    corrections, swept only at K = 8 and the full set on CLINC150 and MASSIVE, drawn as unconnected squares.
(b) Share of raw errors fixed at the full option set, gain / raw error, one dot per model x dataset, in the five
    populations of Fig 1, with the median. Round 3: only the 4 intent datasets every population has (CLINC150,
    BANKING77, HWU64, MASSIVE-en); each population uses ITS Fig 1 pick (read from fig1_advice_values.json 'best');
    cells with raw error < 3% are dropped (the share is unstable there). Descriptive only: the share varies at least
    as much by dataset as by group (per-dataset medians in the JSON). 2026 open embedders come from the
    probability-space files (common.load_prob_2026), as in Fig 1.
    v2 plotted gain against raw error with Spearman CIs; review round 2 showed those CIs ignored model clustering
    and that gain <= raw error makes the relation partly mechanical. Clustered per-population Spearman values are kept
    in the values JSON.
Sources: results/consolidated/all_results_long.csv (+ embed_dev rows via common.load_long_merged);
results/review_v1/held/choices.csv (V1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import json

from common import (AXIS, CAT, FONT_MIN, INK, INK2, LOSS_TINT, PLAN, REV1, ROOT, badge, load_long_merged, load_prob_2026,
                    save, signed_ticks, style, tint, version_arg)

PREREG7 = ["centring", "whitening", "csls", "inverted_softmax", "centring_inverted_softmax", "sinkhorn",
           "option_prior"]
SCORE4 = ["csls", "inverted_softmax", "sinkhorn", "option_prior"]
API_ENC = {"openai-large", "openai-small", "gemini"}
YMIN = -14
INTENT4 = ["clinc150", "banking77", "hwu64", "massive_en"]
MIN_RAW_ERR = 3.0
PICK_LABEL = {"knn_smooth": "kNN", "t3a": "T3A", "sinkhorn+prior": "Sinkh.\n+ prior", "inverted_softmax+prior":
              "IS\n+ prior", "knn_smooth+prior": "kNN\n+ prior"}
POPS = [  # key, category, label, dev?
    ("emb_open_test", "Embedding (open)", "open\n2025", False),
    ("emb_open_dev", "Embedding (open)", "open\n2026", True),
    ("emb_api", "Embedding (API)", "API", False),
    ("dec_open", "Decision model (open weights)", "open\n≤ 4B", True),
    ("dec_api", "Decision model (API)", "API", True),
]


def kbucket(k, is_full):
    if is_full:
        return 4
    return {8: 1, 16: 2, 32: 3}.get(k, np.nan)


def spearman_cluster_ci(df, b=2000, seed=0):
    """Spearman(raw_err, gain) with a model-cluster bootstrap CI."""
    r = df["raw_err"].corr(df["gain_pts"], method="spearman")
    groups = [g for _, g in df.groupby("model")]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(b):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        bs.append(s["raw_err"].corr(s["gain_pts"], method="spearman"))
    return [float(r), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def population(f, key):
    if key == "emb_open_test":
        return f[(f["type"] == "Embedding (open)") & (f["split"] == "test")]
    if key == "emb_open_dev":
        return load_prob_2026()
    if key == "emb_api":
        return f[f["type"] == "Embedding (API)"]
    if key == "dec_open":
        return f[(f["type"] == "Decision model (open weights)") & (f["split"] == "dev (full)")]
    return f[f["type"] == "Decision model (API)"]


def build(version: str):
    style()
    d = load_long_merged()
    fig = plt.figure(figsize=(6.6, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.42)
    axa = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1])
    values = {"a": {}, "b": {}}

    # ---------- (a) ----------
    t = d[d["split"] == "test"].copy()
    kmax = t.groupby(["type", "dataset"])["K"].transform("max")
    t["kb"] = [kbucket(k, k == km) for k, km in zip(t["K"], kmax)]
    t = t.dropna(subset=["kb"])
    axa.axhspan(-3, 0, color=LOSS_TINT, lw=0, zorder=0)
    for cat in ["Embedding (open)", "Embedding (API)", "Decision model (API)"]:
        techs = PREREG7 if cat.startswith("Embedding") else SCORE4
        s = t[(t["type"] == cat) & t["technique"].isin(techs)]
        if cat == "Decision model (API)":
            s = s[s["kb"].isin([1, 4])]
        best = s.groupby(["model", "dataset", "kb"])["gain_pts"].max().reset_index()
        per_model = best.groupby(["model", "kb"])["gain_pts"].mean().unstack()
        col = CAT[cat]
        m = best.groupby("kb")["gain_pts"].mean()
        if cat == "Decision model (API)":
            axa.scatter(m.index, m.values, s=30, marker="s", color=col, edgecolor="white", lw=0.6, zorder=4)
        else:
            for _, row in per_model.iterrows():
                r = row.dropna()
                axa.plot(r.index, r.values, color=col, lw=0.7, alpha=0.55, zorder=2)
            axa.plot(m.index, m.values, color=col, lw=2.2, marker="o", ms=4.5, mfc=col, mec="white", mew=0.8,
                     zorder=3)
        values["a"][cat] = {"mean_by_bucket": m.round(3).to_dict(), "n_models": int(per_model.shape[0]),
                            "datasets": sorted(best["dataset"].unique().tolist())}
    # 2026 open encoders, dev, same frozen corrections (whitening not run there), intent datasets (dev2026_intent)
    dv = d[(d["type"] == "Embedding (open)") & (d["source"] == "hub-options dev2026_intent")].copy()
    if len(dv):
        dkmax = dv.groupby("dataset")["K"].transform("max")
        dv["kb"] = [kbucket(k, k == km) for k, km in zip(dv["K"], dkmax)]
        dv = dv.dropna(subset=["kb"])
        dv = dv[dv["technique"].isin(PREREG7)]
        bd = dv.groupby(["model", "dataset", "kb"])["gain_pts"].max().reset_index()
        md = bd.groupby("kb")["gain_pts"].mean()
        oc = CAT["Embedding (open)"]
        axa.plot(md.index, md.values, color=oc, lw=1.5, ls=(0, (5, 1.5, 1, 1.5)), marker="o", ms=4.4,
                 mfc=tint(oc, 0.35), mec=oc, mew=1.0, zorder=3)
        values["a"]["Embedding (open) 2026 dev"] = {
            "mean_by_bucket": md.round(3).to_dict(), "n_models": int(bd["model"].nunique()),
            "datasets": sorted(bd["dataset"].unique().tolist()),
            "techniques": sorted(dv["technique"].unique().tolist()), "source": "hub-options dev2026_intent",
            "split": "dev", "tier": "exploratory", "implementation": "embedding space (frozen test-grid code)"}
    ch = pd.read_csv(REV1 / "held" / "choices.csv")
    v1 = ch[ch["variant"] == "V1"].copy()
    v1["grp"] = np.where(v1["encoder"].isin(API_ENC), "Embedding (API)", "Embedding (open)")
    v1m = v1.groupby("grp")[["gap_k8", "gap_kmax"]].mean()
    for cat, r in v1m.iterrows():
        axa.plot([1, 4], [r["gap_k8"], r["gap_kmax"]], color=CAT[cat], lw=1.3, ls=(0, (3, 2)), zorder=3)
    values["a"]["V1_val_selected_means"] = v1m.round(3).to_dict(orient="index")
    lab26 = values["a"].get("Embedding (open) 2026 dev")
    if lab26:
        axa.text(4.15, lab26["mean_by_bucket"][4] + 0.35, "open 2026\n(dev)", color=INK,
                 fontsize=FONT_MIN + 0.3, va="center", ha="left", linespacing=1.0)
    for cat, yv, txt in [("Embedding (open)", values["a"]["Embedding (open)"]["mean_by_bucket"][4] - 0.25,
                          "open\nembedders"),
                         ("Embedding (API)", values["a"]["Embedding (API)"]["mean_by_bucket"][4], "API\nembedders"),
                         ("Decision model (API)", -0.7, "API decision\n(H9)")]:
        axa.text(4.15, yv, txt, color=INK, fontsize=FONT_MIN + 0.3, va="center", ha="left", fontweight="bold",
                 linespacing=1.0)
    axa.text(1.0, 6.85, "solid: best of 7, re-chosen at each K (post hoc)\ndashed: chosen on validation\ndash-dot: 2026, dev, best of 6",
             fontsize=FONT_MIN,
             color=INK2, va="top", linespacing=1.1)
    axa.axhline(0, color=AXIS, lw=0.9, zorder=1)
    axa.set_xticks([1, 2, 3, 4])
    axa.set_xticklabels(["8", "16", "32", "full\n60–150"])
    axa.set_xlim(0.8, 5.25)
    axa.set_ylim(-1.2, 6.9)
    signed_ticks(axa, "y", [0, 1, 2, 3, 4, 5])
    axa.spines["bottom"].set_bounds(1, 4)
    axa.set_xlabel("Number of options K")
    axa.set_ylabel("Gain of the best correction (points)")
    axa.set_title("(a) More options, more gain", loc="left", fontweight="bold", color=INK, pad=13, fontsize=8.6)
    badge(axa, "test · 2026 line: post hoc (dev)")

    # ---------- (b) ----------
    f = d[d["full_K"]].copy()
    f = f[~f["model"].str.contains("d256")]
    rng = np.random.default_rng(7)
    picks = json.load(open(ROOT / "paper" / "latex" / "figs" / "main_fig1_advice_values.json", encoding="utf-8"))
    for xi, (key, cat, lab, dev) in enumerate(POPS):
        p = population(f, key)
        raw = p[p["technique"] == "raw"].drop_duplicates(["model", "dataset"]).set_index(["model", "dataset"])["acc"]
        tech = picks[key]["best"]
        s = p[(p["technique"] == tech) & p["dataset"].isin(INTENT4)].drop_duplicates(["model", "dataset"]).copy()
        s["raw_err"] = [100 * (1 - raw.get((m, ds), np.nan)) for m, ds in zip(s["model"], s["dataset"])]
        s = s.dropna(subset=["raw_err"])
        n_low_err = int((s["raw_err"] < MIN_RAW_ERR).sum())
        s = s[s["raw_err"] >= MIN_RAW_ERR]
        s["share"] = 100 * s["gain_pts"] / s["raw_err"]
        col = CAT[cat]
        mk = "o" if cat.startswith("Embedding") else "s"
        axb.scatter(xi + rng.uniform(-0.2, 0.2, len(s)), s["share"], s=13, marker=mk, lw=0.9, edgecolor=col,
                    facecolor=(tint(col) if dev else col), alpha=0.95, zorder=3)
        low = s[s["share"] < YMIN]
        if len(low):
            axb.scatter([xi], [YMIN + 1.5], s=22, marker="v", color=col, zorder=4)
            axb.text(xi + 0.12, YMIN + 1.5, f"{len(low)} below", fontsize=FONT_MIN, color=INK2, va="center")
        med = float(s["share"].median())
        axb.plot([xi - 0.3, xi + 0.3], [med, med], color=INK, lw=1.8, zorder=4)
        axb.text(xi, 64, f"{med:.0f}%", ha="center", fontsize=7.2, fontweight="bold", color=INK)
        axb.text(xi, -0.155, PICK_LABEL.get(tech, tech), transform=axb.get_xaxis_transform(), ha="center",
                 va="top", fontsize=FONT_MIN, color=INK2, linespacing=1.0)
        values["b"][key] = {"technique": tech, "n_points": int(len(s)), "n_models": int(s["model"].nunique()),
                            "median_share_fixed_pct": med,
                            "share_range_pct": [float(s["share"].min()), float(s["share"].max())], "n_below_axis": int(len(low)),
                            "spearman_raw_err_gain_model_cluster": spearman_cluster_ci(s),
                            "split": "dev" if dev else "test", "n_dropped_raw_err_lt_3pct": n_low_err,
                            "median_by_dataset_pct": s.groupby("dataset")["share"].median().round(1).to_dict()}
    axb.axhline(0, color=AXIS, lw=0.9, zorder=1)
    axb.axhspan(-30, 0, color=LOSS_TINT, lw=0, zorder=0)
    axb.set_xticks(range(len(POPS)))
    axb.set_xticklabels([p[2] for p in POPS], fontsize=FONT_MIN, linespacing=1.0)
    axb.tick_params(axis="x", length=0)
    for x0, x1, txt in [(0, 2, "embedders"), (3, 4, "decision models")]:
        axb.annotate("", xy=(x0 - 0.3, -0.285), xytext=(x1 + 0.3, -0.285), xycoords=("data", "axes fraction"),
                     arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
        axb.text((x0 + x1) / 2, -0.305, txt, transform=axb.get_xaxis_transform(), ha="center", va="top",
                 fontsize=FONT_MIN + 0.3, color=INK, fontweight="bold")
    axb.set_xlim(-0.55, len(POPS) - 0.45)
    axb.set_ylim(YMIN, 70)
    signed_ticks(axb, "y", [-10, 0, 10, 20, 30, 40, 50, 60])
    axb.set_ylabel("Share of raw errors fixed (%)")
    axb.text(-0.45, 64, "median", fontsize=FONT_MIN, color=INK2, ha="right")
    axb.text(-0.62, -0.155, "pick", transform=axb.get_xaxis_transform(), fontsize=FONT_MIN, color=INK2, ha="right",
             va="top", style="italic")
    axb.set_title("(b) Share of raw errors fixed, by group", loc="left", fontweight="bold", color=INK, pad=13,
                  fontsize=8.6)
    badge(axb, "4 intent sets · each group's pick · solid test, light dev")
    alt = ("Two panels. (a) Line chart, test split: the best pre-registered correction's gain rises with the number "
           "of options, from about 1.5 to 3.5 points for open embedders and from about 0.7 to 2 points for API "
           "embedders; dashed lines, where the correction is chosen on validation, rise similarly; a dash-dot line "
           "for 2026 open embedders on the dev split rises from about 1.4 to 4.3 points; API decision models sit near "
           "zero at both K values swept. (b) Dot strips of the share of raw errors that each group's Figure 1 pick "
           "fixes at the full option set on the four intent datasets, one dot per model and dataset with raw error "
           "of at least 3%, in five groups: open embedders 2025 (test), open embedders 2026 (dev), API embedders "
           "(test), open decision models up to 4B (dev) and API decision models (dev). Medians are printed above "
           "each group; API decision models fix the smallest share.")
    save(fig, version, "fig2_headroom", values, alt)


if __name__ == "__main__":
    build(version_arg())
