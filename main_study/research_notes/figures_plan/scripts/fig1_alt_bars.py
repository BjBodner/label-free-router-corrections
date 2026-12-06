"""Figure 1 contender: one bar per model. Solid bar = the model's raw (uncorrected) accuracy averaged over the intent
datasets; translucent cap of the same colour = the extra accuracy from that model's best correction.

Datasets: the intent datasets every model was scored on, CLINC150, BANKING77, HWU64 and MASSIVE-en (variant 'all'),
or the first three only (variant 'nomassive'). Each model's numbers are the unweighted mean over those datasets at
the full option set. EmbeddingGemma-2 lacks BANKING77 (excluded: likely train contamination), so its mean is over
the remaining datasets (marked *).

Best correction: for each model, the correction with the highest mean gain over the same datasets, among the
corrections of Fig 1's rows that were run for its group (chosen per model, after the fact: an upper bound, not a
deployable choice). The technique is printed above each bar. If no correction gains, there is no cap ('none').

Splits: 2025 open and API embedders on the test split; 2026 open embedders, open decision models <= 4B and API
decision models on the dev split (exploratory). 2026 open embedders and decision models use probability-space
corrections, 2025 and API embedders embedding-space ones (as in Fig 1).

Data: results/consolidated/all_results_long.csv (e42b70a) through fig1_advice.column_cells (same populations as
Fig 1), and hub-options results/embed_dev/embed_all_methods.csv (2026 open embedders, common.load_prob_2026).

    python scripts/fig1_alt_bars.py final   -> drafts/final/fig1_alt_bars_{all,nomassive}.png|pdf|_values.json
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import fig1_advice as F
from common import (AXIS, CAT, FONT_MIN, INK, INK2, load_long_merged, load_prob_2026, save, style, version_arg)

INTENT4 = ["clinc150", "banking77", "hwu64", "massive_en"]
SHORT = {"knn_smooth": "kNN", "t3a": "T3A", "t3a+prior": "T3A + prior", "sinkhorn+prior": "Sinkhorn + prior", "knn_smooth+prior": "kNN + prior",
         "inverted_softmax+prior": "IS + prior", "raw+prior": "raw + prior", "option_prior": "option prior",
         "sinkhorn": "Sinkhorn", "inverted_softmax": "IS", "csls": "CSLS", "centring": "centring",
         "whitening": "whitening", "centring_inverted_softmax": "centring + IS", "proto_refine": "prototype",
         "em_prior": "EM prior", "none": "none"}
GROUP = {"emb_open_test": "Open embedders\n2025 · test", "emb_open_dev": "Open embedders 2026 · dev",
         "emb_api": "API emb.\ntest", "dec_open": "Open decision\n≤ 4B · dev", "dec_api": "API decision models · dev"}
ALPHA = 0.38


# Each group's recommended correction (Fig. 15 verdict, main_fig1_advice_values.json "best"); for API decision models
# no correction reaches the 1-point bar, and their best mean, kNN smoothing + prior, is shown.
# Embedders 2025 and API: T3A since X5 (2026-12-05; Fig. A verdict). API decision models keep kNN smoothing + prior:
# T3A + prior was run on their 4 intent datasets only (Fig. A pools 10), and both are within half a point of raw.
PICK = {"emb_open_test": "t3a", "emb_open_dev": "sinkhorn+prior", "emb_api": "t3a",
        "dec_open": "inverted_softmax+prior", "dec_api": "knn_smooth+prior"}


def table(datasets, pick=None):
    d = load_long_merged()
    p26 = load_prob_2026()
    f = d[d["full_K"]]
    names = d.drop_duplicates("model").set_index("model")["model_name"].to_dict()
    techs = [r[1] for r in F.ROWS]
    rows = []
    for key, cat, _, split in F.COLS:
        c = F.column_cells(d, key, p26)
        c = c[c["dataset"].isin(datasets) & c["technique"].isin(techs)]
        if key == "emb_open_dev":
            raw = p26[p26["technique"] == "raw"]
        else:
            raw = f[(f["technique"] == "raw") & f["model"].isin(c["model"].unique())]
            if key == "emb_open_test":
                raw = raw[raw["split"] == "test"]
            if key == "dec_open":
                raw = raw[raw["split"] == "dev (full)"]
        raw = raw[raw["dataset"].isin(datasets)].drop_duplicates(["model", "dataset"])
        # harrier-27B was added later as a > 4B reference row (bdc3b9c); the paper's 2026 group is the 15 encoders
        raw = raw[raw["model"] != "harrier-27b"]
        base = raw.groupby("model").agg(acc=("acc", "mean"), n_ds=("dataset", "nunique"))
        g = c.groupby(["model", "technique"])["gain_pts"].mean().reset_index()
        if pick is None:
            best = g.loc[g.groupby("model")["gain_pts"].idxmax()].set_index("model")
        else:   # the group's recommended correction for every model, whatever its sign
            best = g[g["technique"] == pick[key]].set_index("model")
            assert set(base.index) <= set(best.index), key
        for m, r in base.iterrows():
            gain, tech = float(best.loc[m, "gain_pts"]), best.loc[m, "technique"]
            if pick is None and gain < 0.05:   # no correction gains (or under 0.05 points): no cap
                gain, tech = 0.0, "none"
            rows.append({"group": key, "category": cat, "model": m, "name": names.get(m, m),
                         "base_acc": 100 * float(r["acc"]), "best_gain": gain, "best_technique": tech,
                         "n_datasets": int(r["n_ds"]),
                         "split": "test" if split.startswith("test") else "dev"})
    t = pd.DataFrame(rows)
    order = {k[0]: i for i, k in enumerate(F.COLS)}
    t["_g"] = t["group"].map(order)
    return t.sort_values(["_g", "base_acc"], ascending=[True, False]).drop(columns="_g").reset_index(drop=True)


def build_one(version, variant):
    datasets = INTENT4 if variant in ("all", "rec") else INTENT4[:3]
    t = table(datasets, PICK if variant == "rec" else None)
    rec = variant == "rec"
    x, xs, gap = 0.0, [], 0.9
    for i, r in t.iterrows():
        if i > 0 and r["group"] != t.loc[i - 1, "group"]:
            x += gap
        xs.append(x)
        x += 1.0
    t["x"] = xs

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    fig.subplots_adjust(left=0.085, right=0.995, top=0.88, bottom=0.42)
    for _, r in t.iterrows():
        col = CAT[r["category"]]
        ax.bar(r["x"], r["base_acc"], width=0.78, color=col, edgecolor="none", zorder=2)
        if r["best_gain"] > 0:
            ax.bar(r["x"], r["best_gain"], bottom=r["base_acc"], width=0.78, color=col, alpha=ALPHA,
                   edgecolor=col, lw=0.6, zorder=2)
        elif r["best_gain"] < 0:   # a loss: hatched white segment cut out of the top of the bar
            ax.bar(r["x"], -r["best_gain"], bottom=r["base_acc"] + r["best_gain"], width=0.78, color="white",
                   edgecolor=col, hatch="////", lw=0.6, zorder=3)
    # on top of each group: mean and range of the best-correction gains (one line each), plus the technique when
    # every model in the group shares it; otherwise the technique is written inside each bar
    # y axis 60-100 (Benjy, 2026-12-05); every model's raw accuracy is above 60. Label offsets scale with the range.
    YLO, YHI = 60.0, 108.4
    YS = (YHI - YLO) / 121.0
    SUM_Y = 100.2
    for g, tg in t.groupby("group", sort=False):
        gm, glo, ghi = tg["best_gain"].mean(), tg["best_gain"].min(), tg["best_gain"].max()
        lines = [f"{gm:+.1f} avg", f"{glo:+.1f} to {ghi:+.1f}".replace("+0.0", "0")]
        if tg["best_technique"].nunique() == 1:
            lines.append(SHORT[tg["best_technique"].iloc[0]])
        else:
            for _, r in tg.iterrows():
                ax.text(r["x"], YLO + 3.0 * YS, SHORT[r["best_technique"]], rotation=90, ha="center", va="bottom",
                        fontsize=FONT_MIN, style="italic", zorder=4,
                        color="white" if r["category"] == "Embedding (open)" else INK)
        xm = tg["x"].mean()
        ax.text(xm, SUM_Y + 5.4 * YS, lines[0], ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
        ax.text(xm, SUM_Y, lines[1], ha="center", va="bottom", fontsize=FONT_MIN, color=INK2)
        if len(lines) > 2:
            ax.text(xm, SUM_Y + 11.8 * YS, lines[2], ha="center", va="bottom", fontsize=FONT_MIN, color=INK2,
                    style="italic")
        # group header under the model names
        ax.annotate("", xy=(tg["x"].min() - 0.4, -0.62), xytext=(tg["x"].max() + 0.4, -0.62),
                    xycoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
        ax.text(tg["x"].mean(), -0.64, GROUP[g], transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=FONT_MIN, color=INK, fontweight="bold", linespacing=1.0)
    ax.set_xticks(t["x"])
    ax.set_xticklabels([n + ("*" if k < len(datasets) else "") for n, k in zip(t["name"], t["n_datasets"])],
                       rotation=90, fontsize=FONT_MIN, color=INK)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(t["x"].min() - 0.7, t["x"].max() + 0.7)
    assert t["base_acc"].min() > YLO, t["base_acc"].min()
    ax.set_ylim(YLO, YHI)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_ylabel("Accuracy (%), mean over datasets")
    for yv in (70, 80, 90):
        ax.axhline(yv, color="#ececec", lw=0.6, zorder=0)
    ax.spines["bottom"].set_visible(False)
    ds_txt = "CLINC150, BANKING77, HWU64, MASSIVE" if variant in ("all", "rec") else "CLINC150, BANKING77, HWU64 (no MASSIVE)"
    ax.set_title("Each model's raw accuracy, and what its group's recommended correction adds" if rec else
                 "Each model's raw accuracy, and what its best correction adds", loc="left", fontsize=8.6,
                 fontweight="bold", color=INK, pad=24)
    ax.text(0.0, 1.075, f"mean over {ds_txt} · full option set · test or dev as marked", transform=ax.transAxes,
            fontsize=FONT_MIN, color=INK2, va="bottom")
    ax.legend(handles=[Patch(facecolor="#7a7a7a", label="Base model: average accuracy"),
                       Patch(facecolor="#7a7a7a", alpha=ALPHA, edgecolor="#7a7a7a",
                             label="Base + recommended correction" if rec else "Base + best correction")]
              + ([Patch(facecolor="white", edgecolor="#7a7a7a", hatch="////", label="Loss")]
                 if (t["best_gain"] < 0).any() else []),
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, fontsize=FONT_MIN + 0.5,
              handlelength=1.4, borderaxespad=0.1, columnspacing=1.5)

    grp = t.groupby("group", sort=False).agg(n_models=("model", "size"), mean_base=("base_acc", "mean"),
                                             mean_gain=("best_gain", "mean"))
    values = {"variant": variant, "datasets": datasets,
              "per_model": t.drop(columns="x").round(3).to_dict(orient="records"),
              "per_group": grp.round(3).to_dict(orient="index"),
              "best_technique_counts": t["best_technique"].value_counts().to_dict()}
    alt = (f"Bar chart, one bar per model ({len(t)} models in five groups: open embedders 2025, test; open embedders "
           f"2026, dev; API embedders, test; open decision models up to 4B, dev; API decision models, dev). Each "
           f"solid bar is the model's raw accuracy averaged over {ds_txt}; a translucent cap of the same colour adds "
           f"the gain from {'its group' + chr(39) + 's recommended' if rec else 'that model' + chr(39) + 's best'} correction. Bars are coloured by model category. Embedders gain the "
           f"most from their best correction (about "
           f"{grp.loc[['emb_open_test', 'emb_open_dev', 'emb_api'], 'mean_gain'].min():.0f} to "
           f"{grp.loc[['emb_open_test', 'emb_open_dev', 'emb_api'], 'mean_gain'].max():.0f} points on average); API "
           f"decision models start highest and gain about {grp.loc['dec_api', 'mean_gain']:.1f} points.")
    save(fig, version, f"fig1_alt_bars_{variant}", values, alt)
    return t, grp


def build(version):
    style()
    for v in ("all", "nomassive", "rec"):   # main text: "rec" (16-page plan, 2026-12-05); was "all"
        t, grp = build_one(version, v)
        print(v, grp.round(2).to_string(), t["best_technique"].value_counts().to_dict(), sep="\n")


if __name__ == "__main__":
    build(version_arg())
