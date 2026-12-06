"""Figure 1 (v2+): what to use, per model category - a bubble verdict matrix.

One bubble per (technique, column): area ~ |mean gain over raw| at the full option set; colour = model category for a
gain, warm grey for a loss; filled = test split, ring = dev split. The column winner gets a thick ink ring, its mean in
bold and "k/N cells gain"; rows whose paired difference to the winner has a model-cluster bootstrap CI that includes 0
get a thin ink ring (tied). A column has no winner when the best mean's CI includes 0 or the mean is below 1 point.

Data: results/consolidated/all_results_long.csv (+ hub-options embed_dev/embed_all_methods.csv read directly while
the consolidated rebuild has not absorbed it; see common.load_long_merged). Rows with full_K == True.
The full dot-strip distribution behind each bubble is the appendix version (scripts/fig1_advice_v1.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from common import (CAT, FONT_MIN, GREY, INK, INK2, LOSS, cluster_boot, fmt_pts, load_long_merged, save, style,
                    version_arg)

ROWS = [  # (group, technique, label, exploratory?)
    ("ON ANY MODEL'S SCORES", "option_prior", "Option prior", False),
    ("ON ANY MODEL'S SCORES", "csls", "CSLS", False),
    ("ON ANY MODEL'S SCORES", "inverted_softmax", "Inverted softmax", False),
    ("ON ANY MODEL'S SCORES", "sinkhorn", "Sinkhorn", False),
    ("ON ANY MODEL'S SCORES", "knn_smooth", "kNN smoothing", True),
    ("ON ANY MODEL'S SCORES", "em_prior", "EM prior estimate", True),
    ("EMBEDDINGS ONLY", "centring", "Centring", False),
    ("EMBEDDINGS ONLY", "centring_inverted_softmax", "Centring + IS", False),
    ("WITH THE LABEL PRIOR", "raw+prior", "Raw + prior", True),
    ("WITH THE LABEL PRIOR", "inverted_softmax+prior", "Inverted softmax + prior", True),
    ("WITH THE LABEL PRIOR", "sinkhorn+prior", "Sinkhorn + prior", True),
    ("WITH THE LABEL PRIOR", "knn_smooth+prior", "kNN smoothing + prior", True),
]
EMB_ONLY = {"centring", "centring_inverted_softmax"}
# columns: key, category, header line 2, filter
COLS = [
    ("emb_open_test", "Embedding (open)", "test"),
    ("emb_open_dev", "Embedding (open)", "dev"),
    ("emb_api", "Embedding (API)", "test"),
    ("dec_open", "Decision model (open weights)", "dev"),
    ("dec_api", "Decision model (API)", "dev"),
]
SIZE_PER_PT = 34.0       # marker area (pt^2) per point of |gain|
CAP = 14.0               # |gain| above this is drawn at the cap size


def column_cells(d: pd.DataFrame, key: str) -> pd.DataFrame:
    f = d[d["full_K"] & (d["technique"] != "raw")]
    if key == "emb_open_test":
        c = f[(f["type"] == "Embedding (open)") & (f["split"] == "test")]
    elif key == "emb_open_dev":
        c = f[(f["type"] == "Embedding (open)") & f["is_dev"] & ~f["model"].str.contains("d256")]
        c = (c.assign(_pref=c["source"].str.contains("embed_all_methods"))
              .sort_values("_pref", ascending=False)
              .drop_duplicates(["model", "dataset", "technique"]).drop(columns="_pref"))
    elif key == "emb_api":
        c = f[f["type"] == "Embedding (API)"]
    elif key == "dec_open":
        c = f[(f["type"] == "Decision model (open weights)") & (f["split"] == "dev (full)")]
    else:
        c = f[f["type"] == "Decision model (API)"]
        # same population in every row: the model x dataset pairs scored with the full technique set
        keep = c[c["technique"] == "knn_smooth+prior"][["model", "dataset"]].drop_duplicates()
        c = c.merge(keep, on=["model", "dataset"])
    return c


def build(version: str):
    style()
    d = load_long_merged()
    ys, groups, y, prev = [], [], 0.0, None
    for g, *_ in ROWS:
        if prev is not None and g != prev:
            y += 0.55
        ys.append(y)
        groups.append(g)
        prev = g
        y += 1.0
    ys = np.array(ys)
    xs = np.arange(len(COLS)) * 1.0

    fig, ax = plt.subplots(figsize=(7.2, 5.3))
    fig.subplots_adjust(left=0.26, right=0.985, top=0.80, bottom=0.12)
    values = {}
    for xi, (key, cat, split) in zip(xs, COLS):
        col = CAT[cat]
        cells = column_cells(d, key)
        dev = split == "dev"
        stats = {}
        for g, t, lab, expl in ROWS:
            ct = cells[cells["technique"] == t]
            if ct.empty:
                continue
            m, lo, hi = cluster_boot(ct)
            stats[t] = {"mean": m, "lo": lo, "hi": hi, "n_cells": int(len(ct)),
                        "n_gain": int((ct["gain_pts"] > 0).sum()), "n_models": int(ct["model"].nunique()),
                        "n_datasets": int(ct["dataset"].nunique())}
        best = max(stats, key=lambda k: stats[k]["mean"])
        has_winner = stats[best]["lo"] > 0
        small = stats[best]["mean"] < 1.0
        ties = []
        if has_winner:
            wb = cells[cells["technique"] == best].groupby("model")["gain_pts"].mean()
            for t in stats:
                if t == best:
                    continue
                ot = cells[cells["technique"] == t].groupby("model")["gain_pts"].mean()
                common = wb.index.intersection(ot.index)
                diff = pd.DataFrame({"model": common, "gain_pts": (ot[common] - wb[common]).to_numpy()})
                _, dlo, dhi = cluster_boot(diff)
                stats[t]["diff_to_best"] = [float(ot[common].mean() - wb[common].mean()), dlo, dhi]
                if dhi >= 0 and stats[t]["mean"] >= 0.5:
                    ties.append(t)
        worst = min(stats, key=lambda k: stats[k]["mean"])
        for (g, t, lab, expl), yy in zip(ROWS, ys):
            if t not in stats:
                applicable = not (t in EMB_ONLY and cat.startswith("Decision"))
                if applicable:
                    ax.plot([xi - 0.06, xi + 0.06], [yy, yy], color="#c8c8c8", lw=1.0)
                continue
            m = stats[t]["mean"]
            a = SIZE_PER_PT * min(abs(m), CAP)
            if abs(m) < 0.5:
                ax.scatter([xi], [yy], s=6, color="#b0b0b0", zorder=3)
            else:
                c = col if m > 0 else LOSS
                ax.scatter([xi], [yy], s=a, facecolor="white" if dev else c, edgecolor=c,
                           lw=1.6 if dev else 0.0, zorder=3)
            if abs(m) > CAP:
                ax.text(xi, yy + 0.02, "◀" if m < 0 else "", fontsize=1)
            if has_winner and t == best:
                r = np.sqrt(a / np.pi) + 3.2
                ax.scatter([xi], [yy], s=np.pi * r ** 2, facecolor="none", edgecolor=INK, lw=1.8, zorder=4)
                ax.text(xi + 0.19, yy - 0.08, fmt_pts(m), fontsize=8.8, fontweight="bold", color=INK, va="center",
                        ha="left", zorder=5)
                ax.text(xi + 0.19, yy + 0.36, f"{stats[t]['n_gain']}/{stats[t]['n_cells']} gain", fontsize=FONT_MIN,
                        color=INK2, va="center", ha="left", zorder=5)
            elif t in ties:
                r = np.sqrt(a / np.pi) + 2.5
                ax.scatter([xi], [yy], s=np.pi * r ** 2, facecolor="none", edgecolor=INK, lw=0.7, zorder=4)
            if t == worst and m < -5:
                ax.text(xi + 0.19, yy, fmt_pts(m), fontsize=7.2, color=LOSS, va="center", ha="left",
                        fontweight="bold", zorder=5)
        # column header
        n_models = max(v["n_models"] for v in stats.values())
        n_ds = max(v["n_datasets"] for v in stats.values())
        ax.text(xi, -1.15, f"{n_models} models · {n_ds} sets\n{split} split",
                ha="center", va="bottom", fontsize=FONT_MIN, color=INK2, linespacing=1.1)
        # verdict under the column
        note = ""
        if has_winner:
            lab_best = [r[2] for r in ROWS if r[1] == best][0]
            verdict = lab_best.replace(" + ", " +\n", 1).replace("Inverted softmax", "Inv. softmax")
            if lab_best == "kNN smoothing":
                verdict = "kNN\nsmoothing"
            if not best.endswith("+prior"):
                note = "if traffic is even"      # balancing corrections reverse under skew (Fig. 3)
            elif small:
                note = "small gain"
            elif ties:
                note = "or a ringed tie"
        else:
            verdict = "no reliable\ngain"
        ax.text(xi, ys.max() + 0.95, verdict, ha="center", va="top", fontsize=7.4, fontweight="bold",
                color=col if has_winner else INK2, linespacing=1.05)
        if note:
            ax.text(xi, ys.max() + 2.0, note, ha="center", va="top", fontsize=FONT_MIN, color=INK2,
                    style="italic")
        values[key] = {"category": cat, "split": split, "best": best, "has_winner": bool(has_winner),
                       "small": bool(small), "ties": ties, "worst": worst, "verdict": verdict.replace("\n", " "),
                       "note": note, "stats": stats}

    # header chips (open embedders span two columns)
    def chip(x0, x1, text, color):
        ax.add_patch(FancyBboxPatch((x0 - 0.45, -3.4), (x1 - x0) + 0.9, 1.15,
                                    boxstyle="round,pad=0,rounding_size=0.12", facecolor=color, edgecolor="none",
                                    clip_on=False, zorder=5))
        ax.text((x0 + x1) / 2, -2.82, text, ha="center", va="center", color="white", fontsize=7.3,
                fontweight="bold", linespacing=1.0, zorder=6)
    chip(xs[0], xs[1], "Open embedders", CAT["Embedding (open)"])
    chip(xs[2], xs[2], "API\nembedders", CAT["Embedding (API)"])
    chip(xs[3], xs[3], "Open decision\nmodels ≤ 4B", CAT["Decision model (open weights)"])
    chip(xs[4], xs[4], "API decision\nmodels", CAT["Decision model (API)"])

    # rows
    ax.set_yticks(ys)
    ax.set_yticklabels([lab + ("†" if expl else "") for _, _, lab, expl in ROWS], fontsize=7.4, color=INK)
    ax.tick_params(axis="y", length=0, pad=4)
    for g in dict.fromkeys(groups):
        y0 = ys[groups.index(g)]
        ax.text(-0.02, y0 - 0.62, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=FONT_MIN, color=INK2, fontweight="bold")
        if groups.index(g) > 0:
            ax.axhline(y0 - 0.78, color="#e7e7e7", lw=0.8, zorder=0)
    ax.text(-0.02, ys.max() + 1.25, "USE", transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=7.4, color=INK, fontweight="bold")
    ax.set_xticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(-0.55, xs.max() + 0.72)
    ax.set_ylim(ys.max() + 1.9, -3.45)

    # legend row (size key + encodings)
    ly = ys.max() + 3.05
    lx = -0.45
    for v, dx in [(1, 0.0), (5, 0.32), (10, 0.72)]:
        ax.scatter([lx + dx], [ly], s=SIZE_PER_PT * v, facecolor="#9a9a9a", edgecolor="none", clip_on=False)
        ax.text(lx + dx + 0.07 + 0.012 * v, ly, f"{v}", fontsize=FONT_MIN, color=INK2, va="center", clip_on=False)
    ax.text(lx + 1.05, ly, "points  ·  colour = gain, ", fontsize=FONT_MIN, color=INK2, va="center")
    ax.scatter([lx + 2.32], [ly], s=60, color=LOSS, clip_on=False)
    ax.text(lx + 2.42, ly, "loss  ·  filled = test, ", fontsize=FONT_MIN, color=INK2, va="center")
    ax.scatter([lx + 3.52], [ly], s=60, facecolor="white", edgecolor=INK2, lw=1.4, clip_on=False)
    ax.text(lx + 3.62, ly, "dev  ·  – not run  ·  † exploratory", fontsize=FONT_MIN, color=INK2,
            va="center")

    alt = ("Bubble matrix: five columns (open embedders on the test split, 2026 open embedders on the dev split, API "
           "embedders, open decision models up to 4B, API decision models) and twelve corrections in three groups. "
           "Bubble area is the mean accuracy gain; coloured bubbles are gains, warm grey bubbles are losses, rings are "
           "dev-split results. Winners are ringed with their mean: kNN smoothing for embedders on the test split, "
           "Sinkhorn with the label prior for 2026 open embedders, a prior-aware correction for open decision "
           "models; API decision models show no reliable gain, and EM prior estimation and Sinkhorn lose there.")
    save(fig, version, "fig1_advice", values, alt)


if __name__ == "__main__":
    build(version_arg())
