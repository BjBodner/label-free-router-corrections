"""Figure 1 draft: what to use, per model category (advice matrix of dot strips).

Data: results/consolidated/all_results_long.csv, rows with full_K == True (each dataset's full option set).
One dot per model x dataset cell (gain_pts over raw). Filled = test split, hollow = dev split.
Mean marker: mean over the category's cells (for open embedders: test cells only; the hollow
2026 dev cells are shown for context, not averaged).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from common import (CAT, CAT_ORDER, CAT_SHORT, GRID, INK, INK2, AXIS, LOSS_TINT, fmt_pts,
                    load_long, save, style, version_arg)
import matplotlib.pyplot as plt

ROWS = [  # (group, technique, label)
    ("Works on any model's scores", "option_prior", "Option prior"),
    ("Works on any model's scores", "csls", "CSLS"),
    ("Works on any model's scores", "inverted_softmax", "Inverted softmax"),
    ("Works on any model's scores", "sinkhorn", "Sinkhorn"),
    ("Works on any model's scores", "knn_smooth", "kNN smoothing"),
    ("Works on any model's scores", "em_prior", "EM prior estimate"),
    ("Needs embeddings", "centring", "Centring"),
    ("Needs embeddings", "centring_inverted_softmax", "Centring + IS"),
    ("Needs the label prior", "raw+prior", "Raw + prior"),
    ("Needs the label prior", "sinkhorn+prior", "Sinkhorn + prior"),
    ("Needs the label prior", "knn_smooth+prior", "kNN smoothing + prior"),
]
XMIN, XMAX = -15.0, 17.0


def build(version: str):
    style()
    d = load_long()
    d = d[d["full_K"] & (d["technique"] != "raw")].copy()
    # open decision models: the 4 models scored on full dev of 6 datasets; Kev-9B v2 is a CLINC150 sample only
    d = d[~((d["type"] == "Decision model (open weights)") & (d["split"] == "dev"))]

    # y positions with a gap between groups
    ys, groups, y = [], [], 0.0
    prev = None
    for g, t, lab in ROWS:
        if prev is not None and g != prev:
            y += 0.7
        ys.append(y)
        groups.append(g)
        prev = g
        y += 1.0
    ys = np.array(ys)

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 5.0), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    fig.subplots_adjust(top=0.78)
    values = {}
    rng = np.random.default_rng(7)
    for ax, cat in zip(axes, CAT_ORDER):
        col = CAT[cat]
        sub = d[d["type"] == cat]
        is_dev_cat = bool(sub["is_dev"].all())
        mean_src = sub if is_dev_cat else sub[~sub["is_dev"]]
        means = {}
        for (g, t, lab), yy in zip(ROWS, ys):
            cells = sub[sub["technique"] == t]
            if cells.empty:
                ax.text(0.5, yy, "n/a", transform=ax.get_yaxis_transform(), ha="center",
                        va="center", color="#b5b5b5", fontsize=7)
                continue
            m = float(mean_src[mean_src["technique"] == t]["gain_pts"].mean())
            means[t] = {"mean": m, "n_cells": int(len(cells)),
                        "n_cells_in_mean": int((mean_src["technique"] == t).sum()),
                        "share_gaining": float((mean_src[mean_src["technique"] == t]["gain_pts"] > 0).mean()),
                        "min": float(cells["gain_pts"].min()), "max": float(cells["gain_pts"].max())}
        best_t = max(means, key=lambda k: means[k]["mean"])
        # light band on the best row
        by = ys[[r[1] for r in ROWS].index(best_t)]
        ax.axhspan(by - 0.48, by + 0.48, color=col, alpha=0.13, lw=0, zorder=0)
        ax.axvspan(XMIN, 0, color=LOSS_TINT, lw=0, zorder=-1)
        ax.axvline(0, color=AXIS, lw=0.9, zorder=1)
        for (g, t, lab), yy in zip(ROWS, ys):
            cells = sub[sub["technique"] == t]
            if cells.empty:
                continue
            v = cells["gain_pts"].to_numpy()
            dev = cells["is_dev"].to_numpy()
            jit = rng.uniform(-0.27, 0.27, len(v))
            vc = np.clip(v, XMIN + 0.5, XMAX - 0.3)
            clipped = v < XMIN + 0.5
            for filled in (False, True):
                sel = (~dev if filled else dev) & ~clipped
                ax.scatter(vc[sel], yy + jit[sel], s=9, marker="o", lw=0.7,
                           facecolor=col if filled else "white", edgecolor=col,
                           alpha=0.75 if filled else 0.9, zorder=3)
            if clipped.any():
                ax.scatter(np.full(clipped.sum(), XMIN + 0.5), yy + jit[clipped], s=12, marker="<",
                           facecolor="white" if dev[clipped].all() else col, edgecolor=col, lw=0.7, zorder=3)
            m = means[t]["mean"]
            mx = max(m, XMIN + 0.5)
            ax.plot([mx, mx], [yy - 0.36, yy + 0.36], color=INK, lw=2.0, solid_capstyle="round", zorder=4)
            if m < XMIN:
                ax.text(XMIN + 1.6, yy + 0.02, f"mean {fmt_pts(m)}", fontsize=6.3, color=INK,
                        va="center", ha="left", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
            if t == best_t:
                ax.text(m + 0.9, yy - 0.02, fmt_pts(m), fontsize=8, fontweight="bold", color=INK,
                        va="center", ha="left", zorder=5)
                if not t.endswith("+prior"):
                    # balancing corrections assume near-even traffic; they reverse under skew (Fig. 3)
                    ax.text(XMIN + 0.6, yy + 0.33, "even traffic only (Fig. 3)", fontsize=5.6, color=INK2,
                            style="italic", va="center", ha="left", zorder=5)
        ax.set_xlim(XMIN, XMAX)
        ax.set_xticks([-10, 0, 10])
        ax.set_xticklabels(["−10", "0", "+10"])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        # header chip
        n_models = sub[~sub["is_dev"]]["model"].nunique() if not is_dev_cat else sub["model"].nunique()
        n_ds = mean_src["dataset"].nunique()
        split = "dev split" if is_dev_cat else "test split"
        ax.add_patch(FancyBboxPatch((0.02, 1.115), 0.96, 0.105, boxstyle="round,pad=0.0,rounding_size=0.02",
                                    transform=ax.transAxes, facecolor=col, edgecolor="none", clip_on=False))
        ax.text(0.5, 1.1675, CAT_SHORT[cat].replace(" ", "\n", 1), transform=ax.transAxes, ha="center",
                va="center", color="white", fontsize=7.6, fontweight="bold", linespacing=1.05)
        extra = ""
        if cat == "Embedding (open)":
            n_new = sub[sub["is_dev"]]["model"].nunique()
            extra = f"\n+{n_new} 2026 models (dev)"
        ax.text(0.5, 1.10, f"{n_models} models · {n_ds} datasets\n{split}{extra}",
                transform=ax.transAxes, ha="center", va="top", color=INK2, fontsize=6.3, linespacing=1.15)
        values[cat] = {"best": best_t, "means": means, "n_models": int(n_models), "n_datasets": int(n_ds),
                       "split": split}

    ax0 = axes[0]
    ax0.set_yticks(ys)
    ax0.set_yticklabels([r[2] for r in ROWS], fontsize=7.6, color=INK)
    ax0.set_ylim(ys.max() + 0.7, -0.75)
    # group labels
    seen = {}
    for g, yy in zip(groups, ys):
        seen.setdefault(g, yy)
    for g, y0 in seen.items():
        ax0.text(-0.78, y0 - 0.62, g.upper(), transform=ax0.get_yaxis_transform(), ha="left",
                 va="center", fontsize=6.0, color=INK2, fontweight="bold")
    fig.supxlabel("Accuracy gain over the uncorrected model (points, full option set)", fontsize=8,
                  color=INK2, y=0.0)
    alt = ("Four side-by-side dot-strip panels, one per model category: open embedders, API embedders, "
           "open decision models and API decision models. Rows are eleven training-free corrections in three "
           "groups. Each dot is one model and dataset; a black tick marks the mean; the best row in each panel "
           "is shaded. kNN smoothing is best for both embedder panels, kNN smoothing with the label prior is "
           "best for open decision models, and on API decision models every mean is near zero or negative, "
           "with EM prior estimation and Sinkhorn far below zero.")
    save(fig, version, "fig1_advice", values, alt)


if __name__ == "__main__":
    build(version_arg())
