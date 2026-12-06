"""Figure 3 draft: under skewed traffic, classic hub reductions lose; only prior-aware Sinkhorn gains.

Source: results/review_v1/skew/skew.csv (E3 design, post hoc / exploratory; test split of CLINC150 and BANKING77
resampled to Zipf exponent s; 5 open encoders x 3 seeds). Gain = method accuracy - raw accuracy on the same
dataset x encoder x s x seed, in points; line = mean over encoders and seeds; band = encoder range (of seed means).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (GREEN, GREY, INK, INK2, AXIS, LOSS_TINT, REV1, fmt_pts, save, spread, style, version_arg)

CLASSIC = {"inverted_softmax": "Inverted softmax", "centring_inverted_softmax": "Centring + IS",
           "x_dis": "DIS", "x_mutual_proximity": "Mutual proximity", "x_nicdm": "NICDM",
           "x_knn_smooth": "kNN smoothing"}
PRIOR = {"sinkhorn+oracle": "Sinkhorn + true prior", "sinkhorn+est": "Sinkhorn + estimated prior"}
DS = {"clinc150": "CLINC150", "banking77": "BANKING77"}


def build(version: str):
    style()
    s = pd.read_csv(REV1 / "skew" / "skew.csv")
    raw = s[s["method"] == "raw"].set_index(["dataset", "encoder", "s", "seed"])["accuracy"]
    s = s[s["method"] != "raw"].copy()
    s["gain"] = 100 * (s["accuracy"].to_numpy() -
                       raw.reindex(pd.MultiIndex.from_frame(s[["dataset", "encoder", "s", "seed"]])).to_numpy())
    enc = s.groupby(["dataset", "method", "s", "encoder"])["gain"].mean().reset_index()
    agg = enc.groupby(["dataset", "method", "s"])["gain"].agg(["mean", "min", "max"]).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.1})
    values = {}
    for ax, (ds, dname) in zip(axes, DS.items()):
        a = agg[agg["dataset"] == ds]
        ax.axhspan(-60, 0, color=LOSS_TINT, lw=0, zorder=0)
        ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
        vals = {}
        for m, lab in CLASSIC.items():
            q = a[a["method"] == m].sort_values("s")
            is_knn = m == "x_knn_smooth"
            ax.plot(q["s"], q["mean"], color=INK if is_knn else GREY, lw=1.6 if is_knn else 0.9,
                    ls="--" if is_knn else "-", zorder=3 if is_knn else 2,
                    marker="o" if is_knn else None, ms=3)
            vals[m] = q.set_index("s")["mean"].round(3).to_dict()
        for m, lab in PRIOR.items():
            q = a[a["method"] == m].sort_values("s")
            oracle = m == "sinkhorn+oracle"
            ax.fill_between(q["s"], q["min"], q["max"], color=GREEN, alpha=0.15 if oracle else 0.0, lw=0)
            ax.plot(q["s"], q["mean"], color=GREEN, lw=2.4 if oracle else 1.5, ls="-" if oracle else ":",
                    marker="o", ms=4 if oracle else 3, mec="white", mew=0.6, zorder=4)
            vals[m] = q.set_index("s")["mean"].round(3).to_dict()
        values[ds] = vals
        ax.set_title(dname, loc="left", fontweight="bold", color=INK)
        ax.set_xticks([0, 0.5, 1.0, 1.5])
        ax.set_xticklabels(["0\neven", "0.5", "1.0", "1.5\nskewed"])
        ax.set_xlim(-0.05, 2.2)
        ax.spines["bottom"].set_bounds(0, 1.5)
        # direct labels at the right end
        end = a[a["s"] == 1.5].set_index("method")["mean"]
        labs = [("sinkhorn+oracle", "Sinkhorn +\ntrue prior", GREEN, "bold"),
                ("sinkhorn+est", "Sinkhorn +\nestimated prior", GREEN, "normal"),
                ("x_knn_smooth", "kNN\nsmoothing", INK, "normal")]
        ly = spread([end[m] for m, *_ in labs], 7.5)
        for (m, txt, c, w), yl in zip(labs, ly):
            ax.plot([1.52, 1.56], [end[m], yl], color=c, lw=0.6)
            ax.text(1.58, yl, txt, color=c, fontsize=6.6, fontweight=w, va="center", linespacing=1.0)
        if ds == "clinc150":
            ax.text(0.06, -42, "grey: 5 other hub reductions",
                    color=GREY, fontsize=6.4, va="center", linespacing=1.1)
    axes[0].set_ylabel("Gain over raw cosine (points)")
    axes[0].set_ylim(-47, 20)
    axes[0].text(0.02, 0.97, "test queries resampled · 5 open encoders · exploratory",
                 transform=axes[0].transAxes, fontsize=6.4, color=INK2, va="top")
    fig.supxlabel("Traffic skew (Zipf exponent s of the option frequencies)", fontsize=8, color=INK2, y=-0.06)
    alt = ("Two line charts, CLINC150 and BANKING77, of accuracy gain over raw cosine against traffic skew "
           "(Zipf exponent 0 to 1.5). Six classic hub reductions, including kNN smoothing, start slightly above "
           "zero on even traffic and fall to losses of roughly 12 to 44 points at s = 1.5. Sinkhorn given the "
           "true traffic prior stays above zero and rises; Sinkhorn with an estimated prior stays slightly "
           "above zero.")
    save(fig, version, "fig3_skew", values, alt)


if __name__ == "__main__":
    build(version_arg())
