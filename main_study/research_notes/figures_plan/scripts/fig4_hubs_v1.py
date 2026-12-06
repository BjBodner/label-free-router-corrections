"""Figure 4 draft: hubs are real, and the obvious safety nets do not catch them.

(a) Excess of the busiest option's pick ratio over the symmetric-confusion null (E-null), by K.
    Source: results/review_v1/null/null_rows.csv (raw cosine, test, 5 open encoders; per-subset rows).
(b) Hub share of the errors that survive confidence-based abstention (An3), hubs chosen on validation picks.
    Source: results/review_v1/an3/an3.csv, hubs_from == 'val' (20 open encoder x dataset cells, K_max, test).
(c) Share of CLINC150 out-of-scope queries absorbed by the 10 busiest options (chosen on validation), Wilson CI.
    Source: results/review_v1/h5/h5.csv; reference = 10/150 (uniform share).
All three are exploratory (post hoc, review_v1), test split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (CAT, GREY, INK, INK2, AXIS, REV1, save, style, version_arg)

OPEN = CAT["Embedding (open)"]
API = CAT["Embedding (API)"]
API_ENC = {"openai-large", "openai-small", "gemini"}
NAMES = {"bge-small": "BGE-small", "bge-large": "BGE-large", "e5-large": "E5-large", "gte-large": "GTE-large",
         "modernbert": "ModernBERT", "openai-large": "OpenAI 3-large", "openai-small": "OpenAI 3-small",
         "gemini": "Gemini"}


def build(version: str):
    style()
    fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(7.2, 2.7),
                                        gridspec_kw={"width_ratios": [1.05, 0.9, 1.05], "wspace": 0.55})
    values = {}

    # (a)
    n = pd.read_csv(REV1 / "null" / "null_rows.csv")
    kpos = {8: 1, 16: 2, 32: 3, 64: 4}
    n["kp"] = [kpos.get(k, 5) for k in n["K"]]          # 5 = full set (77 or 150); K = 75 on CLINC150 dropped
    n = n[~((n["dataset"] == "clinc150") & (n["K"] == 75))]
    enc = n.groupby(["dataset", "encoder", "kp"])["excess"].mean().reset_index()
    vals = {}
    for ds, name, ls in [("clinc150", "CLINC150", "-"), ("banking77", "BANKING77", "--")]:
        e = enc[enc["dataset"] == ds]
        for _, g in e.groupby("encoder"):
            axa.plot(g["kp"], g["excess"], color=OPEN, lw=0.6, alpha=0.35, ls=ls)
        m = e.groupby("kp")["excess"].mean()
        axa.plot(m.index, m.values, color=OPEN, lw=2.0, ls=ls, marker="o", ms=3.5, mec="white", mew=0.6)
        axa.text(5.15, m.iloc[-1], name, fontsize=6.6, color=OPEN, va="center", fontweight="bold")
        vals[ds] = {"mean_excess_by_kpos": m.round(3).to_dict(),
                    "encoder_range_full": [float(e[e.kp == 5].excess.min()), float(e[e.kp == 5].excess.max())]}
    values["a"] = vals
    axa.axhline(1, color=AXIS, lw=0.9)
    axa.text(1.0, 1.008, "symmetric confusion only", fontsize=6.2, color=INK2, va="bottom")
    axa.set_xticks([1, 2, 3, 4, 5])
    axa.set_xticklabels(["8", "16", "32", "64", "full"])
    axa.set_xlim(0.8, 6.6)
    axa.spines["bottom"].set_bounds(1, 5)
    axa.set_ylim(0.95, 1.85)
    axa.set_xlabel("Number of options K")
    axa.set_ylabel("Busiest option's picks ÷ null")
    axa.set_title("(a) Beyond chance", loc="left", fontweight="bold", color=INK)

    # (b)
    a = pd.read_csv(REV1 / "an3" / "an3.csv")
    a = a[a["hubs_from"] == "val"]
    cols = ["hub_share_all_errors", "hub_share_retained_errors_cov90", "hub_share_retained_errors_cov80"]
    xs = [0, 1, 2]
    for _, r in a.iterrows():
        axb.plot(xs, 100 * r[cols].to_numpy(float), color=OPEN, lw=0.6, alpha=0.35)
    m = 100 * a[cols].mean()
    axb.plot(xs, m.values, color=OPEN, lw=2.2, marker="o", ms=4, mec="white", mew=0.6)
    for x, v in zip(xs, m.values):
        axb.text(x, v + 2.2, f"{v:.0f}%", ha="center", fontsize=7, color=INK, fontweight="bold")
    axb.set_xticks(xs)
    axb.set_xticklabels(["all\nanswers", "keep\n90%", "keep\n80%"])
    axb.set_xlim(-0.3, 2.3)
    axb.set_ylabel("Hub share of errors (%)")
    axb.set_title("(b) Survive abstention", loc="left", fontweight="bold", color=INK)
    values["b"] = {"mean_share_pct": m.round(2).to_dict(), "n_cells": int(len(a)),
                   "n_cells_share_falls_at_80": int((a[cols[2]] < a[cols[0]]).sum())}

    # (c)
    h = pd.read_csv(REV1 / "h5" / "h5.csv")
    h["api"] = h["encoder"].isin(API_ENC)
    h = h.sort_values(["api", "absorbed"], ascending=[True, True]).reset_index(drop=True)
    ref = 100 * 10 / 150
    for i, r in h.iterrows():
        c = API if r["api"] else OPEN
        axc.plot([100 * r["lo"], 100 * r["hi"]], [i, i], color=c, lw=1.4)
        axc.scatter([100 * r["absorbed"]], [i], s=22, color=c, edgecolor="white", lw=0.6, zorder=3)
    axc.axvline(ref, color=INK2, lw=0.9, ls=(0, (2, 2)))
    axc.text(ref + 0.3, -0.85, "uniform share (10/150)", fontsize=6.2, color=INK2, ha="left", va="bottom",
             linespacing=1.0)
    axc.set_yticks(range(len(h)))
    axc.set_yticklabels([NAMES[e] for e in h["encoder"]], fontsize=6.6)
    for lab, api in zip(axc.get_yticklabels(), h["api"]):
        lab.set_color(API if api else OPEN)
    axc.tick_params(axis="y", length=0)
    axc.spines["left"].set_visible(False)
    axc.set_xlim(4, 17); axc.set_ylim(-1.0, len(h) - 0.5)
    axc.set_xlabel("Out-of-scope queries absorbed (%)")
    axc.set_title("(c) Absorb off-topic queries", loc="left", fontweight="bold", color=INK)
    values["c"] = {"reference_pct": ref, "absorbed_pct": dict(zip(h["encoder"], (100 * h["absorbed"]).round(2))),
                   "n_lower_bound_above_ref": int((100 * h["lo"] > ref).sum())}
    fig.text(0.0, -0.08, "Raw cosine · test split · post hoc (exploratory) · thin lines: one encoder "
             "(a) or encoder × dataset (b)", fontsize=6.4, color=INK2)
    alt = ("Three panels. (a) Line chart: the busiest option's pick ratio divided by a symmetric-confusion null "
           "rises from about 1.05 at 8 options to about 1.4 at the full set on CLINC150 and BANKING77. (b) Slope "
           "chart: the share of errors that land on hub options rises from about 33% of all errors to about 37% "
           "of the errors kept after abstaining on the least confident 20%. (c) Dot plot with confidence "
           "intervals: the 10 busiest options absorb about 8 to 14% of CLINC150 out-of-scope queries for eight "
           "encoders, against a uniform share of 6.7%.")
    save(fig, version, "fig4_hubs", values, alt)


if __name__ == "__main__":
    build(version_arg())
