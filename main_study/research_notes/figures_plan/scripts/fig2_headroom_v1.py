"""Figure 2 draft: headroom sets how much a correction can recover.

(a) Gain of the best pre-registered correction vs number of options K (test split; the H1 quantity,
    best of the 7 frozen corrections per model x dataset x K; decision APIs: best of the 4 score-only ones).
    Source: results/consolidated/all_results_long.csv, split == 'test'.
(b) Gain of kNN smoothing (with the label prior for decision models) vs raw error at the full option set,
    one point per model x dataset, all four categories. Filled = test, hollow = dev.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (CAT, CAT_ORDER, CAT_SHORT, GRID, INK, INK2, AXIS, fmt_pts, load_long, save, style,
                    version_arg)

PREREG7 = ["centring", "whitening", "csls", "inverted_softmax", "centring_inverted_softmax", "sinkhorn",
           "option_prior"]
SCORE4 = ["csls", "inverted_softmax", "sinkhorn", "option_prior"]


def kbucket(k: int, is_full: bool) -> float:
    """1, 2, 3 = K of 8, 16, 32; 4 = each dataset's full option set (60-150). K = 64 below the full set is dropped
    so that every bucket holds the same four datasets."""
    if is_full:
        return 4
    return {8: 1, 16: 2, 32: 3}.get(k, np.nan)


def build(version: str):
    style()
    d = load_long()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1.15],
                                                                          "wspace": 0.32})
    values = {"a": {}, "b": {}}

    # ---------- (a) ----------
    t = d[d["split"] == "test"].copy()
    kmax = t.groupby(["type", "dataset"])["K"].transform("max")
    t["kb"] = [kbucket(k, k == km) for k, km in zip(t["K"], kmax)]
    t = t.dropna(subset=["kb"])
    # decision APIs were swept on CLINC150 (8, 32, 150) and MASSIVE (8, 60): keep the two buckets both datasets share
    t = t[~((t["type"] == "Decision model (API)") & ~t["kb"].isin([1, 4]))]
    for cat in ["Embedding (open)", "Embedding (API)", "Decision model (API)"]:
        techs = PREREG7 if cat.startswith("Embedding") else SCORE4
        s = t[(t["type"] == cat) & t["technique"].isin(techs)]
        best = s.groupby(["model", "dataset", "kb"])["gain_pts"].max().reset_index()
        per_model = best.groupby(["model", "kb"])["gain_pts"].mean().unstack()
        col = CAT[cat]
        for _, row in per_model.iterrows():
            r = row.dropna()
            axa.plot(r.index, r.values, color=col, lw=0.7, alpha=0.45, zorder=2)
        m = best.groupby("kb")["gain_pts"].mean()
        axa.plot(m.index, m.values, color=col, lw=2.2, marker="o", ms=4.5,
                 mfc=col, mec="white", mew=0.8, zorder=3)
        values["a"][cat] = {"mean_by_bucket": m.round(3).to_dict(),
                            "n_models": int(per_model.shape[0]),
                            "datasets": sorted(best["dataset"].unique().tolist())}
        lab = CAT_SHORT[cat]
        x_end = m.index.max()
        axa.text(x_end + 0.12, m.iloc[-1], lab.replace(" ", "\n", 1), color=col, fontsize=7,
                 va="center", ha="left", fontweight="bold", linespacing=1.0)
    axa.axhline(0, color=AXIS, lw=0.9, zorder=1)
    axa.set_xticks([1, 2, 3, 4])
    axa.set_xticklabels(["8", "16", "32", "full set\n(60–150)"])
    axa.set_xlim(0.8, 5.25)
    axa.set_xlabel("Number of options K")
    axa.set_ylabel("Gain of the best correction (points)")
    axa.spines["bottom"].set_bounds(1, 4)
    axa.set_title("(a) More options, more to recover", loc="left", fontweight="bold", color=INK)
    axa.text(0.02, 0.97, "test split · pre-registered (H1)", transform=axa.transAxes,
             fontsize=6.5, color=INK2, va="top")

    # ---------- (b) ----------
    f = d[d["full_K"]].copy()
    f = f[~((f["type"] == "Decision model (open weights)") & (f["split"] == "dev"))]
    raw = f[f["technique"] == "raw"].set_index(["model", "dataset", "split"])["acc"]
    lim = 0
    for cat in CAT_ORDER:
        tech = "knn_smooth" if cat.startswith("Embedding") else "knn_smooth+prior"
        s = f[(f["type"] == cat) & (f["technique"] == tech)].copy()
        s["raw_err"] = [100 * (1 - raw.get((m, ds, sp), np.nan)) for m, ds, sp in
                        zip(s["model"], s["dataset"], s["split"])]
        s = s.dropna(subset=["raw_err"])
        col = CAT[cat]
        for dev in (False, True):
            q = s[s["is_dev"] == dev]
            axb.scatter(q["raw_err"], q["gain_pts"], s=18, lw=0.9, edgecolor=col,
                        facecolor="white" if dev else col, alpha=0.9, zorder=3)
        values["b"][cat] = {"technique": tech, "n_points": int(len(s)),
                            "spearman_rawerr_gain": float(s[["raw_err", "gain_pts"]].corr("spearman").iloc[0, 1]),
                            "mean_gain": float(s["gain_pts"].mean()),
                            "raw_err_range": [float(s["raw_err"].min()), float(s["raw_err"].max())]}
        lim = max(lim, s["raw_err"].max())
    xs = np.linspace(0, 85, 10)
    axb.axhline(0, color=AXIS, lw=0.9, zorder=1)
    axb.set_xlim(0, 85)
    axb.set_ylim(-4, 18)
    axb.set_xlabel("Raw error of the model (points)")
    axb.set_ylabel("Gain of kNN smoothing (points)")
    axb.set_title("(b) Gain tracks headroom in every category", loc="left", fontweight="bold", color=INK)
    # direct labels near each cloud
    for cat in CAT_ORDER:
        v = values["b"][cat]
    lab_pos = {"Embedding (open)": (8, 13.5), "Embedding (API)": (1, 8.2),
               "Decision model (open weights)": (44, 17.2), "Decision model (API)": (50, -1.9)}
    for cat, (x, y) in lab_pos.items():
        axb.text(x, y, CAT_SHORT[cat], color=CAT[cat], fontsize=7, fontweight="bold")
    axb.scatter([60], [3.0], s=18, facecolor=INK2, edgecolor=INK2, lw=0.9)
    axb.text(62, 3.0, "test split", va="center", fontsize=6.5, color=INK2)
    axb.scatter([60], [1.4], s=18, facecolor="white", edgecolor=INK2, lw=0.9)
    axb.text(62, 1.4, "dev split", va="center", fontsize=6.5, color=INK2)
    axb.text(84, 6.2, "decision models:\nkNN smoothing + prior", ha="right", va="bottom", fontsize=6.3,
             color=INK2, linespacing=1.0)
    axb.set_yticks([0, 5, 10, 15])
    axb.set_ylim(-4, 18.5)
    alt = ("Two panels. Left: line chart of the best correction's accuracy gain against the number of options "
           "(8 to 150, test split). Open embedders rise from about 2 to about 6 points; API embedders rise "
           "less; API decision models stay near or below zero. Right: scatter of the gain of kNN smoothing "
           "against the model's raw error, one point per model and dataset, coloured by model category; points "
           "with more raw error gain more, and API decision models cluster near zero gain.")
    save(fig, version, "fig2_headroom", values, alt)


if __name__ == "__main__":
    build(version_arg())
