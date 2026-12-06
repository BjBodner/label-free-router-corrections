"""Figure 2 (v2+): headroom sets how much a correction can recover.

(a) Gain of the best pre-registered correction vs number of options K, test split (H1 quantity: best of the 7 frozen
    corrections per model x dataset x K, chosen on test; E-held V1 = chosen on validation is in the values JSON).
    API decision models (H9 arm): best of the 4 score-only corrections, swept only at K = 8 and the full set on CLINC150
    and MASSIVE, drawn as unconnected points.
(b) Gain of kNN smoothing (decision models: kNN smoothing + label prior) vs raw error at the full option set, one
    point per model x dataset, faceted embedders | decision models. Rays mark 10%, 25% and 50% of raw errors fixed.
Sources: results/consolidated/all_results_long.csv (+ embed_dev rows via common.load_long_merged);
results/review_v1/held/choices.csv (V1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (AXIS, CAT, CAT_SHORT, FONT_MIN, INK, INK2, LOSS_TINT, REV1, badge, load_long_merged, save,
                    signed_ticks, style, version_arg)

PREREG7 = ["centring", "whitening", "csls", "inverted_softmax", "centring_inverted_softmax", "sinkhorn",
           "option_prior"]
SCORE4 = ["csls", "inverted_softmax", "sinkhorn", "option_prior"]


def kbucket(k, is_full):
    if is_full:
        return 4
    return {8: 1, 16: 2, 32: 3}.get(k, np.nan)


def spearman_ci(x, y, b=2000, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    r = pd.Series(x).corr(pd.Series(y), method="spearman")
    bs = []
    for _ in range(b):
        i = rng.integers(0, len(x), len(x))
        bs.append(pd.Series(x[i]).corr(pd.Series(y[i]), method="spearman"))
    return float(r), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def build(version: str):
    style()
    d = load_long_merged()
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.8, 0.8], wspace=0.5)
    axa = fig.add_subplot(gs[0])
    axb1 = fig.add_subplot(gs[1])
    axb2 = fig.add_subplot(gs[2], sharey=axb1)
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
            for x, v in m.items():
                axa.plot([x - 0.12, x + 0.12], [v, v], color=col, lw=0)  # no connecting line: two K values only
        else:
            for _, row in per_model.iterrows():
                r = row.dropna()
                axa.plot(r.index, r.values, color=col, lw=0.7, alpha=0.4, zorder=2)
            axa.plot(m.index, m.values, color=col, lw=2.2, marker="o", ms=4.5, mfc=col, mec="white", mew=0.8,
                     zorder=3)
        values["a"][cat] = {"mean_by_bucket": m.round(3).to_dict(), "n_models": int(per_model.shape[0]),
                            "datasets": sorted(best["dataset"].unique().tolist())}
    lab_y = {"Embedding (open)": values["a"]["Embedding (open)"]["mean_by_bucket"][4],
             "Embedding (API)": values["a"]["Embedding (API)"]["mean_by_bucket"][4],
             "Decision model (API)": -0.75}
    for cat, yv in lab_y.items():
        axa.text(4.15, yv, CAT_SHORT[cat].replace(" ", "\n", 1), color=CAT[cat], fontsize=7, va="center",
                 ha="left", fontweight="bold", linespacing=1.0)
    # V1 (best chosen on validation) for the record
    ch = pd.read_csv(REV1 / "held" / "choices.csv")
    v1 = ch[ch["variant"] == "V1"].copy()
    api_enc = {"openai-large", "openai-small", "gemini"}
    v1["grp"] = np.where(v1["encoder"].isin(api_enc), "Embedding (API)", "Embedding (open)")
    values["a"]["V1_val_selected_means"] = v1.groupby("grp")[["gap_k8", "gap_kmax"]].mean().round(3).to_dict()
    axa.axhline(0, color=AXIS, lw=0.9, zorder=1)
    axa.set_xticks([1, 2, 3, 4])
    axa.set_xticklabels(["8", "16", "32", "full\n60–150"])
    axa.set_xlim(0.8, 5.3)
    axa.set_ylim(-1.2, 5.4)
    signed_ticks(axa, "y", [0, 1, 2, 3, 4, 5])
    axa.spines["bottom"].set_bounds(1, 4)
    axa.set_xlabel("Number of options K")
    axa.set_ylabel("Gain of the best correction (points)")
    axa.set_title("(a) More options, more gain", loc="left", fontweight="bold", color=INK, pad=13)
    badge(axa, "test split · embedders: pre-registered (H1)")

    # ---------- (b) ----------
    f = d[d["full_K"]].copy()
    f = f[~((f["type"] == "Decision model (open weights)") & (f["split"] == "dev"))]
    f = f[~f["model"].str.contains("d256")]
    raw = f[f["technique"] == "raw"].drop_duplicates(["model", "dataset", "split"]).set_index(
        ["model", "dataset", "split"])["acc"]
    for ax, cats, title in [(axb1, ["Embedding (open)", "Embedding (API)"], "(b) Embedders"),
                            (axb2, ["Decision model (open weights)", "Decision model (API)"], "Decision models")]:
        ax.axhspan(-4, 0, color=LOSS_TINT, lw=0, zorder=0)
        for frac in (0.1, 0.25, 0.5):
            xs = np.array([0, 85])
            ax.plot(xs, frac * xs, color="#dcdcdc", lw=0.8, zorder=1)
        for cat in cats:
            tech = "knn_smooth" if cat.startswith("Embedding") else "knn_smooth+prior"
            s = f[(f["type"] == cat) & (f["technique"] == tech)].drop_duplicates(["model", "dataset", "split"]).copy()
            s["raw_err"] = [100 * (1 - raw.get((m, ds, sp), np.nan)) for m, ds, sp in
                            zip(s["model"], s["dataset"], s["split"])]
            s = s.dropna(subset=["raw_err"])
            col = CAT[cat]
            mk = "o" if cat.startswith("Embedding") else "s"
            for dev in (True, False):
                q = s[s["is_dev"] == dev]
                ax.scatter(q["raw_err"], q["gain_pts"], s=15, marker=mk, lw=0.9, edgecolor=col,
                           facecolor="white" if dev else col, alpha=0.9, zorder=3)
            r, lo, hi = spearman_ci(s["raw_err"], s["gain_pts"])
            values["b"][cat] = {"technique": tech, "n_points": int(len(s)), "spearman": [r, lo, hi],
                                "median_share_of_errors_fixed": float((s["gain_pts"] / s["raw_err"]).median()),
                                "splits": s["split"].value_counts().to_dict()}
        ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
        ax.set_xlim(0, 82)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_xlabel("Raw error (points)")
        ax.set_title(title, loc="left", fontweight="bold", color=INK, pad=13)
    axb1.set_ylim(-3.5, 21)
    signed_ticks(axb1, "y", [0, 5, 10, 15, 20])
    axb1.set_ylabel("Gain of kNN smoothing (points)")
    plt.setp(axb2.get_yticklabels(), visible=False)
    badge(axb1, "test filled · dev hollow")
    badge(axb2, "with the label prior · dev")
    for ax in (axb1, axb2):
        for frac, x in ((0.5, 36), (0.25, 78), (0.1, 78)):
            ax.text(x, frac * x + 0.6, f"{int(frac * 100)}%", fontsize=FONT_MIN, color="#a8a8a8", ha="right",
                    va="bottom")
    axb1.text(4, 18.8, "rays: share of\nraw errors fixed", fontsize=FONT_MIN, color="#a0a0a0", va="top",
              linespacing=1.0)
    lab = {"Embedding (open)": (axb1, 47, 3.2, "open"), "Embedding (API)": (axb1, 2.5, 6.8, "API"),
           "Decision model (open weights)": (axb2, 66, 15.6, "open ≤ 4B"),
           "Decision model (API)": (axb2, 50, -2.6, "API")}
    for cat, (ax, x, y, txt) in lab.items():
        ax.text(x, y, txt, color=CAT[cat], fontsize=7.2, fontweight="bold")
    alt = ("Three panels. (a) Line chart, test split: the best pre-registered correction's gain rises with the number "
           "of options, from about 1.5 to 3.5 points for open embedders and from about 0.7 to 2 points for API "
           "embedders; API decision models sit near zero at both K values swept. (b) Two scatter plots of gain "
           "against the model's raw error at the full option set, one for embedders (kNN smoothing) and one for "
           "decision models (kNN smoothing with the label prior), with reference rays at 10, 25 and 50 percent of "
           "errors fixed. Gains rise with raw error in every category; most embedder points fix 10 to 25 percent "
           "of errors, and API decision models cluster near zero.")
    save(fig, version, "fig2_headroom", values, alt)


if __name__ == "__main__":
    build(version_arg())
