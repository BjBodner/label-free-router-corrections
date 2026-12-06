# PAPER COPY (2026-12-04) of research_notes/figures_plan/scripts/fig3_skew.py: only the panel badge/legend
# strings changed ("post hoc (dev)" badges; line labels "+ true prior" without "(oracle)"/"(our pick)",
# grey groups "others, no prior"); output goes to paper/latex/figs/main_*.
# Run from this folder: python fig3_skew.py final
"""Figure 3 (final): under skewed traffic, balancing corrections lose; prior-aware corrections help only when the
traffic prior is known, and an estimated prior gives back most of the gain.

Row 1, test queries resampled (E3 design, 2025 open encoders; post hoc analyses with some hashed predictions not
supported: E3f, E3c, E3d): CLINC150 / BANKING77 test queries resampled with replacement under a Zipf prior with
exponent s, 2,000-utterance bank drawn under the same prior, 5 open encoders x 3 seeds. Embedding-space corrections.
- results/review_v1/skew/skew.csv (raw, IS, centring + IS, DIS, mutual proximity, NICDM, kNN smoothing,
  Sinkhorn + oracle / estimated prior);
- results/credibility/e3/<dataset>.csv for plain Sinkhorn, centring, and IS / centring + IS with the oracle or the
  estimated prior. Its raw accuracies equal skew.csv's exactly (asserted).
Row 2, dev split, EXPLORATORY (hub-options scripts/skew_dev2026.py, run 2026-12-04 by the parent session): the same
E3 design on the dev split, in probability space (softmax(S/T), as Fig 1's 2026 and decision columns), for the 11
2026 open encoders <= 4B and the 4 open decision models <= 4B, CLINC150 + BANKING77, s in {0, 0.5, 1, 1.5}, 3 seeds.
Prior-aware methods get the oracle pi or a label-free estimate (raw arg-max counts on the resampled bank + 1).
Source: C:/repos/hub-options/results/skew_dev/skew_dev.csv. EmbeddingGemma-2 x BANKING77 excluded (EXCLUDED_NOTE).
Row-2 panels pool the two datasets: mean over model x dataset cells (per-dataset means in the values JSON).
Gain = method - raw on the same dataset x model x s x seed; mean over seeds, then over models; band = range over
models (row 1) or model x dataset cells (row 2). Controls (raw + prior, EM prior) are reported in the JSON only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (AXIS, DKGREY, EXCLUDED_NOTE, FONT_MIN, GREEN, GREY, HUBOPT, INK, INK2, LOSS_TINT, ROOT, REV1,
                    Y_GAIN, badge, drop_suspect, save, signed_ticks, spread, style, version_arg)

GREEN_TXT = "#007A5A"   # darker green for text (contrast on white)
T3A_COL = "#0072B2"     # Okabe-Ito blue: template adjustment (T3A), the 2025 open encoders' pick since X5
CLASSIC = ["centring", "inverted_softmax", "centring_inverted_softmax", "x_dis", "x_mutual_proximity", "x_nicdm"]
ORACLE_OTHERS = ["inverted_softmax+oracle", "centring_inverted_softmax+oracle"]
EST_OTHERS = ["inverted_softmax+est", "centring_inverted_softmax+est"]
DS = {"clinc150": "CLINC150", "banking77": "BANKING77"}
# row 2: family -> (Fig 1 pick, its plain counterpart, other balancing corrections, other prior-aware bases)
FAM = {
    "embedding": ("sinkhorn", "Sinkhorn", ["csls", "inverted_softmax", "ot_unbalanced"],
                  ["inverted_softmax", "knn_smooth", "ot_unbalanced"]),
    "decision": ("inverted_softmax", "IS", ["csls", "sinkhorn", "ot_unbalanced"],
                 ["sinkhorn", "knn_smooth", "ot_unbalanced"]),
}
FAM_TITLE = {"embedding": "(c) 2026 open ≤ 4B: same on dev", "decision": "(d) Open decision ≤ 4B: same"}
FAM_BADGE = {"embedding": "post hoc (dev) · 11 open ≤ 4B × 2 sets", "decision": "post hoc (dev) · 4 open × 2 sets"}
YLIM = (-58, 40)


def load_e3():
    s = pd.read_csv(REV1 / "skew" / "skew.csv")
    parts = [s]
    for ds in DS:
        e = pd.read_csv(ROOT / "results" / "credibility" / "e3" / f"{ds}.csv")
        key = ["dataset", "encoder", "s", "seed"]
        r1 = s[(s.dataset == ds) & (s.method == "raw")].set_index(key)["accuracy"]
        r2 = e[e.method == "raw"].set_index(key)["accuracy"]
        assert np.allclose(r1.sort_index().to_numpy(), r2.reindex(r1.sort_index().index).to_numpy()), ds
        parts.append(e[e.method.isin(["sinkhorn", "centring"] + ORACLE_OTHERS + EST_OTHERS)][key + ["method",
                                                                                                    "accuracy"]])
    x5 = pd.read_csv(ROOT / "results" / "x5" / "skew.csv")   # X5-ext (hashed e551d58): T3A on the same E3 samples
    key = ["dataset", "encoder", "s", "seed"]
    rx = x5[x5.method == "raw"].set_index(key)["accuracy"].sort_index()
    r1 = s[s.method == "raw"].set_index(key)["accuracy"].sort_index()
    assert np.allclose(rx.to_numpy(), r1.reindex(rx.index).to_numpy())
    parts.append(x5[x5.method == "x5_t3a"][key + ["method", "accuracy"]])
    s = pd.concat(parts, ignore_index=True)
    raw = s[s.method == "raw"].set_index(key)["accuracy"]
    s = s[s.method != "raw"].copy()
    s["gain"] = 100 * (s["accuracy"].to_numpy() - raw.reindex(pd.MultiIndex.from_frame(s[key])).to_numpy())
    enc = s.groupby(["dataset", "method", "s", "encoder"])["gain"].mean().reset_index()
    return enc.groupby(["dataset", "method", "s"])["gain"].agg(["mean", "min", "max"]).reset_index()


def load_dev():
    d = pd.read_csv(HUBOPT / "results" / "skew_dev" / "skew_dev.csv")
    d["split"] = "dev"
    n0 = len(d)
    d = drop_suspect(d)
    n_excl = n0 - len(d)
    key = ["kind", "dataset", "model", "s", "seed"]
    raw = d[d.method == "raw"].set_index(key)["acc"]
    d = d[d.method != "raw"].copy()
    d["gain"] = 100 * (d["acc"].to_numpy() - raw.reindex(pd.MultiIndex.from_frame(d[key])).to_numpy())
    cell = d.groupby(["kind", "dataset", "model", "method", "s"])["gain"].mean().reset_index()
    pooled = cell.groupby(["kind", "method", "s"])["gain"].agg(["mean", "min", "max"]).reset_index()
    per_ds = cell.groupby(["kind", "dataset", "method", "s"])["gain"].mean().reset_index()
    return pooled, per_ds, n_excl, cell


def right_labels(ax, labs, gap=8.8):
    ly = spread([l[1] for l in labs], gap)
    for (yv, txt, c, w), yl in zip([l[1:] for l in labs], ly):
        ax.plot([1.53, 1.6], [yv, yl], color=c if c != GREEN_TXT else GREEN, lw=0.6, clip_on=False)
        ax.text(1.63, yl, txt, color=c, fontsize=FONT_MIN, fontweight=w, va="center", clip_on=False,
                linespacing=1.0)


def axis_fmt(ax):
    ax.axhspan(-70, 0, color=LOSS_TINT, lw=0, zorder=0)
    ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_xticklabels(["0\neven", "0.5", "1.0", "1.5\nskewed"])
    ax.set_xlim(-0.06, 1.52)


def build(version: str):
    style()
    agg = load_e3()
    pooled, per_ds, n_excl, cell = load_dev()
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.9), sharey=True, gridspec_kw={"wspace": 0.62, "hspace": 0.5})
    fig.subplots_adjust(left=0.09, right=0.83, top=0.94, bottom=0.09)
    values = {"_excluded": EXCLUDED_NOTE, "_n_rows_excluded_dev": int(n_excl)}

    # ---------- row 1: E3, test queries resampled ----------
    for pi, (ax, (ds, dname)) in enumerate(zip(axes[0], DS.items())):
        a = agg[agg["dataset"] == ds]
        q = lambda m: a[a["method"] == m].sort_values("s")
        axis_fmt(ax)
        for m in CLASSIC:
            ax.plot(q(m)["s"], q(m)["mean"], color=GREY, lw=0.9, zorder=2)
        for m in ORACLE_OTHERS:
            ax.plot(q(m)["s"], q(m)["mean"], color=GREEN, lw=0.8, alpha=0.75, zorder=2)
        for m in EST_OTHERS:
            ax.plot(q(m)["s"], q(m)["mean"], color=GREEN, lw=0.8, ls=":", alpha=0.9, zorder=2)
        k = q("x_knn_smooth")
        ax.fill_between(k["s"], k["min"], k["max"], color=DKGREY, alpha=0.10, lw=0)
        ax.plot(k["s"], k["mean"], color=DKGREY, lw=1.4, ls="--", marker="o", ms=3.0, zorder=3)
        t3 = q("x5_t3a")
        ax.plot(t3["s"], t3["mean"], color=T3A_COL, lw=1.9, ls="-.", marker="^", ms=3.6, zorder=3)
        sk = q("sinkhorn")
        ax.plot(sk["s"], sk["mean"], color=DKGREY, lw=1.6, marker="s", ms=3, zorder=3)
        o = q("sinkhorn+oracle")
        ax.fill_between(o["s"], o["min"], o["max"], color=GREEN, alpha=0.15, lw=0)
        ax.plot(o["s"], o["mean"], color=GREEN, lw=2.4, marker="o", ms=4, mec="white", mew=0.6, zorder=4)
        e = q("sinkhorn+est")
        ax.plot(e["s"], e["mean"], color=GREEN, lw=1.5, ls=":", marker="o", ms=3, zorder=4)
        end = a[a["s"] == 1.5].set_index("method")["mean"]
        worst = float(min(end[CLASSIC + ["x_knn_smooth", "x5_t3a", "sinkhorn"]]))
        right_labels(ax, [
            ("sinkhorn+oracle", end["sinkhorn+oracle"], "Sinkhorn + true\nprior", GREEN_TXT, "bold"),
            ("sinkhorn+est", end["sinkhorn+est"], "Sinkhorn +\nestimated prior", GREEN_TXT, "normal"),
            ("oracle_others", float(end[ORACLE_OTHERS].median()), "2 others +\ntrue prior", GREEN_TXT, "normal"),
            ("est_others", float(end[EST_OTHERS].median()), "2 others +\nest. prior", GREEN_TXT, "normal"),
            ("x5_t3a", end["x5_t3a"], "T3A\n(2025 pick)", T3A_COL, "bold"),
            ("x_knn_smooth", end["x_knn_smooth"], "kNN\nsmoothing", DKGREY, "normal"),
            ("sinkhorn", end["sinkhorn"], "Sinkhorn,\nno prior", DKGREY, "normal"),
            ("classic", float(end[CLASSIC].median()), f"{len(CLASSIC)} others,\nno prior", "#6b6b6b", "normal"),
        ])
        ax.set_title(f"({'ab'[pi]}) {dname}: true prior rescues", loc="left", fontweight="bold", color=INK, pad=13,
                     fontsize=8.6)
        badge(ax, "test resampled · controlled skew · some failed")
        values[ds] = {m: q(m).set_index("s")["mean"].round(3).to_dict() for m in a["method"].unique()}
        values[ds]["worst_at_1.5"] = worst
        lowest = a.groupby("method")["mean"].min()
        values[ds]["lowest_mean_over_s"] = lowest.round(2).to_dict()
        values[ds]["never_below_zero"] = sorted(lowest[lowest >= 0].index.tolist())

    # ---------- row 2: dev, exploratory, probability space ----------
    for ax, (kind, (pick, pname, bal, pbase)) in zip(axes[1], FAM.items()):
        a = pooled[pooled["kind"] == kind]
        q = lambda m: a[a["method"] == m].sort_values("s")
        axis_fmt(ax)
        for m in bal:
            ax.plot(q(m)["s"], q(m)["mean"], color=GREY, lw=0.9, zorder=2)
        for m in pbase:
            ax.plot(q(m + "+prior:oracle")["s"], q(m + "+prior:oracle")["mean"], color=GREEN, lw=0.8, alpha=0.75,
                    zorder=2)
            ax.plot(q(m + "+prior:est")["s"], q(m + "+prior:est")["mean"], color=GREEN, lw=0.8, ls=":", alpha=0.9,
                    zorder=2)
        k = q("knn_smooth")
        ax.plot(k["s"], k["mean"], color=DKGREY, lw=1.9, ls="--", marker="o", ms=3.4, zorder=3)
        pl = q(pick)
        ax.plot(pl["s"], pl["mean"], color=DKGREY, lw=1.6, marker="s", ms=3, zorder=3)
        o = q(pick + "+prior:oracle")
        ax.fill_between(o["s"], o["min"], o["max"], color=GREEN, alpha=0.15, lw=0)
        ax.plot(o["s"], o["mean"], color=GREEN, lw=2.4, marker="o", ms=4, mec="white", mew=0.6, zorder=4)
        e = q(pick + "+prior:est")
        ax.plot(e["s"], e["mean"], color=GREEN, lw=1.5, ls=":", marker="o", ms=3, zorder=4)
        end = a[a["s"] == 1.5].set_index("method")["mean"]
        right_labels(ax, [
            ("o", end[pick + "+prior:oracle"], f"{pname} + true\nprior", GREEN_TXT, "bold"),
            ("e", end[pick + "+prior:est"], f"{pname} +\nestimated prior", GREEN_TXT, "normal"),
            ("oo", float(end[[m + "+prior:oracle" for m in pbase]].median()), "3 others +\ntrue prior", GREEN_TXT,
             "normal"),
            ("eo", float(end[[m + "+prior:est" for m in pbase]].median()), "3 others +\nest. prior", GREEN_TXT,
             "normal"),
            ("k", end["knn_smooth"], "kNN smoothing", DKGREY, "bold"),
            ("p", end[pick], f"{pname},\nno prior", DKGREY, "normal"),
            ("b", float(end[bal].median()), f"{len(bal)} others,\nno prior", "#6b6b6b", "normal"),
        ])
        ax.set_title(FAM_TITLE[kind], loc="left", fontweight="bold", color=INK, pad=13, fontsize=8.6)
        badge(ax, FAM_BADGE[kind])
        values[f"dev_{kind}"] = {
            "pooled_mean": {m: q(m).set_index("s")["mean"].round(2).to_dict() for m in a["method"].unique()},
            "per_dataset_mean": {f"{ds}|{m}": g.set_index("s")["gain"].round(2).to_dict()
                                 for (ds, m), g in per_ds[per_ds["kind"] == kind].groupby(["dataset", "method"])},
            "n_models_by_dataset": cell[cell["kind"] == kind].groupby("dataset")["model"].nunique().to_dict(),
            "lowest_pooled_mean_over_s": a.groupby("method")["mean"].min().round(2).to_dict(),
            "pick": pick + "+prior",
        }

    for ax in axes[:, 0]:
        ax.set_ylabel(Y_GAIN)
    axes[0, 0].set_ylim(*YLIM)
    signed_ticks(axes[0, 0], "y", [-50, -40, -30, -20, -10, 0, 10, 20, 30, 40])
    fig.supxlabel("Traffic skew (Zipf exponent s of the option frequencies)", fontsize=8, color=INK2, y=0.0)
    alt = ("Four line charts of accuracy gain over raw against traffic skew (Zipf exponent 0, even traffic, to 1.5). "
           "Top row, test queries resampled, five 2025 open embedders, CLINC150 and BANKING77: six classic hub "
           "reductions, kNN smoothing, template adjustment (T3A) and plain Sinkhorn gain 1 to 7 points on even "
           "traffic and fall to losses of up to 50 points at s = 1.5, T3A gaining most at first and losing most at the end; Sinkhorn given the true traffic prior stays above zero and rises; with an "
           "estimated prior it and two other corrections start 1 to 7 points below zero on even traffic and end a "
           "few points above zero. Bottom row, dev split, exploratory, pooled over CLINC150 and BANKING77: for "
           "eleven 2026 open embedders up to 4B and four open decision models up to 4B the same pattern holds; "
           "Figure 1's prior-aware pick rises to about 10 to 19 points at strong skew when the prior is known, but "
           "with an estimated prior it stays near zero on even traffic and reaches only 2 to 3 points, while the "
           "balancing corrections without a prior lose up to about 50 points.")
    save(fig, version, "fig3_skew", values, alt)


if __name__ == "__main__":
    build(version_arg())
