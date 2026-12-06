"""Figure 3 (v2+): under skewed traffic, balancing corrections lose; Sinkhorn gains only when given the traffic prior.

Sources (post hoc, exploratory; E3 design: CLINC150 / BANKING77 test queries resampled with replacement under a Zipf
prior with exponent s, 2,000-utterance bank drawn under the same prior, 5 open encoders x 3 seeds):
- results/review_v1/skew/skew.csv (raw, IS, centring + IS, DIS, mutual proximity, NICDM, kNN smoothing,
  Sinkhorn + oracle / estimated prior);
- results/credibility/e3/<dataset>.csv for plain Sinkhorn (no prior). Its raw accuracies equal skew.csv's exactly
  (reproduction check in results/review_v1/PROVENANCE.md); the script asserts this.
Gain = method - raw on the same dataset x encoder x s x seed; mean over seeds, then over encoders; band = encoder range.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (AXIS, DKGREY, FONT_MIN, GREEN, GREY, INK, INK2, LOSS_TINT, ROOT, REV1, Y_GAIN, badge, fmt_pts,
                    save, signed_ticks, spread, style, version_arg)

CLASSIC = ["centring", "inverted_softmax", "centring_inverted_softmax", "x_dis", "x_mutual_proximity", "x_nicdm"]
# other corrections given the true (oracle) prior; review round 2 asked for them so the "only Sinkhorn + prior never
# loses" claim is tested against every prior-given series in E3 / skew.csv
ORACLE_OTHERS = ["inverted_softmax+oracle", "centring_inverted_softmax+oracle"]   # raw + tempered true prior is a control (lowest mean -16), reported in values only
DS = {"clinc150": "CLINC150", "banking77": "BANKING77"}


def load():
    s = pd.read_csv(REV1 / "skew" / "skew.csv")
    parts = [s]
    for ds in DS:
        e = pd.read_csv(ROOT / "results" / "credibility" / "e3" / f"{ds}.csv")
        key = ["dataset", "encoder", "s", "seed"]
        r1 = s[(s.dataset == ds) & (s.method == "raw")].set_index(key)["accuracy"]
        r2 = e[e.method == "raw"].set_index(key)["accuracy"]
        assert np.allclose(r1.sort_index().to_numpy(), r2.reindex(r1.sort_index().index).to_numpy()), ds
        parts.append(e[e.method.isin(["sinkhorn", "centring", "inverted_softmax+oracle",
                                      "centring_inverted_softmax+oracle"])][key + ["method", "accuracy"]])
    s = pd.concat(parts, ignore_index=True)
    key = ["dataset", "encoder", "s", "seed"]
    raw = s[s.method == "raw"].set_index(key)["accuracy"]
    s = s[s.method != "raw"].copy()
    s["gain"] = 100 * (s["accuracy"].to_numpy() - raw.reindex(pd.MultiIndex.from_frame(s[key])).to_numpy())
    enc = s.groupby(["dataset", "method", "s", "encoder"])["gain"].mean().reset_index()
    return enc.groupby(["dataset", "method", "s"])["gain"].agg(["mean", "min", "max"]).reset_index()


def build(version: str):
    style()
    agg = load()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), sharey=True, gridspec_kw={"wspace": 0.62})
    fig.subplots_adjust(left=0.09, right=0.83)
    values = {}
    for pi, (ax, (ds, dname)) in enumerate(zip(axes, DS.items())):
        a = agg[agg["dataset"] == ds]
        q = lambda m: a[a["method"] == m].sort_values("s")
        ax.axhspan(-60, 0, color=LOSS_TINT, lw=0, zorder=0)
        ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
        for m in CLASSIC:
            ax.plot(q(m)["s"], q(m)["mean"], color=GREY, lw=0.9, zorder=2)
        for m in ORACLE_OTHERS:
            ax.plot(q(m)["s"], q(m)["mean"], color=GREEN, lw=0.8, alpha=0.75, zorder=2)
        k = q("x_knn_smooth")
        ax.fill_between(k["s"], k["min"], k["max"], color=DKGREY, alpha=0.10, lw=0)
        ax.plot(k["s"], k["mean"], color=DKGREY, lw=1.9, ls="--", marker="o", ms=3.4, zorder=3)
        sk = q("sinkhorn")
        ax.plot(sk["s"], sk["mean"], color=DKGREY, lw=1.6, marker="s", ms=3, zorder=3)
        o = q("sinkhorn+oracle")
        ax.fill_between(o["s"], o["min"], o["max"], color=GREEN, alpha=0.15, lw=0)
        ax.plot(o["s"], o["mean"], color=GREEN, lw=2.4, marker="o", ms=4, mec="white", mew=0.6, zorder=4)
        e = q("sinkhorn+est")
        ax.plot(e["s"], e["mean"], color=GREEN, lw=1.5, ls=":", marker="o", ms=3, zorder=4)
        end = a[a["s"] == 1.5].set_index("method")["mean"]
        grey_end = end[CLASSIC]
        labs = [("sinkhorn+oracle", end["sinkhorn+oracle"], "Sinkhorn + true\nprior (oracle)", GREEN, "bold"),
                ("sinkhorn+est", end["sinkhorn+est"], "Sinkhorn +\nestimated prior", GREEN, "normal"),
                ("x_knn_smooth", end["x_knn_smooth"], "kNN smoothing\n(Fig. 1's pick)", DKGREY, "bold"),
                ("sinkhorn", end["sinkhorn"], "Sinkhorn,\nno prior", DKGREY, "normal"),
                ("classic", float(grey_end.median()), f"{len(CLASSIC)} classic hub\nreductions", "#777777", "normal"),
                ("oracle_others", float(end[ORACLE_OTHERS].median()), f"{len(ORACLE_OTHERS)} others +\ntrue prior",
                 GREEN, "normal")]
        ly = spread([l[1] for l in labs], 7.0)
        # bracket spanning the classic reductions' endpoints
        ax.plot([1.535, 1.555, 1.555, 1.535], [grey_end.min(), grey_end.min(), grey_end.max(), grey_end.max()],
                color="#777777", lw=0.7, clip_on=False)
        for (m, yv, txt, c, w), yl in zip(labs, ly):
            x0 = 1.555 if m == "classic" else 1.53
            ax.plot([x0, 1.6], [yv, yl], color=c, lw=0.6, clip_on=False)
            ax.text(1.63, yl, txt, color=c, fontsize=FONT_MIN, fontweight=w, va="center", clip_on=False,
                    linespacing=1.0)
        worst = float(min(end[CLASSIC + ["x_knn_smooth", "sinkhorn"]]))
        ax.set_title(f"({'ab'[pi]}) {dname}: losses up to {abs(worst):.0f} points", loc="left",
                     fontweight="bold", color=INK, pad=13, fontsize=8.6)
        badge(ax, "test queries resampled · predictions hashed · 5 open")
        ax.set_xticks([0, 0.5, 1.0, 1.5])
        ax.set_xticklabels(["0\neven", "0.5", "1.0", "1.5\nskewed"])
        ax.set_xlim(-0.06, 1.52)
        values[ds] = {m: q(m).set_index("s")["mean"].round(3).to_dict() for m in a["method"].unique()}
        values[ds]["worst_at_1.5"] = worst
        lowest = a.groupby("method")["mean"].min()
        values[ds]["lowest_mean_over_s"] = lowest.round(2).to_dict()
        values[ds]["never_below_zero"] = sorted(lowest[lowest >= 0].index.tolist())
    axes[0].set_ylabel(Y_GAIN)
    axes[0].set_ylim(-53, 25)
    signed_ticks(axes[0], "y", [-50, -40, -30, -20, -10, 0, 10, 20])
    fig.supxlabel("Traffic skew (Zipf exponent s of the option frequencies)", fontsize=8, color=INK2, y=-0.07)
    alt = ("Two line charts, CLINC150 and BANKING77, of accuracy gain over raw cosine against traffic skew (Zipf "
           "exponent 0 to 1.5, test queries resampled). Six classic hub reductions, kNN smoothing and plain "
           "Sinkhorn gain 1 to 5 points on even traffic and fall to losses of up to 50 points at s = 1.5; two other corrections given the true prior stay within about 3.5 points of zero and rise at the strongest skew on BANKING77. "
           "Sinkhorn given the oracle traffic prior stays above zero on both datasets and reaches +16 on "
           "BANKING77; with an estimated prior it starts about 1 to 2 points below zero on even traffic and ends "
           "about 2 points above zero.")
    save(fig, version, "fig3_skew", values, alt)


if __name__ == "__main__":
    build(version_arg())
