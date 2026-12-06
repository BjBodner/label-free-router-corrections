"""fig10_skew (EXPLORATORY, E3; design and predictions hashed in 97e991b): controlled traffic skew, per dataset.

The appendix companion of Figure 1(b) (make_fig1_axes.py), which shows the mean of these two panels.
CLINC150 and BANKING77 at the full option set; bank (2,000 rows) and scored test queries resampled under a Zipf
prior with exponent s over a random ranking of the intents; 3 seeds; 5 open encoders; frozen corrections.
y = gain over raw cosine in accuracy points (mean over seeds, then over encoders), from
results/credibility/e3/<dataset>.csv; "raw + calibrated log prior" (C1: log of the true prior added to raw scores at a
calibrated temperature) from results/review_v2/prior/prior.csv, cell E3 (f8fdbf3). x = s, with the busiest intent's
share / mean share underneath (the C2 rule of make_fig1_axes.py: K / sum_k k^-s). Names, colours and markers from
make_fig_common.py.

2026-12-04: names unified (Sinkhorn, centring + IS), colours shared with every other figure, and the calibrated
log-prior line added (it was described in the caption but not drawn).

    python paper/scripts/make_fig_skew.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fig_common import COLOR, DATASET, LINESTYLE, MARKER, METHOD, ROOT, plt, save, style  # noqa: E402

SCR = ROOT / "results" / "credibility"
S = [0.0, 0.5, 1.0, 1.5]
METHODS = ["calprior+oracle", "sinkhorn+oracle", "sinkhorn+est", "centring", "x_knn_smooth", "inverted_softmax",
           "centring_inverted_softmax", "sinkhorn"]


def gains(d):
    t = pd.read_csv(SCR / "e3" / f"{d}.csv")
    w = t.pivot_table(index=["encoder", "s", "seed"], columns="method", values="accuracy")
    p = pd.read_csv(ROOT / "results" / "review_v2" / "prior" / "prior.csv")
    p = p[(p.cell == "E3") & (p.dataset == d)]
    wp = p.pivot_table(index=["encoder", "s", "seed"], columns="method", values="accuracy")
    out = {}
    for m in METHODS:
        src = wp if m == "calprior+oracle" else w
        out[m] = ((src[m] - src["raw"]) * 100).groupby(["encoder", "s"]).mean().groupby("s").mean()
    return out


def main():
    v = json.loads((SCR / "e3_verdict.json").read_text())
    style(7.5)
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.5), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, d in zip(axes, ["clinc150", "banking77"]):
        g = gains(d)
        ax.axhline(0, color="#333333", lw=0.9, zorder=1)
        for m in METHODS:
            ax.plot(S, [g[m].loc[s] for s in S], color=COLOR[m], marker=MARKER[m], ls=LINESTYLE[m], lw=1.2, ms=3.6,
                    mec="white", mew=0.4, label=METHOD[m], zorder=3)
        ax.set_xticks(S)
        ax.set_xticklabels([f"{s:g}\n{v['top_over_mean'][f'{d}|s={s}']:.1f}×" for s in S])
        ax.set_title(DATASET[d], fontsize=8, loc="left", fontweight="bold")
    axes[0].set_ylabel("Gain over raw cosine (points)")
    fig.supxlabel("Zipf exponent s (below: busiest intent's share ÷ mean share)", fontsize=7.5, y=-0.10)
    axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=2.4)
    save(fig, "fig10_skew", printed_width_in=6.5)


if __name__ == "__main__":
    main()
