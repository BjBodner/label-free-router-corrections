"""Figures 14-15 from results/decision/arm_b_all_methods.csv (Arm B, dev, every method on every model-dataset pair).

14_arm_b_methods_heatmap: mean accuracy change vs raw per method x dataset, with the number of pairs it helps / hurts.
15_arm_b_prior_dumbbell: each balance-assuming correction, uniform vs prior-aware, per dataset.
"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections_ext as X  # noqa: E402

ONEDRIVE = Path(r"C:\Users\user\OneDrive\Papers\hubness\progress\figures")
FIG = ROOT / "results" / "progress" / "figures"
DS = ["clinc150", "banking77", "hwu64", "massive_en"]
DS_NAME = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "massive_en": "MASSIVE"}
NICE = {"option_prior": "option prior", "csls": "CSLS", "csls_k100": "CSLS k=100", "inverted_softmax": "inverted softmax",
        "sinkhorn": "Sinkhorn", "em_prior": "EM prior", "nicdm": "NICDM", "mutual_proximity": "mutual proximity",
        "mutual_proximity_gauss": "mutual prox. (Gauss)", "dual_softmax": "dual softmax", "dis": "DIS",
        "softmax_prior": "softmax prior", "ot_unbalanced": "unbalanced OT", "knn_smooth": "kNN smoothing",
        "knn_smooth_raw": "kNN smoothing (raw base)", "is_sinkhorn_mix": "IS + Sinkhorn mix", "raw": "raw"}
# diverging: orange (hurts) - neutral grey - blue (helps), Okabe-Ito poles
CMAP = LinearSegmentedColormap.from_list("div", ["#D55E00", "#E69F00", "#EDEDED", "#56B4E9", "#0072B2"])


def nice(m):
    base, plus = (m[:-6], True) if m.endswith("+prior") else (m, False)
    return NICE.get(base, base) + (" + prior" if plus else "")


def save(fig, name):
    out = FIG / name
    fig.savefig(out, dpi=160)
    if ONEDRIVE.exists():
        shutil.copy(out, ONEDRIVE / name)


def heatmap(d):
    g = d[d.method != "raw"]
    mean = g.pivot_table(index="method", columns="dataset", values="gain", aggfunc="mean").mul(100)[DS]
    mean["all 42"] = g.groupby("method").gain.mean().mul(100)
    up = g.assign(v=g.gain_lo > 0).pivot_table(index="method", columns="dataset", values="v", aggfunc="sum")[DS]
    dn = g.assign(v=g.gain_hi < 0).pivot_table(index="method", columns="dataset", values="v", aggfunc="sum")[DS]
    up["all 42"], dn["all 42"] = up.sum(axis=1), dn.sum(axis=1)
    order = mean["all 42"].sort_values(ascending=False).index
    mean, up, dn = mean.loc[order], up.loc[order], dn.loc[order]
    fig, ax = plt.subplots(figsize=(9.6, 10.5))
    lim = 6
    im = ax.imshow(mean.clip(-lim, lim).values, cmap=CMAP, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            v = mean.iat[i, j]
            ax.text(j, i, f"{v:+.1f}\n{int(up.iat[i, j])}↑ {int(dn.iat[i, j])}↓", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 4 else "#222")
    ax.set_xticks(range(mean.shape[1]))
    ax.set_xticklabels([DS_NAME.get(c, c) + (f"\n({g[g.dataset == c].model.nunique()} models)" if c in DS else "\n(pairs)")
                        for c in mean.columns], fontsize=9)
    ax.set_yticks(range(mean.shape[0]))
    ax.set_yticklabels([nice(m) for m in order], fontsize=9)
    for t, m in zip(ax.get_yticklabels(), order):
        if m.endswith("+prior"):
            t.set_fontweight("bold")
    ax.axvline(len(DS) - 0.5, color="white", lw=3)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(f"mean accuracy change vs raw, points (clipped at ±{lim})")
    best = order[0]
    top2 = list(order[:2])
    still_bad = [nice(m) for m in ("sinkhorn+prior", "em_prior+prior") if mean.loc[m, "all 42"] < 0]
    line2 = "The top two are prior-aware (bold)" if all(m.endswith("+prior") for m in top2) else ""
    if still_bad:
        line2 += f"; {' and '.join(still_bad)} still hurt on average"
    fig.suptitle(f"No correction helps the API decision models much: the best, {nice(best)}, averages "
                 f"{mean.loc[best, 'all 42']:+.1f} points\n{line2}", x=0.01, ha="left", fontsize=11.5)
    ax.set_title("Cell: mean change over models; ↑/↓ = pairs whose 95% bootstrap CI is above / below 0. Dev splits, "
                 "600 queries per pair", loc="left", fontsize=8.5, color="#444")
    fig.tight_layout()
    save(fig, "14_arm_b_methods_heatmap.png")
    return mean


def dumbbell(d):
    # EM is left out: its Dirichlet pull changes it even under a uniform prior, so its pair is not like-for-like
    pr = [m for m in X.PRIOR_REGISTRY if m not in ("raw+prior", "em_prior+prior")]
    g = d[d.method != "raw"].groupby(["method", "dataset"]).gain.mean().mul(100)
    order = sorted(pr, key=lambda m: g[(m, "massive_en")] - g[(X.UNIFORM_OF[m], "massive_en")])
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 5.2), sharey=True)
    for ax, s in zip(axes, DS):
        for i, m in enumerate(order):
            u, p = g[(X.UNIFORM_OF[m], s)], g[(m, s)]
            ax.plot([u, p], [i, i], color="#BBBBBB", lw=2, zorder=1)
            ax.scatter(u, i, color="#E69F00", s=28, zorder=2, label="uniform (assumes equal traffic)" if i == 0 else None)
            ax.scatter(p, i, color="#0072B2", s=28, zorder=3, label="prior-aware (train frequencies)" if i == 0 else None)
        ctrl = g[("raw+prior", s)]
        ax.axvline(0, color="#555", lw=1)
        ax.axvline(ctrl, color="#009E73", lw=1, ls="--", label="raw + prior (control)" if s == DS[0] else None)
        ax.set_title(DS_NAME[s], loc="left", fontsize=10)
        ax.set_xlabel("mean change vs raw, points")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([nice(X.UNIFORM_OF[m]) for m in order], fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, loc="lower left", ncol=3, bbox_to_anchor=(0.005, 0.035))
    rec = {m: g[(m, "massive_en")] - g[(X.UNIFORM_OF[m], "massive_en")] for m in pr}
    bal = max(abs(g[(m, s)] - g[(X.UNIFORM_OF[m], s)]) for m in pr for s in DS[:3])
    fig.text(0.01, 0.008, "EM prior omitted: its prior-aware version (Dirichlet pull towards the train frequencies) "
             "differs from plain EM even on balanced data.", fontsize=8, color="#555")
    fig.suptitle(f"Telling each correction the train frequencies moves it by at most {bal:.1f} points on the balanced "
                 f"datasets and recovers "
                 f"{min(rec.values()):+.1f} to {max(rec.values()):+.1f} points on MASSIVE;\n"
                 f"the prior alone (raw + prior, dashed) does not help: {g[('raw+prior', 'massive_en')]:+.1f} on MASSIVE",
                 x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "15_arm_b_prior_dumbbell.png")
    return rec


def main():
    d = pd.read_csv(ROOT / "results" / "decision" / "arm_b_all_methods.csv")
    mean = heatmap(d)
    rec = dumbbell(d)
    print(mean.round(2).head(6).to_string())
    print({k: round(v, 1) for k, v in sorted(rec.items(), key=lambda t: t[1])})


if __name__ == "__main__":
    main()
