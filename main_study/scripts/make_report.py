"""Figures and key numbers for the results report (exploratory presentation of the
pre-registered runs; verdicts themselves come from analyse.py / phase2_harm.py / phase3.py).

    python scripts/make_report.py                 # confirmatory runs -> results/report/
    python scripts/make_report.py --rehearsal     # code check on rehearsal output -> results/report_rehearsal/

High-level figures (fig1-fig6) tell the main story; detail figures (figD1-...) back it up.
Every figure is written as PNG with alt text in figures.json; key numbers go to key_numbers.json.
Colours: Okabe-Ito (validated for colour-vision deficiency); every line is direct-labelled.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
ARM_A = ["openai-small", "openai-large", "gemini"]
DS = ["clinc150", "banking77", "hwu64", "massive_en"]
DS_LABEL = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "massive_en": "MASSIVE"}
DS_COLOR = {"clinc150": "#0072B2", "banking77": "#E69F00", "hwu64": "#009E73", "massive_en": "#D55E00"}
DS_MARK = {"clinc150": "o", "banking77": "s", "hwu64": "^", "massive_en": "D"}
CORR_LABEL = {"raw": "raw cosine", "centring": "centring", "whitening": "whitening", "option_prior": "option prior",
              "csls": "CSLS", "inverted_softmax": "inverted softmax", "sinkhorn": "Sinkhorn (OT)",
              "centring_inverted_softmax": "centring + inv. softmax"}
ENC_LABEL = {"bge-small": "BGE-small", "bge-large": "BGE-large", "e5-large": "E5-large", "gte-large": "GTE-large",
             "modernbert": "ModernBERT", "openai-small": "OpenAI-3-small", "openai-large": "OpenAI-3-large",
             "gemini": "Gemini-emb-2"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e3"
BLUE, VERM, GRAY = "#0072B2", "#D55E00", "#9a9a9a"
CONC = {"clinc150": "busiest_ratio", "banking77": "busiest_ratio", "hwu64": "max_vs_true", "massive_en": "max_vs_true"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 170, "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 20, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "font.family": "DejaVu Sans", "lines.linewidth": 2.0, "lines.markersize": 6})


class Report:
    def __init__(self, out: Path):
        self.out = out
        (out / "figs").mkdir(parents=True, exist_ok=True)
        self.figs, self.nums = [], {}

    def save(self, fig, name, title, alt, level):
        fig.savefig(self.out / "figs" / f"{name}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.figs.append({"file": f"figs/{name}.png", "title": title, "alt": alt, "level": level})
        print("wrote", name)

    def finish(self):
        (self.out / "figures.json").write_text(json.dumps(self.figs, indent=1))
        (self.out / "key_numbers.json").write_text(json.dumps(self.nums, indent=1, default=float))


def pts(x):
    return 100 * x


def kmax_rows(rows):
    kmax = rows.groupby("dataset").K.transform("max")
    return rows[rows.K == kmax]


def label_end(ax, x, y, text, color, dx=4, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", ha="left",
                fontsize=9, color=INK, fontweight="bold")
    ax.plot([], [], color=color)


# ---------------------------------------------------------------- Phase 1
def phase1(R, p1: Path):
    rows = pd.read_csv(p1 / "rows.csv")
    an = p1 / "analysis"
    sc = pd.read_csv(an / "scaling.csv")
    bg = pd.read_csv(an / "best_gap_by_K.csv")
    bg["ks"] = bg.ks.apply(ast.literal_eval)
    bg["gaps"] = bg.gaps.apply(ast.literal_eval)
    kt = pd.read_csv(an / "kmax_tests.csv")
    ver = json.loads((an / "verdicts.json").read_text())
    R.nums["phase1_verdicts"] = {k: (v.get("supported", v.get("GO")) if isinstance(v, dict) else v)
                                 for k, v in ver.items() if not k.startswith("sensitivity")}
    R.nums["phase1_gate"] = ver.get("phase1_gate", {})
    encs = [e for e in OPEN if e in set(rows.encoder)]

    # fig1: hero - best-correction gain vs K
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    hero = {}
    for d in DS:
        b = bg[(bg.dataset == d) & (bg.option_text == "name_def") & bg.encoder.isin(encs)]
        if b.empty:
            continue
        ks = b.ks.iloc[0]
        G = np.array([g for g in b.gaps]) * 100
        m, lo, hi = G.mean(0), G.min(0), G.max(0)
        ax.fill_between(ks, lo, hi, color=DS_COLOR[d], alpha=0.12, linewidth=0)
        ax.plot(ks, m, color=DS_COLOR[d], marker=DS_MARK[d], markeredgecolor="white", markeredgewidth=1.2)
        label_end(ax, ks[-1], m[-1], f"{DS_LABEL[d]}  {m[-1]:+.1f}", DS_COLOR[d])
        hero[d] = {"K": ks, "mean_gain_pts": m.round(2).tolist(), "min": lo.round(2).tolist(), "max": hi.round(2).tolist()}
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 64, 128]); ax.set_xticklabels(["8", "16", "32", "64", "128"])
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("number of options K (log scale; each line ends at its dataset's full option set)")
    ax.set_ylabel("accuracy gain over raw cosine (points)")
    ax.set_title("The more options, the more a hub correction helps")
    ax.text(0, 1.02, f"Best correction (chosen once at max K) vs raw cosine; name + definition options; mean of {len(encs)} open encoders, band = encoder range",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.set_xlim(7, 300)
    R.nums["hero_gain_by_K"] = hero
    R.save(fig, "fig1_gain_vs_K", "The more options, the more a hub correction helps",
           "Line chart, one line per dataset: accuracy gain of the best training-free correction over raw cosine, "
           "against the number of options K on a log scale. " + "; ".join(
               f"{DS_LABEL[d]} rises from {v['mean_gain_pts'][0]:+.1f} at K=8 to {v['mean_gain_pts'][-1]:+.1f} points at max K"
               for d, v in hero.items()) + ".", "high")

    # fig2: concentration - raw name, raw name_def, best correction name_def (K_max)
    km = kmax_rows(rows)
    km = km[km.encoder.isin(encs)]
    best_c = (kt[(kt.option_text == "name_def") & kt.encoder.isin(encs)].groupby("correction").gain.mean().idxmax())
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    conc = {}
    for i, d in enumerate(DS):
        k = km[km.dataset == d]
        if k.empty:
            continue
        m = CONC[d]
        a = k[(k.correction == "raw") & (k.option_text == "name")][m].mean()
        b = k[(k.correction == "raw") & (k.option_text == "name_def")][m].mean()
        c = k[(k.correction == best_c) & (k.option_text == "name_def")][m].mean()
        y = len(DS) - 1 - i
        ax.plot([min(a, b, c), max(a, b, c)], [y, y], color=GRID, linewidth=6, solid_capstyle="round", zorder=1)
        ax.scatter([a], [y], s=70, color=GRAY, zorder=3, edgecolor="white", linewidth=1.5)
        ax.scatter([b], [y], s=70, color=VERM, zorder=3, edgecolor="white", linewidth=1.5, marker="s")
        ax.scatter([c], [y], s=80, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5, marker="D")
        conc[d] = {"raw_name": a, "raw_name_def": b, f"{best_c}_name_def": c, "metric": m}
    ax.set_yticks(range(len(DS))); ax.set_yticklabels([DS_LABEL[d] for d in reversed(DS)])
    ax.axvline(1, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(1, -0.75, " even share", color=MUTED, fontsize=8.5, va="center")
    ax.set_xlabel("busiest option's picks ÷ its fair share (CLINC150, BANKING77) or ÷ its true count (HWU64, MASSIVE)")
    ax.set_title("Definitions shrink hubs a little; Sinkhorn shrinks them most, except on MASSIVE")
    ax.scatter([], [], color=GRAY, label="raw, names only"); ax.scatter([], [], color=VERM, marker="s", label="raw, name + definition")
    ax.scatter([], [], color=BLUE, marker="D", label=f"{CORR_LABEL[best_c]}, name + definition")
    ax.legend(loc="upper center", fontsize=8.5, ncol=3, bbox_to_anchor=(0.5, -0.2))
    ax.set_ylim(-1, len(DS) - 0.4); ax.set_xlim(left=0.8)
    ax.grid(axis="y", visible=False)
    R.nums["concentration_kmax"] = conc
    R.nums["best_correction_overall"] = best_c
    R.save(fig, "fig2_concentration", "Hub concentration at the full option set",
           "Dot plot per dataset at max K: how over-picked the busiest option is, for raw cosine with names, raw cosine "
           "with name + definition, and the best overall correction. " + "; ".join(
               f"{DS_LABEL[d]}: {v['raw_name']:.2f} → {v['raw_name_def']:.2f} → {list(v.values())[2]:.2f}" for d, v in conc.items()) + ".",
           "high")

    # fig3: correction leaderboard at K_max (name_def, open encoders)
    t = kt[(kt.option_text == "name_def") & kt.encoder.isin(encs)].copy()
    t["gain_pts"] = pts(t.gain)
    order = t.groupby("correction").gain_pts.mean().sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    rng = np.random.default_rng(0)
    for i, c in enumerate(order.index):
        g = t[t.correction == c]
        ax.scatter(g.gain_pts, i + rng.uniform(-0.18, 0.18, len(g)), s=14, color=GRAY, alpha=0.6, linewidth=0)
        ax.scatter([order[c]], [i], s=90, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5, marker="D")
        sig = int(((g.p_holm < 0.05) & (g.gain > 0)).sum())
        ax.annotate(f"{order[c]:+.1f}  ({sig}/{len(g)} cells sig. better)", (max(order[c], g.gain_pts.max()), i),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([CORR_LABEL[c] for c in order.index])
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("accuracy gain over raw cosine at max K (points)")
    ax.set_title("Centring, centring + IS and Sinkhorn each add about 2.3 points; CSLS does not help")
    ax.text(0, 1.02, f"Diamond = mean; grey dots = each dataset × encoder cell ({len(encs)} open encoders × 4 datasets); name + definition options; 'sig.' = McNemar, Holm-adjusted",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
    ax.grid(axis="y", visible=False)
    xl = ax.get_xlim(); ax.set_xlim(xl[0], xl[1] + (xl[1] - xl[0]) * 0.45)
    R.nums["leaderboard_kmax_name_def"] = {c: round(v, 2) for c, v in order.items()}
    R.save(fig, "fig3_correction_leaderboard", "Accuracy gain of each correction at the full option set",
           "Dot plot of accuracy gain over raw cosine at max K for each correction, mean and per-cell values. "
           + "; ".join(f"{CORR_LABEL[c]} {v:+.1f}" for c, v in order[::-1].items()) + " points.", "high")

    # figD1: heatmap gain per encoder x dataset x correction (name_def, all encoders incl. Arm A)
    allenc = [e for e in OPEN + ARM_A if e in set(kt.encoder)]
    cols = [c for c in order.index[::-1]]
    H = np.full((len(allenc) * len(DS), len(cols)), np.nan)
    ylabels = []
    for i, (e, d) in enumerate([(e, d) for e in allenc for d in DS]):
        ylabels.append(f"{ENC_LABEL[e]} · {DS_LABEL[d]}")
        for j, c in enumerate(cols):
            v = kt[(kt.encoder == e) & (kt.dataset == d) & (kt.option_text == "name_def") & (kt.correction == c)].gain
            if len(v):
                H[i, j] = pts(v.iloc[0])
    lim = np.nanmax(np.abs(H)) if np.isfinite(H).any() else 1
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [VERM, "#f7f7f5", BLUE])
    fig, ax = plt.subplots(figsize=(7.6, 0.27 * len(ylabels) + 1.6))
    im = ax.imshow(H, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if np.isfinite(H[i, j]):
                ax.text(j, i, f"{H[i, j]:+.1f}", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([CORR_LABEL[c] for c in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels, fontsize=7.5)
    for k in range(1, len(allenc)):
        ax.axhline(k * len(DS) - 0.5, color="white", linewidth=2)
    ax.grid(False)
    ax.set_title("Corrections help almost everywhere, but on MASSIVE only centring is reliably safe\n"
                 "(gain over raw cosine at max K, points)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("points (blue = better than raw)")
    R.save(fig, "figD1_gain_heatmap", "Gain over raw cosine at max K, every encoder × dataset",
           "Heatmap with a row per encoder and dataset and a column per correction, cells annotated with the accuracy "
           "gain over raw cosine at max K, name + definition options. Blue cells beat raw, vermillion cells lose to it.", "detail")

    # figD2: raw vs best correction accuracy vs K, small multiples (dataset rows x encoder cols)
    encs_all = [e for e in OPEN + ARM_A if e in set(sc.encoder)]
    fig, axes = plt.subplots(len(DS), len(encs_all), figsize=(1.55 * len(encs_all) + 1, 1.45 * len(DS) + 0.8),
                             sharex=True, sharey="row", squeeze=False)
    for i, d in enumerate(DS):
        for j, e in enumerate(encs_all):
            ax = axes[i, j]
            s = sc[(sc.dataset == d) & (sc.encoder == e) & (sc.option_text == "name_def")]
            b = bg[(bg.dataset == d) & (bg.encoder == e) & (bg.option_text == "name_def")]
            if s.empty or b.empty:
                ax.set_visible(False)
                continue
            r = s[s.correction == "raw"].sort_values("K")
            c = s[s.correction == b.best.iloc[0]].sort_values("K")
            ax.plot(r.K, pts(r.accuracy), color=GRAY, marker="o", markersize=3, linewidth=1.5)
            ax.plot(c.K, pts(c.accuracy), color=BLUE, marker="D", markersize=3, linewidth=1.5)
            ax.set_xscale("log", base=2); ax.set_xticks([8, 32, 128]); ax.set_xticklabels(["8", "32", "128"], fontsize=7)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(ENC_LABEL[e], fontsize=8.5, loc="center", pad=4)
            if j == 0:
                ax.set_ylabel(DS_LABEL[d], fontsize=8.5)
    fig.suptitle("The corrected curve (blue) stays above raw cosine (grey) and the gap widens with K; Gemini on MASSIVE is the exception",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.supxlabel("number of options K (log scale)", fontsize=9); fig.supylabel("accuracy (%)", fontsize=9)
    fig.tight_layout()
    R.save(fig, "figD2_scaling_small_multiples", "Accuracy vs K for every encoder and dataset",
           "Grid of small line charts, a row per dataset and a column per encoder: accuracy against K for raw cosine "
           "(grey) and the best correction (blue). Accuracy falls as K grows; the blue line falls more slowly.", "detail")

    # figD3: option-text effect at K_max (raw and best correction)
    fig, axes = plt.subplots(1, len(DS), figsize=(9.5, 3.0), sharey=False)
    texts = ["name", "name_def", "name_long"]
    for ax, d in zip(axes, DS):
        k = km[km.dataset == d]
        for corr, colr, mk in (("raw", GRAY, "o"), (best_c, BLUE, "D")):
            v = [pts(k[(k.correction == corr) & (k.option_text == t)].accuracy.mean()) for t in texts]
            ax.plot(range(3), v, color=colr, marker=mk)
        ax.set_xticks(range(3)); ax.set_xticklabels(["name", "+short\ndef.", "+long\ndef."], fontsize=8)
        ax.set_title(DS_LABEL[d], fontsize=10, pad=4)
    axes[0].set_ylabel("accuracy at max K (%)")
    axes[-1].plot([], [], color=GRAY, marker="o", label="raw cosine"); axes[-1].plot([], [], color=BLUE, marker="D", label=CORR_LABEL[best_c])
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Definitions in the option text help more than any correction; corrections add on top (except on MASSIVE)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    R.save(fig, "figD3_option_text", "Definitions in the option text help more than any correction; corrections add on top (except on MASSIVE)",
           "Four small line charts, one per dataset: accuracy at max K for three option texts (name only, name with a "
           "short definition, name with a long definition), for raw cosine and the best correction. Mean over open encoders.", "detail")

    # figD4: open vs closed embedding APIs at K_max - raw accuracy and gain
    allk = kt[(kt.option_text == "name_def")]
    g = allk.groupby(["encoder", "correction"]).gain.mean().unstack()
    rawacc = km[(km.correction == "raw") & (km.option_text == "name_def")] if False else None
    k_all = kmax_rows(rows)
    rawacc = (k_all[(k_all.correction == "raw") & (k_all.option_text == "name_def")]
              .groupby("encoder").accuracy.mean())
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ee = [e for e in OPEN + ARM_A if e in g.index]
    best_gain = g.loc[ee].max(axis=1)
    for i, e in enumerate(ee):
        colr = BLUE if e in OPEN else VERM
        ax.scatter(pts(rawacc[e]), pts(best_gain[e]), s=80, color=colr, marker="o" if e in OPEN else "s",
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(ENC_LABEL[e], (pts(rawacc[e]), pts(best_gain[e])), xytext=(6, -12) if e in ("openai-small", "bge-large") else (6, 4), textcoords="offset points", fontsize=8.5)
    ax.scatter([], [], color=BLUE, label="open encoder"); ax.scatter([], [], color=VERM, marker="s", label="closed API (Arm A)")
    ax.legend(fontsize=8.5, loc="best")
    ax.set_xlabel("raw cosine accuracy at max K (%, mean of 4 datasets)")
    ax.set_ylabel("best correction's gain (points)")
    ax.set_title("Weaker encoders gain the most from correction")
    R.nums["encoder_raw_acc_kmax"] = {e: round(pts(rawacc[e]), 2) for e in ee}
    R.nums["encoder_best_gain_kmax"] = {e: round(pts(best_gain[e]), 2) for e in ee}
    R.save(fig, "figD4_encoders", "Raw accuracy and correction gain per encoder",
           "Scatter, one point per encoder: raw cosine accuracy at max K against the best correction's gain, open encoders "
           "as blue circles and closed embedding APIs as vermillion squares. " + "; ".join(
               f"{ENC_LABEL[e]} {pts(rawacc[e]):.1f}% / {pts(best_gain[e]):+.1f}" for e in ee) + ".", "detail")
    return best_c


# ---------------------------------------------------------------- Phase 2
def phase2(R, p2: Path):
    cells = pd.read_csv(p2 / "cells.csv")
    ver = json.loads((p2 / "verdicts.json").read_text())
    R.nums["phase2_verdicts"] = {k: v.get("supported") for k, v in ver.items() if isinstance(v, dict) and "supported" in v}
    c = cells[(cells.option_text == "name_def")]

    # fig4: trade-off on CLINC150 - accuracy vs OOS AUROC, mean over open encoders
    cl = c[(c.dataset == "clinc150") & c.encoder.isin(OPEN)]
    if not cl.empty:
        m = cl.groupby("correction")[["accuracy", "oos_auroc", "busiest_ratio"]].mean()
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        sz = 40 + 60 * (m.busiest_ratio - m.busiest_ratio.min()) / max(float(np.ptp(m.busiest_ratio.to_numpy())), 1e-9)
        for corr, r in m.iterrows():
            colr = GRAY if corr == "raw" else (BLUE if corr == "centring_inverted_softmax" else INK)
            ax.scatter(pts(r.accuracy), r.oos_auroc, s=sz[corr], color=colr, edgecolor="white", linewidth=1.5, zorder=3,
                       marker="o" if corr != "centring_inverted_softmax" else "D")
            ax.annotate(f"{CORR_LABEL[corr]}  (hub ×{r.busiest_ratio:.1f})", (pts(r.accuracy), r.oos_auroc),
                        xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5)
        ax.set_xlabel("in-scope accuracy at K = 150 (%)")
        ax.set_ylabel("out-of-scope detection (AUROC)")
        ax.set_title("Centring + IS detects out-of-scope best; Sinkhorn is most accurate (CLINC150)")
        ax.text(0, 1.02, "CLINC150, name + definition options, mean of the open encoders; marker size and '×' = busiest option's over-pick ratio",
                transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
        xl = ax.get_xlim(); ax.set_xlim(xl[0], xl[1] + (xl[1] - xl[0]) * 0.5)
        R.nums["clinc_tradeoff"] = m.round(4).to_dict("index")
        R.save(fig, "fig4_tradeoff_clinc", "Accuracy vs out-of-scope detection (CLINC150)",
               "Scatter of the 8 corrections on CLINC150 at K=150: in-scope accuracy against out-of-scope AUROC, "
               "labelled with each correction's hub over-pick ratio. " + "; ".join(
                   f"{CORR_LABEL[k]} {pts(v['accuracy']):.1f}% / {v['oos_auroc']:.3f}" for k, v in m.iterrows()) + ".", "high")

    # fig5: H4 - are hub errors confident?
    h = c[(c.correction == "raw") & c.encoder.isin(OPEN)]
    if not h.empty:
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        for i, d in enumerate(DS):
            g = h[h.dataset == d]
            y = len(DS) - 1 - i
            ax.scatter(g.conf_ratio, np.full(len(g), y) + np.linspace(-0.15, 0.15, len(g)), s=60,
                       color=DS_COLOR[d], marker=DS_MARK[d], edgecolor="white", linewidth=1.2, zorder=3)
        ax.axvline(1.0, color=MUTED, linewidth=1)
        ax.axvline(0.9, color=VERM, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(0.9, len(DS) - 0.45, "H4 threshold 0.9 ", color=VERM, fontsize=8.5, ha="right")
        ax.text(1.0, len(DS) - 0.45, " as confident as correct", color=MUTED, fontsize=8.5, ha="left")
        ax.set_yticks(range(len(DS))); ax.set_yticklabels([DS_LABEL[d] for d in reversed(DS)])
        ax.set_xlabel("median confidence of hub-attracted errors ÷ median confidence of correct answers")
        ax.set_title("Hub errors are far less confident than correct answers (H4 not supported)")
        ax.text(0, 1.02, "Raw cosine, temperature-scaled, max K, name + definition; one dot per open encoder",
                transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(DS) - 0.2)
        R.nums["h4_conf_ratio"] = h.groupby("dataset").conf_ratio.describe()[["min", "50%", "max"]].round(3).to_dict("index")
        R.nums["h4_auroc"] = h.groupby("dataset").auroc_correct_vs_hub_err.describe()[["min", "50%", "max"]].round(3).to_dict("index")
        R.save(fig, "fig5_hub_error_confidence", "How confident are hub-attracted errors?",
               "Dot plot per dataset: ratio of the median confidence of errors that land on a hub to that of correct "
               "answers, one dot per open encoder, with the pre-registered 0.9 threshold. " + "; ".join(
                   f"{DS_LABEL[d]} median {v['50%']:.2f}" for d, v in R.nums["h4_conf_ratio"].items()) + ".", "high")

    # figD5: ECE per correction
    e = c[c.encoder.isin(OPEN)].groupby(["correction", "dataset"]).ece_ts.mean().unstack()
    if not e.empty:
        order = e.mean(axis=1).sort_values().index
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        for d in DS:
            if d in e:
                ax.plot(pts(e.loc[order, d]), range(len(order)), linestyle="none", marker=DS_MARK[d], color=DS_COLOR[d],
                        markersize=7, markeredgecolor="white", label=DS_LABEL[d])
        ax.set_yticks(range(len(order))); ax.set_yticklabels([CORR_LABEL[x] for x in order])
        ax.set_xlabel("expected calibration error after temperature scaling (%; lower is better)")
        ax.set_title("Calibration barely depends on the correction")
        ax.legend(fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        ax.grid(axis="y", visible=False)
        R.nums["ece_by_correction"] = pts(e.mean(axis=1)).round(2).to_dict()
        R.save(fig, "figD5_calibration", "Calibration per correction",
               "Dot plot of temperature-scaled expected calibration error per correction, one marker per dataset, mean over "
               "open encoders, name + definition options.", "detail")

    # figD6: OOS absorbed + AUROC gain CIs on CLINC per encoder
    cl = c[(c.dataset == "clinc150")]
    if "auroc_gain" in cl and cl.auroc_gain.notna().any():
        g = cl[cl.correction != "raw"]
        encs = [x for x in OPEN + ARM_A if x in set(g.encoder)]
        corrs = list(g.groupby("correction").auroc_gain.mean().sort_values().index)
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        off = np.linspace(-0.3, 0.3, len(encs))
        for k, en in enumerate(encs):
            s = g[g.encoder == en].set_index("correction").loc[corrs]
            y = np.arange(len(corrs)) + off[k]
            colr = BLUE if en in OPEN else VERM
            ax.errorbar(s.auroc_gain, y, xerr=[s.auroc_gain - s.auroc_gain_lo, s.auroc_gain_hi - s.auroc_gain],
                        fmt="o" if en in OPEN else "s", color=colr, markersize=3.5, elinewidth=1, capsize=0)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_yticks(range(len(corrs))); ax.set_yticklabels([CORR_LABEL[x] for x in corrs])
        ax.set_xlabel("change in OOS AUROC vs raw cosine (95% bootstrap CI)")
        ax.set_title("Most corrections improve out-of-scope detection; whitening does not (CLINC150)")
        ax.errorbar([], [], fmt="o", color=BLUE, label="open encoders"); ax.errorbar([], [], fmt="s", color=VERM, label="closed APIs")
        ax.legend(fontsize=8.5, loc="lower right")
        ax.grid(axis="y", visible=False)
        R.save(fig, "figD6_oos_auroc_gain", "Out-of-scope detection per correction and encoder",
               "Interval plot: change in out-of-scope AUROC relative to raw cosine for each correction, one interval per "
               "encoder, CLINC150 at K=150, name + definition options.", "detail")
        rr = cl[cl.correction == "raw"]
        R.nums["oos_absorbed_raw"] = rr.set_index("encoder")[["oos_absorbed", "oos_absorbed_lo", "oos_absorbed_hi"]].round(4).to_dict("index")


# ---------------------------------------------------------------- Phase 3
def phase3(R, p3: Path):
    if (p3 / "pool.csv").exists():
        pool = pd.read_csv(p3 / "pool.csv")
        pool = pool[pool.encoder.isin(OPEN)]
        # x = requested pool size (the largest request is capped by each dataset's train pool; see PREREGISTRATION H7a)
        gm = pool.groupby(["correction", "dataset", "pool_requested"]).gain.mean().reset_index()
        SHOW = [("centring", BLUE, "o", "-"), ("centring_inverted_softmax", "#E69F00", "^", (0, (4, 1.5))),
                ("sinkhorn", VERM, "s", (0, (4, 1.5, 1, 1.5)))]
        fig, axes = plt.subplots(1, len(DS), figsize=(10.5, 3.4), sharey=False)
        for ax, d in zip(axes, DS):
            s = gm[gm.dataset == d]
            for corr, col, mk, ls in SHOW:
                t = s[s.correction == corr].sort_values("pool_requested")
                ax.plot(t.pool_requested, pts(t.gain), color=col, marker=mk, linestyle=ls, markersize=5,
                        markeredgecolor="white", label=CORR_LABEL[corr] + (" (transductive)" if corr == "sinkhorn" else ""))
            ax.axhline(0, color=MUTED, linewidth=1)
            ax.axvline(1000, color=GRID, linewidth=6, zorder=0)
            ax.set_xscale("log"); ax.set_title(DS_LABEL[d], fontsize=10, pad=4)
            ax.set_xticks([100, 1000, 10000]); ax.set_xticklabels(["100", "1k", "10k"])
        axes[0].set_ylabel("gain over raw (points)")
        axes[0].legend(fontsize=8.5, loc="upper center", ncol=3, bbox_to_anchor=(2.3, -0.22), frameon=False)
        for ax in axes:
            ax.set_xlabel("unlabelled past queries", fontsize=8.5)
        fig.tight_layout()
        fig.suptitle("Centring reaches its full gain with 100 unlabelled queries; centring + IS needs about 1,000",
                     x=0.01, y=1.06, ha="left", fontsize=11, fontweight="bold")
        R.nums["pool_gain_by_size"] = {d: {c: pts(gm[(gm.dataset == d) & (gm.correction == c)].set_index("pool_requested").gain).round(2).to_dict()
                                           for c, *_ in SHOW} for d in DS}
        R.save(fig, "fig6_pool_size", "How much unlabelled traffic is enough?",
               "Four small line charts, one per dataset: gain over raw cosine of centring, centring + inverted softmax and "
               "Sinkhorn against the number of unlabelled past queries (100 to 10,000, log scale). Centring is flat from 100; "
               "centring + IS rises until about 1,000; Sinkhorn is flat because it also uses the test batch. Mean over open "
               "encoders and draws.", "high")
    if (p3 / "online.csv").exists():
        on = pd.read_csv(p3 / "online.csv")
        on = on[on.encoder.isin(OPEN)]
        m = on.groupby(["stream", "correction", "variant"]).accuracy.mean().unstack()
        raw = on[on.correction == "raw"].groupby("stream").accuracy.mean()
        corrs = [x for x in m.loc["drift"].index if x != "raw"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
        for ax, st in zip(axes, ["stationary", "drift"]):
            mm = m.loc[st].loc[corrs]
            y = np.arange(len(corrs))
            ax.scatter(pts(mm["static"]), y + 0.12, color=GRAY, s=50, label="static bank", zorder=3)
            ax.scatter(pts(mm["ema"]), y - 0.12, color=BLUE, s=55, marker="D", label="online (EMA)", zorder=3)
            ax.axvline(pts(raw[st]), color=VERM, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.text(pts(raw[st]), -0.75, " raw", color=VERM, fontsize=8.5, va="center"); ax.set_ylim(-1.0, len(corrs) - 0.5)
            ax.set_title("stationary traffic" if st == "stationary" else "drifting query mix", fontsize=10, pad=4)
            ax.set_yticks(y); ax.set_yticklabels([CORR_LABEL[x] for x in corrs]); ax.grid(axis="y", visible=False)
            ax.set_xlabel("accuracy over the stream (%)")
        axes[0].legend(fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(1.05, -0.22))
        fig.suptitle("Under drift, online centring keeps its gain; online inverted softmax loses it", x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.tight_layout()
        R.nums["online"] = {st: pts(m.loc[st]).round(2).to_dict("index") for st in ["stationary", "drift"]}
        R.nums["online_raw"] = pts(raw).round(2).to_dict()
        R.save(fig, "figD7_online_ema", "Online (EMA) corrections vs a static bank",
               "Two dot plots, stationary and drifting traffic: stream accuracy of each correction with a static bank and "
               "with an online EMA bank, against raw cosine (dashed). Mean over open encoders, datasets and stream seeds.", "detail")
    if (p3 / "coldstart.csv").exists():
        cs = pd.read_csv(p3 / "coldstart.csv")
        cs = cs[cs.encoder.isin(OPEN)]
        m = cs.groupby(["correction", "variant"])[["new_recall", "new_pick_share", "new_true_share", "old_accuracy"]].mean()
        corrs = [x for x in m.index.get_level_values(0).unique() if x != "raw"]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), sharey=True)
        y = np.arange(len(corrs))
        rawr = m.loc[("raw", "warm")]
        for corr_i, corr in enumerate(corrs):
            pass
        axes[0].scatter(pts(m.loc[[(c_, "warm") for c_ in corrs], "new_recall"]), y + 0.12, color=GRAY, s=50, label="all options have traffic")
        axes[0].scatter(pts(m.loc[[(c_, "cold") for c_ in corrs], "new_recall"]), y - 0.12, color=BLUE, s=55, marker="D", label="10 new options, no traffic")
        axes[0].axvline(pts(rawr.new_recall), color=VERM, linestyle=(0, (4, 3)), linewidth=1.2)
        axes[0].set_xlabel("recall on the 10 new options (%)"); axes[0].legend(fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(1.05, -0.2))
        ratio_w = m.loc[[(c_, "warm") for c_ in corrs], "new_pick_share"].values / m.loc[[(c_, "warm") for c_ in corrs], "new_true_share"].values
        ratio_c = m.loc[[(c_, "cold") for c_ in corrs], "new_pick_share"].values / m.loc[[(c_, "cold") for c_ in corrs], "new_true_share"].values
        axes[1].scatter(ratio_w, y + 0.12, color=GRAY, s=50)
        axes[1].scatter(ratio_c, y - 0.12, color=BLUE, s=55, marker="D")
        axes[1].axvline(1, color=MUTED, linewidth=1)
        axes[1].axvline(rawr.new_pick_share / rawr.new_true_share, color=VERM, linestyle=(0, (4, 3)), linewidth=1.2)
        axes[1].set_xlabel("new options' pick share ÷ true share (1 = fair)")
        for ax_ in axes:
            ax_.text(ax_.get_lines()[-1].get_xdata()[0], len(corrs) - 0.45, " raw", color=VERM, fontsize=8.5, va="bottom")
        axes[0].set_ylim(-0.6, len(corrs) - 0.1)
        axes[0].set_yticks(y); axes[0].set_yticklabels([CORR_LABEL[x] for x in corrs])
        for ax in axes:
            ax.grid(axis="y", visible=False)
        fig.suptitle("Cold start: IS-type corrections and CSLS over-pick new options with no traffic; centring stays fair (dashed = raw)", x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.tight_layout()
        R.nums["coldstart"] = m.round(4).reset_index().to_dict("records")
        R.save(fig, "figD8_cold_start", "Cold start: options added with no past traffic",
               "Two dot plots per correction: recall on 10 newly added options and their pick share relative to their true "
               "share, with full traffic (grey) and with no traffic for the new options (blue), against raw cosine (dashed).", "detail")


def phase0(R):
    f = ROOT / "results" / "phase0_pilot_repro" / "k150_bge_large.csv"
    if not f.exists():
        return
    t = pd.read_csv(f).dropna(subset=["acc_pilot"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lo, hi = t[["acc", "acc_pilot"]].min().min() - 1, t[["acc", "acc_pilot"]].max().max() + 1
    ax.plot([lo, hi], [lo, hi], color=GRID, linewidth=6, zorder=0)
    ax.scatter(t.acc_pilot, t.acc, color=BLUE, s=60, edgecolor="white", linewidth=1.5, zorder=3)
    for _, r in t.iterrows():
        ax.annotate(CORR_LABEL.get(r.correction, r.correction), (r.acc_pilot, r.acc), xytext=(6, -3), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("pilot accuracy (%)"); ax.set_ylabel("rebuilt harness accuracy (%)")
    ax.set_title("Phase 0: rebuilt harness vs published pilot", pad=8)
    R.save(fig, "figD0_pilot_reproduction", "Phase 0: rebuilt harness vs published pilot",
           "Scatter of the rebuilt harness's accuracy against the published pilot accuracy for five settings on CLINC150 "
           "with BGE-large at K=150; all points lie on the diagonal (within 0.05 points).", "detail")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true")
    a = ap.parse_args()
    suf = "_rehearsal" if a.rehearsal else ""
    R = Report(ROOT / "results" / f"report{suf}")
    phase0(R)
    p1 = ROOT / "results" / f"phase1{suf}"
    if (p1 / "analysis" / "verdicts.json").exists():
        phase1(R, p1)
    for cand in (f"phase2{suf}", f"phase2{suf}_partial"):
        if (ROOT / "results" / cand / "cells.csv").exists():
            phase2(R, ROOT / "results" / cand)
            break
    p3 = ROOT / "results" / f"phase3{suf}"
    if p3.exists():
        phase3(R, p3)
    R.finish()


if __name__ == "__main__":
    sys.exit(main())
