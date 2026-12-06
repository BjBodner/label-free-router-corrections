"""Draw the paper's main figures into paper/latex/figs/ from results/ and paper/data_*.{csv,json} (read-only).

Names, colours and markers come from make_fig_common.py (one name per method and encoder, as in the text:
centring, centring + IS, Sinkhorn, kNN smoothing, BGE-small, ..., ModernBERT-embed). Okabe-Ito colours mapped by
meaning, direct labels, pdf.fonttype 42 (no Type 3 fonts). Every figure is checked for text outside the saved area
and for text below 7 pt at the width the paper prints it. Run after make_paper_numbers.py:

    C:/Users/user/.venvs/hubness/Scripts/python.exe paper/scripts/make_figures.py

2026-12-04 fixes: per-panel K ticks in fig1_gain_vs_k (each panel ends at its own full set: 150, 77, 64, 60);
unified method and encoder names; fig2 x range covers every point; clipped x labels of fig5_oos_absorbed and
fig6_ema_drift (shorter labels, checked by save()); annotation text at 7 pt or more.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fig_common import (API3, BLACK, BLUE, COLOR, DATASET, DS4, ENCODER, GREY, LINESTYLE, MARKER,  # noqa: E402
                             METHOD, OPEN5, ROOT, VERM, plt, save, style)

R = ROOT / "results"
P = ROOT / "paper"
N = json.loads((P / "numbers.json").read_text(encoding="utf-8"))
style(7.5)
TW = 6.5  # \textwidth in inches
KMAX = {"clinc150": 150, "banking77": 77, "hwu64": 64, "massive_en": 60}
THREE = ["centring", "centring_inverted_softmax", "sinkhorn"]
Z = {"centring": 4, "centring_inverted_softmax": 2, "sinkhorn": 3}


def line(ax, x, y, c, **kw):
    ax.plot(x, y, color=COLOR[c], ls=LINESTYLE[c], lw=1.6, marker=MARKER[c], ms=3, mec="white", mew=0.4,
            zorder=Z.get(c, 3), **kw)


def k_ticks(ax, kmax):
    """Ticks at 8, 16, 32, 64 and the panel's own full set; a label too close to its neighbour is dropped."""
    ks = sorted({8, 16, 32, kmax} | ({64} if kmax >= 64 else set()))
    ax.set_xticks(ks)
    ax.set_xticklabels([("" if i + 1 < len(ks) and ks[i + 1] / k < 1.4 else str(k)) for i, k in enumerate(ks)])
    ax.minorticks_off()


# ---------------------------------------------------------------- fig1_gain_vs_k (old Figure 1; appendix candidate)
lines = json.loads((P / "data_fig1_lines.json").read_text())
fig, axes = plt.subplots(1, 4, figsize=(TW, 2.15), sharey=True, gridspec_kw={"wspace": 0.14})
for ax, d in zip(axes, DS4):
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    for c in THREE:
        g = lines[f"open5|{d}|{c}"]
        ks = sorted(int(k) for k in g)
        assert ks[-1] == KMAX[d], (d, ks)
        line(ax, ks, [g[str(k)] for k in ks], c)
    ax.set_xscale("log", base=2)
    ax.set_xlim(6.8, KMAX[d] * 1.18)
    k_ticks(ax, KMAX[d])
    ax.set_ylim(-3, 5.3)
    ax.set_yticks([-2, 0, 2, 4])
    word, imb = N[f"imbword_{d}_data"], N[f"imb_{d}_data"]
    ax.set_title(f"$\\bf{{{DATASET[d]}}}$ (K\u2264{KMAX[d]})\n{word} \u00b7 {imb:.1f}\u00d7", loc="left",
                 fontsize=7.5, fontweight="bold" if d == "massive_en" else "normal")
axes[0].set_ylabel("Accuracy gain over\nraw cosine (points)")
axes[0].text(KMAX["clinc150"] * 1.1, -0.55, "raw cosine", ha="right", va="top", fontsize=7, color="#666666")
m = axes[3]
for c in THREE:
    y = lines[f"open5|massive_en|{c}"]["60"]
    m.text(68, y, METHOD[c], color=COLOR[c], fontsize=7, va="center")
m.text(7.2, 4.6, "unplanned observation", fontsize=7, style="italic", color="#555555")
fig.text(0.5, -0.06, "Number of options K (log scale)", ha="center", fontsize=7.5)
save(fig, "fig1_gain_vs_k", printed_width_in=TW)

# ---------------------------------------------------------------- fig2: H1/H8 dumbbells (best of 7, pre-registered file)
bg = pd.read_csv(R / "phase1/analysis/best_gap_by_K.csv")
bg = bg[bg.option_text == "name_def"]


def h1_pass(g, tol=0.3):
    return all(g[i + 1] >= g[i] - tol for i in range(len(g) - 1)) and g[-1] > g[0]


encs = OPEN5 + API3
allg = [x * 100 for gs in bg[bg.encoder.isin(encs)].gaps for x in json.loads(gs)]
fig, axes = plt.subplots(1, 4, figsize=(TW - 0.2, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, d in zip(axes, DS4):
    for i, e in enumerate(encs):
        r = bg[(bg.dataset == d) & (bg.encoder == e)].iloc[0]
        g = [x * 100 for x in json.loads(r.gaps)]
        ok = h1_pass(g)
        y = len(encs) - 1 - i
        ax.plot([g[0], g[-1]], [y, y], color="#BBBBBB", lw=1.2, zorder=1)
        ax.scatter([g[0]], [y], s=12, color="#666666", zorder=2)
        ax.scatter([g[-1]], [y], s=22, facecolor=BLACK if ok else "white", edgecolor=BLACK, lw=0.8, zorder=3)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.axhline(len(API3) - 0.5, color="#DDDDDD", lw=0.6)
    ax.set_title(DATASET[d], fontsize=7.5, loc="left", fontweight="bold")
    ax.set_xlim(min(allg) - 0.6, max(allg) + 0.6)
axes[0].set_yticks(range(len(encs)))
axes[0].set_yticklabels([ENCODER[e] for e in encs[::-1]])
for i, e in enumerate(encs):
    n = sum(h1_pass([x * 100 for x in json.loads(bg[(bg.dataset == d) & (bg.encoder == e)].iloc[0].gaps)]) for d in DS4)
    axes[3].text(max(allg) + 1.0, len(encs) - 1 - i, f"{n}/4", fontsize=7, va="center")
fig.text(0.5, -0.04, "Gain of the best correction over raw cosine (points): grey dot K = 8, black dot full set "
         "(hollow: fails the pre-registered rule)", ha="center", fontsize=7)
save(fig, "fig2_h1_dumbbells", printed_width_in=TW)

# ---------------------------------------------------------------- fig3: concentration vs chance (An2)
an2 = pd.read_csv(P / "data_an2_chance.csv")
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, d in zip(axes, ["clinc150", "banking77"]):
    a = an2[an2.dataset == d].sort_values("K")
    ax.plot(a.K, a.observed, color=BLACK, marker="o", ms=3, lw=1.4)
    ax.plot(a.K, a["null"], color=GREY, ls="--", lw=1.2)
    ax.set_xscale("log", base=2)
    k_ticks(ax, int(a.K.max()))
    ax.set_title(DATASET[d], loc="left", fontsize=7.5, fontweight="bold")
    ax.text(a.K.iloc[-1], a.observed.iloc[-1] + 0.12, "observed", ha="right", fontsize=7)
    ax.text(a.K.iloc[-1], a["null"].iloc[-1] - 0.12, "chance", ha="right", va="top", fontsize=7, color="#666666")
axes[0].set_ylabel("Busiest option's picks\n\u00f7 fair share")
fig.text(0.5, -0.06, "Number of options K (log scale)", ha="center", fontsize=7.5)
save(fig, "fig3_concentration_chance", printed_width_in=0.55 * TW)

# ---------------------------------------------------------------- fig4: dot strip, 7 corrections x 20 open pairs
kt = pd.read_csv(R / "phase1/analysis/kmax_tests.csv")
kt = kt[(kt.option_text == "name_def") & kt.encoder.isin(OPEN5)]
order = kt.groupby("correction").gain.mean().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for i, c in enumerate(order):
    x = kt[kt.correction == c]
    other, mas = x[x.dataset != "massive_en"], x[x.dataset == "massive_en"]
    jit = np.linspace(-0.18, 0.18, len(other))
    ax.scatter(other.gain * 100, i + jit, s=9, facecolor="none", edgecolor="#AAAAAA", lw=0.6)
    ax.scatter(mas.gain * 100, [i] * len(mas), s=11, color=BLACK, zorder=3)
    ax.scatter([x.gain.mean() * 100], [i], marker="D", s=22, color=BLUE if c == "centring" else "#555555", zorder=4)
    nw = int(((x.p_holm < .05) & (x.gain < 0)).sum())
    wst = x.gain.min() * 100
    wtxt = f"{wst:+.1f}".replace("-", "\u2212") if abs(wst) >= 0.05 else "0.0"
    ax.text(9.3, i, f"{nw}/20 \u00b7 {wtxt}", fontsize=7, va="center")
ax.axvline(0, color=GREY, lw=0.7)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([METHOD[c] for c in order])
ax.set_xlim(-6.5, 9)
ax.set_xlabel("Gain over raw cosine at the full option set (points)")
ax.text(9.3, len(order) - 0.35, "worse \u00b7 worst", fontsize=7, va="bottom")
ax.text(-6.3, len(order) - 0.35, "\u25cf MASSIVE  \u25cb other datasets  \u25c6 mean", fontsize=7, va="bottom")
save(fig, "fig4_league_strip", printed_width_in=0.7 * TW)

# ---------------------------------------------------------------- fig5: OOS absorbed by the top-10 hubs (CLINC150)
kn = json.loads((R / "report/key_numbers.json").read_text())["oos_absorbed_raw"]
fig, ax = plt.subplots(figsize=(3.1, 1.95))
encs = sorted(OPEN5, key=lambda e: kn[e]["oos_absorbed"]) + sorted(API3, key=lambda e: kn[e]["oos_absorbed"])
for i, e in enumerate(encs):
    v = kn[e]
    col = BLACK if e in OPEN5 else "#888888"
    ax.plot([v["oos_absorbed_lo"] * 100, v["oos_absorbed_hi"] * 100], [i, i], color=col, lw=1.2)
    ax.scatter([v["oos_absorbed"] * 100], [i], color=col, s=14, zorder=3)
ax.axvline(100 * 10 / 150, color=VERM, lw=0.9, ls="--")
ax.text(100 * 10 / 150 + 0.2, len(encs) - 0.4, "pre-registered bar (10/150)", fontsize=7, color=VERM)
ax.axhline(len(OPEN5) - 0.5, color="#DDDDDD", lw=0.6)
ax.set_yticks(range(len(encs)))
ax.set_yticklabels([ENCODER[e] for e in encs])
ax.set_xlabel("OOS queries picked onto the 10 busiest options (%)")
save(fig, "fig5_oos_absorbed", printed_width_in=0.55 * TW)

# ---------------------------------------------------------------- fig6: EMA minus static under drift
ema = pd.read_csv(P / "data_fig6_ema.csv")
cs = ["centring", "option_prior", "inverted_softmax", "centring_inverted_softmax"]
fig, ax = plt.subplots(figsize=(3.0, 1.75))
ax.axvspan(-3, -0.5, color="#EEEEEE", zorder=0)
ax.text(-2.9, len(cs) - 0.45, "fails non-inferiority (< \u22120.5)", fontsize=7, color="#555555")
for i, c in enumerate(cs):
    x = ema[ema.correction == c]
    ax.scatter(x.ema_minus_static, [i] * len(x), s=12, facecolor="none", edgecolor="#555555", lw=0.7)
    ax.plot([x.ema_minus_static.mean()] * 2, [i - 0.25, i + 0.25], color=BLUE if c == "centring" else BLACK, lw=2)
ax.axvline(0, color=GREY, lw=0.7)
ax.set_yticks(range(len(cs)))
ax.set_yticklabels([METHOD[c] for c in cs])
ax.set_xlim(-3, 0.8)
ax.set_xlabel("Online (EMA) minus static-bank accuracy\non the drift stream (points)")
save(fig, "fig6_ema_drift", printed_width_in=0.55 * TW)

# ---------------------------------------------------------------- fig7: gain vs bank size (H7a)
pp = P / "data_fig6_pool.csv"
if pp.exists():
    po = pd.read_csv(pp)
    fig, axes = plt.subplots(1, 4, figsize=(TW, 1.95), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, d in zip(axes, DS4):
        ax.axhline(0, color=GREY, lw=0.8, zorder=1)
        for c in THREE:
            x = po[(po.dataset == d) & (po.correction == c)].sort_values("pool_requested")
            line(ax, x.pool_requested, x.gain, c)
        ax.set_xscale("log")
        ax.set_xticks([100, 1000, 10000])
        ax.set_xticklabels(["100", "1k", "10k"])
        ax.set_title(DATASET[d], loc="left", fontsize=7.5, fontweight="bold")
    axes[0].set_ylabel("Gain over raw\ncosine (points)")
    m = axes[3]
    for c in THREE:
        y = po[(po.dataset == "massive_en") & (po.correction == c)].sort_values("pool_requested").gain.iloc[-1]
        m.text(m.get_xlim()[1] * 1.05, y, METHOD[c], color=COLOR[c], fontsize=7, va="center")
    fig.text(0.5, -0.07, "Unlabelled past queries in the bank (log scale)", ha="center", fontsize=7.5)
    save(fig, "fig7_pool_size", printed_width_in=TW)

print("figures written")
