"""Progression plots for the Phase 0 iterations (re-run after every iteration).

    python scripts/progress_plots.py [out_dir]

Reads results/progress/pilot_ledger.csv (+ cached embeddings for the pick-distribution
panel). Writes five PNGs: two high-level (gate tracker, scaling with K) and three
low-level (pick concentration now, harm and OOS now, low-level metrics per iteration).
Okabe-Ito hues, fixed per correction; every series is direct-labelled.
"""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ORDER = ["raw", "centring", "option_prior", "csls", "inverted_softmax"]
NAME = {"raw": "raw cosine", "centring": "centring", "option_prior": "option prior",
        "csls": "CSLS", "inverted_softmax": "inverted softmax"}
COLOR = {"raw": "#7A7A7A", "inverted_softmax": "#0072B2", "csls": "#D55E00",
         "centring": "#009E73", "option_prior": "#CC79A7"}
INK, MUTED, GRID = "#1F1F1F", "#6B6B6B", "#E6E6E6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 10.5, "axes.titleweight": "bold",
})


def title(fig, head, sub):
    fig.text(0.01, 1.09, head, ha="left", va="bottom", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 1.025, sub, ha="left", va="bottom", fontsize=9.5, color=MUTED)


def label_right(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=8.5, color=INK, annotation_clip=False)
    ax.plot([], [], color=color)


def spread(ys, min_gap):
    """Nudge label positions apart so direct labels never collide."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out - (out.mean() - np.mean(ys))   # keep the label block centred on the points


def fig_gate(L, out):
    g = L[(L.encoder == "bge-large") & (L.K == 150)]
    its = sorted(g.iteration.unique())
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhspan(-0.5, 0.5, color="#0072B2", alpha=0.08, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.text(its[0] - 0.15, 0.62, "gate: within ±0.5 points", fontsize=8.5, color=MUTED)
    ends = []
    for c in ORDER:
        s = g[g.correction == c].sort_values("iteration")
        ax.plot(s.iteration, s.dev_from_target_pts, color=COLOR[c], lw=2, marker="o", ms=6,
                mec="white", mew=1.5, zorder=3)
        ends.append((c, s.dev_from_target_pts.iloc[-1]))
    ys = spread([e[1] for e in ends], 0.19)
    for (c, _), y in zip(ends, ys):
        ax.annotate(NAME[c], (its[-1], y), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    ax.set_xticks(its, [f"iter {i}" for i in its])
    ax.set_ylabel("rebuild − proposal (accuracy points)")
    ax.set_xlim(its[0] - 0.2, its[-1] + 0.2)
    passed = [i for i in its if (g[g.iteration == i].dev_from_target_pts.abs() <= 0.5).all()]
    head = (f"Reproduction gate passed at iteration {passed[0]}" if passed
            else "Reproduction gate not yet passed")
    title(fig, head, "BGE-large, CLINC150, K = 150: gap to the proposal's pilot numbers per correction")
    fig.savefig(out / "1_gate_tracker.png")
    plt.close(fig)


def fig_scaling(L, out, it):
    g = L[(L.iteration == it) & L.bank_size.isna()] if "bank_size" in L else L[L.iteration == it]
    encs = [e for e in ["bge-large", "bge-small"] if e in set(g.encoder)]
    fig, axes = plt.subplots(1, len(encs), figsize=(4.1 * len(encs), 3.6), sharey=True, squeeze=False)
    for ax, enc in zip(axes[0], encs):
        h = g[g.encoder == enc]
        for c in ["raw", "inverted_softmax"]:
            s = h[h.correction == c].sort_values("K")
            ax.plot(s.K, s.acc * 100, color=COLOR[c], lw=2, marker="o", ms=6, mec="white", mew=1.5)
            ax.annotate(NAME[c], (s.K.iloc[-1], s.acc.iloc[-1] * 100), xytext=(10, 0), va="center",
                        textcoords="offset points", fontsize=8.5, color=INK)
        r = h[h.correction == "raw"].set_index("K").acc
        b = h[h.correction == "inverted_softmax"].set_index("K").acc
        for K in r.index:
            ax.annotate(f"+{(b[K] - r[K]) * 100:.1f}", (K, b[K] * 100), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8.5, color="#0072B2", fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks(sorted(r.index), [str(k) for k in sorted(r.index)])
        ax.minorticks_off()
        ax.set_xlabel("number of options K (log scale)")
        ax.set_title(enc, loc="left")
        ax.set_xlim(6, 420)
    axes[0][0].set_ylabel("in-scope test accuracy (%)")
    title(fig, "Correcting hub options pays more as the option set grows",
          f"Iteration {it}; blue numbers = points gained by inverted softmax over raw cosine (mean of 30 subsets; K = 150 is the full set)")
    fig.savefig(out / "2_scaling_with_K.png")
    plt.close(fig)


def _picks(it):
    """Per-option pick counts at K = 150 for raw and inverted softmax, from cached embeddings."""
    from hubopt import corrections as C, data, encoders
    sys.path.insert(0, str(ROOT / "scripts"))
    from pilot_ledger import ITERATIONS
    _, prefix, form, _ = ITERATIONS[it]
    ds = data.load("clinc150")
    E = {p: encoders.encode("bge-large", ds.parts[p].texts, "query", f"clinc150__{p}", prefix_override=prefix)
         for p in ("test", "bank")}
    opts = ds.option_names if form == "spaces" else [n.replace(" ", "_") for n in ds.option_names]
    O = encoders.encode("bge-large", opts, "option", f"clinc150__options_{form}", prefix_override="")
    return {c: np.bincount(C.apply(c, E["test"], O, E["bank"], **({"beta": 20} if c == "inverted_softmax" else {})).argmax(1),
                           minlength=len(O)) for c in ["raw", "inverted_softmax"]}


def fig_concentration(L, out, it):
    g = L[(L.iteration == it) & (L.encoder == "bge-large") & (L.K == 150)].set_index("correction")
    picks = _picks(it)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.7), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.55})
    for c in ["raw", "inverted_softmax"]:
        s = np.sort(picks[c])[::-1]
        a1.plot(np.arange(1, len(s) + 1), s, color=COLOR[c], lw=2)
        a1.annotate(f"{NAME[c]}: busiest {s[0]}", (1, s[0]), xytext=(8, 0), textcoords="offset points",
                    fontsize=8.5, color=INK, va="center")
    a1.axhline(30, color=MUTED, lw=1, ls=(0, (4, 3)))
    a1.annotate("true count per option = 30", (150, 30), xytext=(-4, 5), textcoords="offset points",
                ha="right", fontsize=8.5, color=MUTED)
    a1.set_xlabel("options, sorted from most to least picked")
    a1.set_ylabel("times picked (4,500 test queries)")
    a1.set_title("Pick distribution", loc="left")
    a1.set_xlim(0, 152)
    ys = np.arange(len(ORDER))
    vals = [g.loc[c, "top_err_share"] * 100 for c in ORDER]
    a2.barh(ys, vals, color=[COLOR[c] for c in ORDER], height=0.62, edgecolor="white", linewidth=2)
    for y, v, c in zip(ys, vals, ORDER):
        a2.annotate(f"{v:.1f}%", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)
    a2.axvline(10 / 150 * 100, color=MUTED, lw=1, ls=(0, (4, 3)))
    a2.annotate("even share 6.7%", (10 / 150 * 100, -0.62), xytext=(4, 0), textcoords="offset points",
                fontsize=8.5, color=MUTED, va="center")
    a2.set_yticks(ys, [NAME[c] for c in ORDER])
    a2.set_ylim(len(ORDER) - 0.5, -0.9)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("share of all errors landing on the 10 busiest options (%)")
    a2.set_title("Error concentration", loc="left")
    a2.set_xlim(0, max(vals) * 1.25)
    title(fig, "Hubs soak up errors; inverted softmax flattens them most",
          f"Iteration {it}, BGE-large, CLINC150, K = 150")
    fig.savefig(out / "3_hub_concentration.png")
    plt.close(fig)


def fig_harm(L, out, it):
    g = L[(L.iteration == it) & (L.encoder == "bge-large") & (L.K == 150)].set_index("correction")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, gridspec_kw={"wspace": 0.3})
    ys = np.arange(len(ORDER))
    panels = [("oos_auroc", "OOS detection (AUROC)", 1, "{:.3f}", "higher is better"),
              ("oos_absorbed", "OOS absorbed by 10 busiest (%)", 100, "{:.1f}", "lower is better"),
              ("ece", "calibration error, ECE (%)", 100, "{:.1f}", "lower is better, after temperature scaling")]
    for ax, (col, lab, k, fmt, note) in zip(axes, panels):
        v = np.array([g.loc[c, col] * k for c in ORDER])
        ax.hlines(ys, v.min() - (v.max() - v.min()) * 0.4, v, color=GRID, lw=2)
        ax.scatter(v, ys, s=70, c=[COLOR[c] for c in ORDER], edgecolors="white", linewidths=1.5, zorder=3)
        for y, x in zip(ys, v):
            ax.annotate(fmt.format(x), (x, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5)
        ax.set_title(lab, loc="left", fontsize=9.5)
        ax.set_xlabel(note, color=MUTED, fontsize=8.5)
        ax.grid(axis="y", visible=False)
        pad = (v.max() - v.min()) * 0.45
        ax.set_xlim(v.min() - pad, v.max() + pad)
    axes[0].set_yticks(ys, [NAME[c] for c in ORDER])
    axes[0].invert_yaxis()
    h4 = g.loc["raw"]
    title(fig, "No single correction wins on accuracy, OOS detection and calibration together",
          f"Iteration {it}, BGE-large, CLINC150, K = 150. H4 check (raw): hub errors are given "
          f"{h4.conf_hub_errors:.2f} confidence on average vs {h4.conf_correct:.2f} for correct answers")
    fig.savefig(out / "4_harm_and_oos.png")
    plt.close(fig)


def fig_lowlevel_progress(L, out):
    g = L[(L.encoder == "bge-large") & (L.K == 150)]
    its = sorted(g.iteration.unique())
    metrics = [("acc", "accuracy (%)", 100), ("busiest_picks", "busiest option's picks (true 30)", 1),
               ("top_err_share", "errors on 10 busiest (%)", 100), ("oos_auroc", "OOS AUROC", 1)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (col, lab, k) in zip(axes, metrics):
        for c in ORDER:
            s = g[g.correction == c].sort_values("iteration")
            ax.plot(s.iteration, s[col] * k, color=COLOR[c], lw=2, marker="o", ms=5, mec="white", mew=1.2)
        ax.set_xticks(its, [str(i) for i in its])
        ax.set_xlabel("iteration")
        ax.set_title(lab, loc="left", fontsize=9.5)
    last = g[g.iteration == its[-1]].set_index("correction")
    ys = spread([last.loc[c, "oos_auroc"] for c in ORDER], 0.0045)
    for c, y in zip(ORDER, ys):
        axes[-1].annotate(NAME[c], (its[-1], y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5)
    axes[-1].set_xlim(its[0] - 0.2, its[-1] + 0.2)
    title(fig, "Low-level metrics per iteration: the ranking of corrections is stable",
          "BGE-large, CLINC150, K = 150; iterations change only the pilot's unknown text-formatting details")
    fig.savefig(out / "5_lowlevel_by_iteration.png")
    plt.close(fig)


def fig_llm_cost(out):
    f = ROOT / "results" / "progress" / "llm_calls.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)
    probes = c[c.purpose == "one-line JSON probe"].reset_index(drop=True)
    labels = [("plain claude -p" if s.startswith("plain") else "isolated") + f", {m}" for s, m in zip(probes.setting, probes.model)]
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ys = np.arange(len(probes))
    cols = ["#D55E00" if s.startswith("plain") else "#0072B2" for s in probes.setting]
    ax.barh(ys, probes.context_tokens, color=cols, height=0.55, edgecolor="white", linewidth=2)
    for y, (t, usd) in enumerate(zip(probes.context_tokens, probes.cost_usd)):
        ax.annotate(f"{int(t):,} tokens, ${usd:.4f}", (t, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(300, 3e6)
    ax.set_yticks(ys, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("context tokens sent for a one-line answer (log scale)")
    ratio = probes.context_tokens.max() / probes.context_tokens.min()
    defs = c[c.purpose.str.startswith("definitions")].cost_usd.sum()
    title(fig, f"Isolating headless calls cut context about {ratio:.0f}x",
          f"Same one-line request; isolation = strict MCP, no skills, no settings, empty cwd. All 351 definitions then cost ${defs:.2f}")
    fig.savefig(out / "6_llm_call_cost.png")
    plt.close(fig)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("HUBOPT_REPORT_DIR", ROOT / "results" / "progress")) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(ROOT / "results" / "progress" / "pilot_ledger.csv")
    cur = int(L.iteration.max())
    fig_gate(L, out)
    fig_scaling(L, out, cur)
    fig_concentration(L, out, cur)
    fig_harm(L, out, cur)
    fig_lowlevel_progress(L, out)
    fig_llm_cost(out)
    print(sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
