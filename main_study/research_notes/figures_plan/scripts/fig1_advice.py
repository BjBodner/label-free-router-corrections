"""Figure 1 (v3): what to use, per model category - a bubble verdict matrix with the advice on top.

One bubble per (technique, column): area ~ |mean gain over raw| at the full option set (cap 14 points, capped bubbles
get a dashed outer ring). Gains: category colour; solid fill = test split, light tint fill + coloured edge = dev split.
Losses: warm-grey outline only. Non-winning gains are drawn lighter so the winners carry the page.

Verdict rule (review round 2):
- columns with >= 5 models: winner = highest mean whose model-cluster bootstrap 95% CI is above 0 and mean >= 1 point;
  tie = paired model-cluster CI of the difference to the winner includes 0 (and mean >= 0.5);
- columns with < 5 models (a CI over 3-4 clusters is not meaningful): winner = highest mean with every model's mean
  gain > 0 and mean >= 1 point; tie = within 1 point of the winner with every model gaining.
- no winner -> "no reliable gain". Ties of several prior-aware rows -> "any + prior correction".
Caveats: balancing corrections "if traffic is even" (Fig 3); prior-aware ones "if traffic matches the train prior"
("+ prior" = train-split label frequencies).

Columns are separate populations with their own chips. Round 3: the 2026 open-embedder dev column is drawn
entirely in ONE implementation, probability space (hub-options scripts/score_embed_all_methods.py: softmax(S/T), the
decision-model METHODS), read from hub-options results/embed_dev/embed_all_methods.csv + embed_all_methods_topic.csv
(common.load_prob_2026). The embedding-space-only rows (centring, whitening, centring + IS, prototype refinement) were
not run there and show a dash. The consolidated table mixes the two implementations for this column (classic rows
from dev2026_intent/topic), which made the '+ prior' increments look larger than they are.
Excluded: EmbeddingGemma-2 on BANKING77 (dev), likely train contamination (common.EXCLUDED_NOTE).
Other columns: results/consolidated/all_results_long.csv (e42b70a), rows with full_K == True.
The full dot-strip distribution behind each bubble is the appendix version (scripts/fig1_advice_v1.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from common import (APIDEV, CAT, EXCLUDED_NOTE, FONT_MIN, INK, INK2, LOSS, cluster_boot, fmt_pts, load_long_merged,
                    load_prob_2026, save, style, tint, version_arg)

ROWS = [  # (group, technique, label, exploratory?)
    ("ON ANY MODEL'S SCORES", "option_prior", "Option prior", False),
    ("ON ANY MODEL'S SCORES", "csls", "CSLS", False),
    ("ON ANY MODEL'S SCORES", "inverted_softmax", "Inverted softmax", False),
    ("ON ANY MODEL'S SCORES", "sinkhorn", "Sinkhorn", False),
    ("ON ANY MODEL'S SCORES", "knn_smooth", "kNN smoothing", True),
    ("ON ANY MODEL'S SCORES", "t3a", "Template adj. (T3A)", True),   # X5 (2026-12-05); not run on 2026 encoders
    ("ON ANY MODEL'S SCORES", "em_prior", "EM prior estimate", True),
    ("EMBEDDINGS ONLY", "centring", "Centring", False),
    ("EMBEDDINGS ONLY", "whitening", "Whitening", False),
    ("EMBEDDINGS ONLY", "centring_inverted_softmax", "Centring + inv. softmax", False),
    ("EMBEDDINGS ONLY", "proto_refine", "Prototype refinement", True),
    ("WITH THE LABEL PRIOR", "raw+prior", "Raw + prior", True),
    ("WITH THE LABEL PRIOR", "inverted_softmax+prior", "Inverted softmax + prior", True),
    ("WITH THE LABEL PRIOR", "sinkhorn+prior", "Sinkhorn + prior", True),
    ("WITH THE LABEL PRIOR", "knn_smooth+prior", "kNN smoothing + prior", True),
    ("WITH THE LABEL PRIOR", "t3a+prior", "T3A + prior", True),   # decision models only
]
EMB_ONLY = {"centring", "whitening", "centring_inverted_softmax", "proto_refine"}
COLS = [  # key, category, chip text, split line
    ("emb_open_test", "Embedding (open)", "Open\nembedders\n2025", "test split"),
    ("emb_open_dev", "Embedding (open)", "Open\nembedders\n2026", "dev split\nprob. space"),
    ("emb_api", "Embedding (API)", "API\nembedders", "test split"),
    ("dec_open", "Decision model (open weights)", "Open\ndecision\n≤ 4B", "dev split"),
    ("dec_api", "Decision model (API)", "API\ndecision\nmodels", "dev split"),
]
LIGHT = {"Embedding (API)", "Decision model (API)", "Decision model (open weights)"}  # ink text: white < 4.5:1
SIZE_PER_PT = 30.0
CAP = 14.0
MIN_CLUSTERS = 5


def column_cells(d: pd.DataFrame, key: str, p26: pd.DataFrame) -> pd.DataFrame:
    f = d[d["full_K"] & (d["technique"] != "raw")]
    if key == "emb_open_test":
        c = f[(f["type"] == "Embedding (open)") & (f["split"] == "test")]
    elif key == "emb_open_dev":
        c = p26[p26["technique"] != "raw"]
    elif key == "emb_api":
        c = f[f["type"] == "Embedding (API)"]
    elif key == "dec_open":
        c = f[(f["type"] == "Decision model (open weights)") & (f["split"] == "dev (full)")]
    else:
        c = f[f["type"] == "Decision model (API)"]
        keep = c[c["technique"] == "knn_smooth+prior"][["model", "dataset"]].drop_duplicates()
        c = c.merge(keep, on=["model", "dataset"])
    return c


def verdicts(cells: pd.DataFrame):
    stats = {}
    for _, t, _, _ in ROWS:
        ct = cells[cells["technique"] == t]
        if ct.empty:
            continue
        m, lo, hi = cluster_boot(ct)
        pm = ct.groupby("model")["gain_pts"].mean()
        stats[t] = {"mean": m, "lo": lo, "hi": hi, "n_cells": int(len(ct)), "n_gain": int((ct["gain_pts"] > 0).sum()),
                    "n_models": int(ct["model"].nunique()), "n_models_gain": int((pm > 0).sum()),
                    "n_datasets": int(ct["dataset"].nunique())}
    n_models = max(v["n_models"] for v in stats.values())
    big = n_models >= MIN_CLUSTERS

    def ok(t):
        s = stats[t]
        return s["mean"] >= 1.0 and ((s["lo"] > 0) if big else (s["n_models_gain"] == s["n_models"]))

    order = sorted(stats, key=lambda k: -stats[k]["mean"])
    best = order[0]
    has_winner = ok(best)
    ties = []
    if has_winner:
        wb = cells[cells["technique"] == best].groupby("model")["gain_pts"].mean()
        for t in order[1:]:
            ot = cells[cells["technique"] == t].groupby("model")["gain_pts"].mean()
            common = wb.index.intersection(ot.index)
            diff = pd.DataFrame({"model": common, "gain_pts": (ot[common] - wb[common]).to_numpy()})
            dm, dlo, dhi = cluster_boot(diff)
            stats[t]["diff_to_best"] = [dm, dlo, dhi]
            tied = (dhi >= 0 and stats[t]["mean"] >= 0.5) if big else (dm > -1.0 and ok(t))
            if tied:
                ties.append(t)
    return stats, best, has_winner, ties, n_models


def build(version: str):
    style()
    d = load_long_merged()
    p26 = load_prob_2026()
    ys, groups, y, prev = [], [], 0.0, None
    for g, *_ in ROWS:
        if prev is not None and g != prev:
            y += 0.55
        ys.append(y)
        groups.append(g)
        prev = g
        y += 1.0
    ys = np.array(ys)
    xs = np.arange(len(COLS)) * 1.0
    TOP = -7.45   # chip top (data units, y grows downward)

    fig, ax = plt.subplots(figsize=(6.45, 6.75))
    fig.subplots_adjust(left=0.285, right=0.975, top=0.985, bottom=0.075)
    values = {}
    wos = pd.read_csv(APIDEV / "wos_test_confirm.csv").set_index("method")
    wos_knn = 100 * float(wos.loc["knn_smooth+prior", "diff"])

    # verdict band
    ax.add_patch(Rectangle((-0.55, -3.85), len(COLS) + 0.1, 2.85, facecolor="#f2f2f2", edgecolor="none",
                           zorder=0, clip_on=False))
    for xi, (key, cat, chiptxt, split) in zip(xs, COLS):
        col = CAT[cat]
        cells = column_cells(d, key, p26)
        dev = split.startswith("dev")
        stats, best, has_winner, ties, n_models = verdicts(cells)
        worst = min(stats, key=lambda k: stats[k]["mean"])
        prior_ties = [t for t in [best] + ties if t.endswith("+prior")]
        for (g, t, lab, expl), yy in zip(ROWS, ys):
            if t not in stats:
                applicable = not (t in EMB_ONLY and cat.startswith("Decision"))
                if applicable:
                    ax.plot([xi - 0.06, xi + 0.06], [yy, yy], color="#c8c8c8", lw=1.0)
                continue
            m = stats[t]["mean"]
            a = SIZE_PER_PT * min(abs(m), CAP)
            win = has_winner and t == best
            if abs(m) < 0.5:
                ax.scatter([xi], [yy], s=6, color="#b0b0b0", zorder=3)
            elif m < 0:
                ax.scatter([xi], [yy], s=a, facecolor="none", edgecolor=LOSS, lw=1.0, zorder=3)
            else:
                strong = win or t in ties
                if dev:
                    ax.scatter([xi], [yy], s=a, facecolor=tint(col, 0.35 if strong else 0.2),
                               edgecolor=col if strong else tint(col, 0.6), lw=1.3, zorder=3)
                else:
                    ax.scatter([xi], [yy], s=a, facecolor=col, edgecolor="none",
                               zorder=3)
            r0 = np.sqrt(a / np.pi)
            if abs(m) > CAP:
                ax.scatter([xi], [yy], s=np.pi * (r0 + 2.2) ** 2, facecolor="none",
                           edgecolor=LOSS if m < 0 else col, lw=0.7, ls=(0, (2, 1.5)), zorder=3)
            if win:
                ax.scatter([xi], [yy], s=np.pi * (r0 + 3.0) ** 2, facecolor="none", edgecolor=INK, lw=1.8, zorder=4)
                ax.text(xi + 0.2, yy - 0.08, fmt_pts(m), fontsize=8.6, fontweight="bold", color=INK, va="center",
                        ha="left", zorder=5)
                ax.text(xi + 0.2, yy + 0.38, f"gains {stats[t]['n_gain']}/{stats[t]['n_cells']}", fontsize=FONT_MIN,
                        color=INK2, va="center", ha="left", zorder=5)
            elif t in ties:
                ax.scatter([xi], [yy], s=np.pi * (r0 + 2.4) ** 2, facecolor="none", edgecolor=INK, lw=0.7, zorder=4)
            if t == worst and m < -5:
                ax.text(xi + 0.2, yy, fmt_pts(m), fontsize=7.0, color=LOSS, va="center", ha="left",
                        fontweight="bold", zorder=5)
        # header chip + subtitle
        tc = INK if cat in LIGHT else "white"
        ax.add_patch(FancyBboxPatch((xi - 0.46, TOP), 0.92, 1.6, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=col, edgecolor="none", clip_on=False, zorder=5))
        ax.text(xi, TOP + 0.8, chiptxt, ha="center", va="center", color=tc, fontsize=6.9, fontweight="bold",
                linespacing=1.0, zorder=6)
        n_ds = max(v["n_datasets"] for v in stats.values())
        ax.text(xi, TOP + 1.75, f"{n_models} models\n{n_ds} datasets\n{split}", ha="center", va="top",
                fontsize=FONT_MIN, color=INK2, linespacing=1.1)
        # verdict
        note = ""
        if has_winner:
            if len(prior_ties) >= 2:
                verdict = "Any\n+ prior"
            else:
                lab_best = [r[2] for r in ROWS if r[1] == best][0]
                verdict = {"kNN smoothing": "kNN\nsmoothing", "Sinkhorn + prior": "Sinkhorn\n+ prior",
                           "kNN smoothing + prior": "kNN smoothing\n+ prior",
                           "Inverted softmax + prior": "Inv. softmax\n+ prior",
                           "Template adj. (T3A)": "Template\nadj. (T3A)"}.get(lab_best, lab_best)
            eff = fmt_pts(stats[best]["mean"]) + " points"
            note = (f"{eff}\nif traffic\nmatches the\ntrain prior" if best.endswith("+prior")
                    else f"{eff}\nif traffic\nis even")
            if key in ("emb_open_test", "emb_api"):
                note = f"{eff}\nif traffic is\neven; + prior\nnot run"
        else:
            verdict = "No gain\n≥ 1 point"
            if key == "dec_api":
                note = f"WoS test, 3 APIs:\n{fmt_pts(wos_knn)} kNN\n+ prior vs\nraw + prior"
        ax.plot([xi - 0.32, xi + 0.32], [-3.68, -3.68], color=col if has_winner else "#bdbdbd", lw=2.6,
                solid_capstyle="butt")
        ax.text(xi, -3.5, verdict, ha="center", va="top", fontsize=7.8, fontweight="bold",
                color=INK if has_winner else INK2, linespacing=1.0)
        if note:
            ax.text(xi, -2.45, note, ha="center", va="top", fontsize=FONT_MIN, color=INK2, style="italic",
                    linespacing=1.0)
        values[key] = {"category": cat, "split": split, "n_models": n_models, "best": best,
                       "has_winner": bool(has_winner), "ties": ties, "worst": worst,
                       "verdict": verdict.replace("\n", " "), "note": note.replace("\n", " "),
                       "rule": "model-cluster CI" if n_models >= MIN_CLUSTERS else "every model gains",
                       "stats": stats}
    values["_wos_test_knn_prior_vs_raw_prior_pts"] = wos_knn
    values["_wos_note"] = ("WoS test confirmation: 3 of the column's API decision models, baseline raw + prior, "
                           "dataset and correction chosen from a dev screen of ~25 corrections")
    values["_emb_open_dev_source"] = "probability space only: hub-options embed_dev/embed_all_methods(_topic).csv"
    values["_emb_open_dev_cells"] = ("15 encoders x 4 intent datasets + 11 encoders x WoS/LEDGAR = 81 of 89 "
                                     "encoder x dataset cells (4 largest encoders lack WoS/LEDGAR); means are "
                                     "cell-weighted; CI = percentile bootstrap over models (clusters)")
    values["_excluded"] = EXCLUDED_NOTE

    # rows
    ax.set_yticks(ys)
    ax.set_yticklabels([lab + ("†" if expl else "") for _, _, lab, expl in ROWS], fontsize=7.1, color=INK)
    ax.tick_params(axis="y", length=0, pad=4)
    for g in dict.fromkeys(groups):
        y0 = ys[groups.index(g)]
        ax.text(-0.02, y0 - 0.62, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=FONT_MIN, color=INK2, fontweight="bold")
        if groups.index(g) > 0:
            ax.axhline(y0 - 0.78, color="#e7e7e7", lw=0.8, zorder=0)
    ax.text(-0.02, -2.45, "USE", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.0,
            color=INK, fontweight="bold")
    ax.set_xticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(-0.55, xs.max() + 0.72)
    ax.set_ylim(ys.max() + 2.2, TOP - 0.05)

    # legend row
    ly = ys.max() + 1.15
    lx = -0.45
    ax.scatter([lx], [ly], s=55, color=CAT["Embedding (open)"], clip_on=False)
    ax.text(lx + 0.1, ly, "gain", fontsize=FONT_MIN, color=INK2, va="center")
    ax.scatter([lx + 0.5], [ly], s=55, facecolor="none", edgecolor=LOSS, lw=1.0, clip_on=False)
    ax.text(lx + 0.6, ly, "loss", fontsize=FONT_MIN, color=INK2, va="center")
    ax.scatter([lx + 0.95], [ly], s=6, color="#b0b0b0", clip_on=False)
    ax.text(lx + 1.02, ly, "≈ 0   │", fontsize=FONT_MIN, color=INK2, va="center")
    ax.scatter([lx + 1.62], [ly], s=55, color=CAT["Embedding (open)"], clip_on=False)
    ax.text(lx + 1.72, ly, "test", fontsize=FONT_MIN, color=INK2, va="center")
    ax.scatter([lx + 2.2], [ly], s=55, facecolor=tint(CAT["Embedding (open)"], 0.35),
               edgecolor=CAT["Embedding (open)"], lw=1.3, clip_on=False)
    ax.text(lx + 2.3, ly, "dev   │   black ring = use, thin ring = tied", fontsize=FONT_MIN, color=INK2,
            va="center")
    ly2 = ly + 0.85
    ax.text(lx - 0.05, ly2, "size", fontsize=FONT_MIN, color=INK2, va="center")
    for v, dx in [(1, 0.32), (5, 0.52), (10, 0.82)]:
        ax.scatter([lx + dx], [ly2], s=SIZE_PER_PT * v, facecolor="#9a9a9a", edgecolor="none", clip_on=False)
    ax.text(lx + 1.05, ly2, "1 · 5 · 10 points (dashed ring: capped at 14)   │   – not run   │   † not pre-registered",
            fontsize=FONT_MIN, color=INK2, va="center")

    alt = ("Bubble matrix with the advice on top: five columns (open embedders 2025, test split; open embedders "
           "2026, dev split; API embedders, test split; open decision models up to 4B, dev split; API decision "
           "models, dev split) and sixteen corrections in three groups. Bubble area is the mean accuracy gain over "
           "raw; coloured bubbles are gains, grey outlines are losses; solid bubbles are test-split results and "
           "light ones dev-split results. The top row gives the verdict with its mean gain: template adjustment (T3A) for 2025 "
           "open and API embedders if traffic is even, Sinkhorn with the train label prior for 2026 open embedders "
           "and any prior-aware correction for open decision models if traffic matches the train prior, and no "
           "gain of at least 1 point for API decision models on the dev split. EM prior estimation loses heavily "
           "wherever it was run.")
    save(fig, version, "fig1_advice", values, alt)


if __name__ == "__main__":
    build(version_arg())
