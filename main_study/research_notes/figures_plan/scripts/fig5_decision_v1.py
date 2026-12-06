"""Figure 5 draft: decision models need the label prior; small open models have the most to gain.

(a) Open decision models <= 4B, full dev of 6 datasets: raw accuracy -> kNN smoothing + label prior (dumbbell),
    and EM prior estimation (x). Source: results/consolidated/all_results_long.csv, type 'Decision model (open
    weights)', split 'dev (full)'. Jeva-4B 'better question' (WoS, LEDGAR): C:/repos/hub-options/results/decision/
    w10_jeva_instruction.csv, acc_dataset_q (1,000 dev queries; a different subset size from the full dev rows).
(b) API decision models, test split, separately pre-registered contrasts (WoS: C1 kNN+prior vs raw+prior,
    C2 CSLS vs raw; LEDGAR: same two contrasts). Per-API diff with 95% CI and the pooled estimate.
    Source: results/api_dev/wos_test_confirm.csv, results/api_dev/ledgar_test_confirm.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (APIDEV, CAT, GREY, HUBOPT, INK, INK2, AXIS, LOSS_TINT, fmt_pts, load_long, save, style,
                    version_arg)

DEC_OPEN = CAT["Decision model (open weights)"]
DEC_API = CAT["Decision model (API)"]
DS_ORDER = ["clinc150", "banking77", "hwu64", "massive_en", "wos", "ledgar"]
DS_NAME = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "massive_en": "MASSIVE",
           "wos": "WoS", "ledgar": "LEDGAR"}
APIS = {"jev-1.14": "Jev", "openai-decisions": "OpenAI", "gemini-decision-1": "Gemini"}


def build(version: str):
    style()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1],
                                                                          "wspace": 0.55})
    values = {"a": {}, "b": {}}

    # ---------- (a) ----------
    d = load_long()
    o = d[(d["type"] == "Decision model (open weights)") & (d["split"] == "dev (full)")]
    piv = o.pivot_table(index=["dataset", "model_name"], columns="technique", values="acc")
    models = sorted(o["model_name"].unique())
    w10 = pd.read_csv(HUBOPT / "results" / "decision" / "w10_jeva_instruction.csv").set_index("dataset")
    y, yt, ylab, gpos = 0, [], [], []
    for ds in DS_ORDER:
        gpos.append((ds, y))
        for mname in models:
            r = piv.loc[(ds, mname)]
            raw, cor, em = 100 * r["raw"], 100 * r["knn_smooth+prior"], 100 * r["em_prior"]
            axa.plot([raw, cor], [y, y], color=DEC_OPEN, lw=1.6, alpha=0.8, zorder=2)
            axa.scatter([raw], [y], s=16, facecolor="white", edgecolor=GREY, lw=1.0, zorder=3)
            axa.scatter([cor], [y], s=20, facecolor="white", edgecolor=DEC_OPEN, lw=1.4, zorder=4)
            axa.scatter([em], [y], s=14, marker="x", color=INK2, lw=0.9, zorder=3)
            values["a"][f"{ds}|{mname}"] = {"raw": raw, "knn_prior": cor, "em_prior": em,
                                           "gain_knn_prior": cor - raw, "gain_em": em - raw}
            if mname.startswith("Jeva") and ds in w10.index:
                bq = 100 * w10.loc[ds, "acc_dataset_q"]
                axa.scatter([bq], [y], s=22, marker="D", facecolor="white", edgecolor=INK, lw=0.9, zorder=5)
                values["a"][f"{ds}|{mname}"]["better_question_acc_n1000"] = bq
                values["a"][f"{ds}|{mname}"]["intent_question_acc_n1000"] = 100 * w10.loc[ds, "acc_intent_q"]
            yt.append(y)
            ylab.append(mname.replace(" v1.0", ""))
            y += 1
        y += 0.8
    axa.set_yticks(yt)
    axa.set_yticklabels(ylab, fontsize=6.3)
    axa.tick_params(axis="y", length=0)
    axa.set_ylim(y - 0.5, -1.6)
    axa.spines["left"].set_visible(False)
    for ds, y0 in gpos:
        axa.text(-0.02, y0 - 0.75, DS_NAME[ds], transform=axa.get_yaxis_transform(), ha="right", va="center",
                 fontsize=7, fontweight="bold", color=INK)
    axa.set_xlim(0, 100)
    axa.set_xlabel("Accuracy (%)")
    axa.set_title("(a) Open decision models \u2264 4B", loc="left", fontweight="bold", color=INK)
    axa.text(0, -1.45, "dev split \u00b7 exploratory", fontsize=6.4, color=INK2, va="center")
    # legend below the panel
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", mfc="white", mec=GREY, mew=1.0, ms=4.5, label="raw"),
          Line2D([], [], ls="", marker="o", mfc="white", mec=DEC_OPEN, mew=1.4, ms=5, label="kNN smoothing + prior"),
          Line2D([], [], ls="", marker="x", color=INK2, mew=0.9, ms=4.5, label="EM prior estimate"),
          Line2D([], [], ls="", marker="D", mfc="white", mec=INK, mew=0.9, ms=4.5, label="raw, better question")]
    axa.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, fontsize=6.5,
               handletextpad=0.3, columnspacing=1.2)

    # ---------- (b) ----------
    rows = []
    for ds, f in [("WoS", "wos_test_confirm.csv"), ("LEDGAR", "ledgar_test_confirm.csv")]:
        t = pd.read_csv(APIDEV / f)
        for _, r in t.iterrows():
            cid = r["id"]
            lab = "kNN + prior vs raw + prior" if r["method"] == "knn_smooth+prior" else "CSLS vs raw"
            rows.append((ds, lab, "pooled", 100 * r["diff"], 100 * r["lo"], 100 * r["hi"], bool(r["supported"])))
            for k, nm in APIS.items():
                rows.append((ds, lab, nm, 100 * r[f"{k}_diff"], 100 * r[f"{k}_lo"], 100 * r[f"{k}_hi"], None))
    rb = pd.DataFrame(rows, columns=["ds", "contrast", "who", "diff", "lo", "hi", "supported"])
    yy, yt2, yl2, groups = 0.4, [], [], []
    for (ds, con), g in rb.groupby(["ds", "contrast"], sort=False):
        groups.append((f"{ds}: {con}", yy))
        for _, r in g.iterrows():
            pooled = r["who"] == "pooled"
            axb.plot([r["lo"], r["hi"]], [yy, yy], color=INK if pooled else DEC_API, lw=1.8 if pooled else 1.2)
            axb.scatter([r["diff"]], [yy], s=30 if pooled else 18, marker="D" if pooled else "o",
                        color=INK if pooled else DEC_API, edgecolor="white", lw=0.5, zorder=3)
            yt2.append(yy)
            yl2.append("all 3 APIs" if pooled else r["who"])
            yy += 1
        yy += 1.5
    values["b"] = rb.round(3).to_dict(orient="records")
    axb.axvspan(-20, 0, color=LOSS_TINT, lw=0, zorder=0)
    axb.axvline(0, color=AXIS, lw=0.9)
    axb.set_yticks(yt2)
    axb.set_yticklabels(yl2, fontsize=6.4)
    for lab in axb.get_yticklabels():
        if lab.get_text() == "all 3 APIs":
            lab.set_fontweight("bold")
    axb.tick_params(axis="y", length=0)
    axb.spines["left"].set_visible(False)
    axb.set_ylim(yy - 1.0, -2.2)
    for name, y0 in groups:
        axb.text(0.0, y0 - 1.0, name, transform=axb.get_yaxis_transform(), ha="left", va="center",
                 fontsize=6.6, fontweight="bold", color=INK)
    axb.set_xlim(-17, 7)
    axb.set_xticks([-15, -10, -5, 0, 5])
    axb.set_xticklabels(["\u221215", "\u221210", "\u22125", "0", "+5"])
    axb.set_xlabel("Accuracy difference (points, 95% CI)")
    axb.set_title("(b) API decision models", loc="left", fontweight="bold", color=INK)
    axb.text(-17, -2.0, "test split \u00b7 separately pre-registered", fontsize=6.4, color=INK2, va="center")
    alt = ("Two panels. (a) Dumbbell chart, one row per open decision model up to 4B parameters and dataset (6 "
           "datasets, dev split): a line from raw accuracy to accuracy with kNN smoothing plus the label prior, "
           "which is higher in almost every row, by up to about 16 points on LEDGAR and WoS; crosses mark EM "
           "prior estimation, often far to the left. (b) Forest plot of test-split contrasts for three API "
           "decision models: on WoS, kNN smoothing with the prior beats raw with the prior and CSLS beats raw by "
           "about 2 points; on LEDGAR the first contrast is near zero and CSLS loses about 6 points.")
    save(fig, version, "fig5_decision", values, alt)


if __name__ == "__main__":
    build(version_arg())
