"""Figure 5 (v2+): decision models need the label prior; small open models have the most to gain.

(a) Open decision models <= 4B, full dev of 6 datasets: raw accuracy -> kNN smoothing + label prior (dumbbell) and
    EM prior estimation (x). Sources: results/consolidated/all_results_long.csv (type 'Decision model (open
    weights)', split 'dev (full)'); busiest-option ratios from C:/repos/hub-options/results/decision/
    full_dev_all_methods.csv (column busiest_ratio; = K means every query went to one option).
(b) API decision models, test split, separately pre-registered contrasts (WoS: hub-options docs/wos_test_prereg.md,
    both 'method > baseline'; LEDGAR: column 'prediction' of ledgar_test_confirm.csv). Per-API diff with 95% CI; the
    pooled CI is the query-clustered bootstrap where it exists (results/api_dev/wos_clustered_bootstrap.csv, WoS) and
    the pre-registered pair-level CI otherwise (LEDGAR). Sources: results/api_dev/wos_test_confirm.csv,
    ledgar_test_confirm.csv, wos_clustered_bootstrap.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (APIDEV, AXIS, CAT, FONT_MIN, GREY, HUBOPT, INK, INK2, LOSS_TINT, badge, fmt_pts, load_long,
                    save, signed_ticks, style, version_arg)

DEC_OPEN = CAT["Decision model (open weights)"]
DEC_API = CAT["Decision model (API)"]
DS_ORDER = ["clinc150", "banking77", "hwu64", "massive_en", "wos", "ledgar"]
DS_NAME = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "massive_en": "MASSIVE",
           "wos": "WoS", "ledgar": "LEDGAR"}
APIS = {"jev-1.14": "Jev", "openai-decisions": "OpenAI", "gemini-decision-1": "Gemini"}
WOS_PRED = "predicted > 0"   # hub-options docs/wos_test_prereg.md: C1 and C2 'method > baseline'


def build(version: str):
    style()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 4.6), gridspec_kw={"width_ratios": [1.3, 1],
                                                                          "wspace": 0.62})
    fig.subplots_adjust(left=0.15)
    values = {"a": {}, "b": {}}

    # ---------- (a) ----------
    d = load_long()
    o = d[(d["type"] == "Decision model (open weights)") & (d["split"] == "dev (full)")]
    piv = o.pivot_table(index=["dataset", "model_name"], columns="technique", values="acc")
    models = sorted(o["model_name"].unique())
    br = pd.read_csv(HUBOPT / "results" / "decision" / "full_dev_all_methods.csv")
    em_br = br[br["method"] == "em_prior"].set_index(["dataset", "model"])[["busiest_ratio", "K"]]
    name2id = o.drop_duplicates("model_name").set_index("model_name")["model"].to_dict()
    y, yt, ylab, gpos = 0, [], [], []
    collapse = []
    for ds in DS_ORDER:
        gpos.append((ds, y))
        for mname in models:
            r = piv.loc[(ds, mname)]
            raw, cor, em = 100 * r["raw"], 100 * r["knn_smooth+prior"], 100 * r["em_prior"]
            axa.plot([raw, cor], [y, y], color=DEC_OPEN, lw=1.8, alpha=0.75, zorder=2)
            axa.scatter([raw], [y], s=18, facecolor="white", edgecolor=GREY, lw=1.1, zorder=3)
            axa.scatter([cor], [y], s=22, facecolor="white", edgecolor=DEC_OPEN, lw=1.5, zorder=4)
            axa.scatter([em], [y], s=18, marker="x", color=INK, lw=1.0, zorder=3)
            b = em_br.loc[(ds, name2id[mname])]
            one_option = bool(b["busiest_ratio"] >= b["K"] - 1e-9)
            if one_option:
                collapse.append((ds, mname, y, em))
            values["a"][f"{ds}|{mname}"] = {"raw": raw, "knn_prior": cor, "em_prior": em, "gain_knn_prior": cor - raw,
                                           "gain_em": em - raw, "em_busiest_ratio": float(b["busiest_ratio"]),
                                           "K": int(b["K"]), "em_all_on_one_option": one_option}
            yt.append(y)
            ylab.append(mname.replace(" v1.0", ""))
            y += 1
        y += 0.9
    axa.set_yticks(yt)
    axa.set_yticklabels(ylab, fontsize=FONT_MIN)
    axa.tick_params(axis="y", length=0)
    axa.set_ylim(y - 0.6, -2.9)
    axa.spines["left"].set_visible(False)
    for ds, y0 in gpos:
        axa.text(-0.02, y0 - 0.8, DS_NAME[ds], transform=axa.get_yaxis_transform(), ha="right", va="center",
                 fontsize=7, fontweight="bold", color=INK)
    axa.set_xlim(0, 100)
    axa.set_xticks([0, 20, 40, 60, 80, 100])
    axa.set_xlabel("Accuracy (%)")
    axa.set_title("(a) Open decision models \u2264 4B", loc="left", fontweight="bold", color=DEC_OPEN, pad=13)
    badge(axa, "dev split \u00b7 exploratory")
    # direct key on top
    ky = -2.2
    axa.scatter([3], [ky], s=18, marker="x", color=INK, lw=1.0, clip_on=False)
    axa.text(5, ky, "EM prior estimate", fontsize=FONT_MIN, color=INK2, va="center")
    axa.scatter([44], [ky], s=18, facecolor="white", edgecolor=GREY, lw=1.1, clip_on=False)
    axa.text(46, ky, "raw", fontsize=FONT_MIN, color=INK2, va="center")
    axa.plot([56, 63], [ky, ky], color=DEC_OPEN, lw=1.8, alpha=0.75)
    axa.scatter([63], [ky], s=22, facecolor="white", edgecolor=DEC_OPEN, lw=1.5)
    axa.text(65, ky, "kNN smoothing\n+ label prior", fontsize=FONT_MIN, color=INK2, va="center", linespacing=1.0)
    n_col = len(collapse)
    n_cells = len([k for k in values["a"] if not k.startswith("_")])
    if collapse:
        ds, mname, yc, emx = collapse[0]
        axa.annotate(f"EM sends every\nquery to one option\nin {n_col}/{n_cells} rows",
                     xy=(emx + 0.8, yc), xytext=(14, yc + 2.0), fontsize=FONT_MIN, color=INK, va="center",
                     arrowprops=dict(arrowstyle="-", color=INK, lw=0.6), linespacing=1.0)
    values["a"]["_n_em_all_on_one_option"] = n_col

    # ---------- (b) ----------
    clu = pd.read_csv(APIDEV / "wos_clustered_bootstrap.csv").set_index("id")
    rows = []
    for ds, f in [("WoS", "wos_test_confirm.csv"), ("LEDGAR", "ledgar_test_confirm.csv")]:
        t = pd.read_csv(APIDEV / f)
        for _, r in t.iterrows():
            lab = "kNN vs raw, both + prior" if r["method"] == "knn_smooth+prior" else "CSLS vs raw"
            pred = WOS_PRED if ds == "WoS" else ("predicted \u00b12" if "equivalent" in str(r["prediction"])
                                                 else "predicted < 0")
            lo, hi, ci = 100 * r["lo"], 100 * r["hi"], "pair-level"
            if ds == "WoS" and r["id"] in clu.index and clu.loc[r["id"], "part"] == "test":
                lo, hi, ci = 100 * clu.loc[r["id"], "clu_lo"], 100 * clu.loc[r["id"], "clu_hi"], "query-clustered"
            rows.append((ds, lab, "pooled", 100 * r["diff"], lo, hi, bool(r["supported"]), pred, ci))
            for k, nm in APIS.items():
                rows.append((ds, lab, nm, 100 * r[f"{k}_diff"], 100 * r[f"{k}_lo"], 100 * r[f"{k}_hi"], None, pred,
                             "pair-level"))
    rb = pd.DataFrame(rows, columns=["ds", "contrast", "who", "diff", "lo", "hi", "supported", "pred", "ci"])
    yy, yt2, yl2, groups = 1.0, [], [], []
    axb.axvspan(-25, 0, color=LOSS_TINT, lw=0, zorder=0)
    for (ds, con), g in rb.groupby(["ds", "contrast"], sort=False):
        pooled = g[g["who"] == "pooled"].iloc[0]
        verdict = "\u2713" if pooled["supported"] else "\u2717"
        groups.append((f"{ds}: {con}", f"{pooled['pred']} {verdict}", yy))
        if pooled["pred"] == "predicted \u00b12":
            axb.add_patch(plt.Rectangle((-2, yy - 0.5), 4, 3.55 + 0.5, color="#e6e6e6", lw=0, zorder=0.5))
        for _, r in g.iterrows():
            p = r["who"] == "pooled"
            axb.plot([r["lo"], r["hi"]], [yy, yy], color=INK if p else DEC_API, lw=2.0 if p else 1.0)
            axb.scatter([r["diff"]], [yy], s=34 if p else 14, marker="D" if p else "o",
                        color=INK if p else DEC_API, edgecolor="white", lw=0.5, zorder=3)
            if p:
                neg = r["diff"] < 0
                axb.text(r["lo"] - 0.5 if neg else r["hi"] + 0.5, yy, fmt_pts(r["diff"]), fontsize=7.2,
                         fontweight="bold", color=INK, va="center", ha="right" if neg else "left")
            yt2.append(yy)
            yl2.append("3 APIs" if p else r["who"])
            yy += 1.0 if p else 0.85
        yy += 2.1
    values["b"] = rb.round(3).to_dict(orient="records")
    axb.axvline(0, color=AXIS, lw=0.9)
    axb.set_yticks(yt2)
    axb.set_yticklabels(yl2, fontsize=FONT_MIN)
    for lab in axb.get_yticklabels():
        if lab.get_text() == "3 APIs":
            lab.set_fontweight("bold")
            lab.set_fontsize(7.2)
            lab.set_color(INK)
    axb.tick_params(axis="y", length=0)
    axb.spines["left"].set_visible(False)
    axb.set_ylim(yy - 1.9, -1.0)
    for name, pred, y0 in groups:
        axb.text(-0.04, y0 - 1.45, name, transform=axb.get_yaxis_transform(), ha="left", va="center",
                 fontsize=FONT_MIN + 0.3, fontweight="bold", color=INK)
        axb.text(-0.04, y0 - 0.75, pred, transform=axb.get_yaxis_transform(), ha="left", va="center",
                 fontsize=FONT_MIN, color=INK2)
    axb.set_xlim(-18.5, 7)
    signed_ticks(axb, "x", [-15, -10, -5, 0, 5])
    axb.set_xlabel("Difference (accuracy points, 95% CI)")
    axb.set_title("(b) API decision models", loc="left", fontweight="bold", color="#b07800", pad=13)
    badge(axb, "test split \u00b7 separate pre-registrations")
    alt = ("Two panels. (a) Dumbbell chart, one row per open decision model up to 4B parameters and dataset (6 "
           "datasets, dev split): a line from raw accuracy to accuracy with kNN smoothing plus the label prior, higher "
           "in 23 of 24 rows, by up to about 16 points on LEDGAR and WoS; crosses mark EM prior estimation, which "
           "falls far below raw and in several rows sends every query to one option. (b) Forest plot of four "
           "test-split contrasts for three API decision models, each with its pre-registered prediction: on WoS, "
           "kNN smoothing with the prior beats raw with the prior and CSLS beats raw by about 2 points; on LEDGAR "
           "the first contrast lies inside the plus-or-minus 2 point equivalence band and CSLS loses about 6 "
           "points, both as predicted.")
    save(fig, version, "fig5_decision", values, alt)


if __name__ == "__main__":
    build(version_arg())
