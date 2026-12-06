# PAPER COPY (2026-12-04) of research_notes/figures_plan/scripts/fig5_decision.py: only the panel badge/legend
# strings changed ("post hoc (dev)"; Fig. 2a solid line); output goes to paper/latex/figs/main_*.
# Run from this folder: python fig5_decision.py final
"""Figure 5 (v3): decision models. Small open models gain from kNN smoothing and a little more with the label prior;
estimating the prior with EM collapses them; API decision models gain ~2 points on WoS and nothing on LEDGAR, as
separately pre-registered.

(a) Open decision models <= 4B, full dev of 6 datasets: gain over raw (points) of kNN smoothing without the prior
    (light ring) and with the train-split label prior (filled), joined; EM prior estimation as x, drawn at the
    left edge when below the axis. Sources: results/consolidated/all_results_long.csv (type 'Decision model (open
    weights)', split 'dev (full)'); busiest-option ratios from C:/repos/hub-options/results/decision/
    full_dev_all_methods.csv (busiest_ratio == K: every query went to one option).
(b) API decision models, test split, separately pre-registered contrasts (WoS: hub-options docs/wos_test_prereg.md,
    both 'method > baseline'; LEDGAR: column 'prediction' of ledgar_test_confirm.csv). Pooled diamond with the
    pre-registered paired CI (the basis of each verdict); for WoS a thin grey line below it shows the post hoc
    query-clustered CI (results/api_dev/wos_clustered_bootstrap.csv); none exists for LEDGAR. Per-API dots with
    their pre-registered CIs. Sources: results/api_dev/wos_test_confirm.csv, ledgar_test_confirm.csv,
    wos_clustered_bootstrap.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (APIDEV, AXIS, CAT, DKGREY, FONT_MIN, GREY, HUBOPT, INK, INK2, LOSS_TINT, badge, fmt_pts, load_long,
                    save, signed_ticks, style, tint, version_arg)

DEC_OPEN = CAT["Decision model (open weights)"]
DEC_API = CAT["Decision model (API)"]
DS_ORDER = ["clinc150", "banking77", "hwu64", "massive_en", "wos", "ledgar"]
DS_NAME = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "massive_en": "MASSIVE",
           "wos": "WoS", "ledgar": "LEDGAR"}
APIS = {"jev-1.14": "Jev", "openai-decisions": "OpenAI", "gemini-decision-1": "Gemini"}
WOS_PRED = "predicted > 0"   # hub-options docs/wos_test_prereg.md: C1 and C2 'method > baseline'
XMIN = -12.0


def build(version: str):
    style()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.6, 4.6), gridspec_kw={"width_ratios": [1.15, 1],
                                                                          "wspace": 0.62})
    values = {"a": {}, "b": {}}

    # ---------- (a) ----------
    d = load_long()
    o = d[(d["type"] == "Decision model (open weights)") & (d["split"] == "dev (full)")]
    piv = o.pivot_table(index=["dataset", "model_name"], columns="technique", values="acc")
    models = sorted(o["model_name"].unique())
    br = pd.read_csv(HUBOPT / "results" / "decision" / "full_dev_all_methods.csv")
    em_br = br[br["method"] == "em_prior"].set_index(["dataset", "model"])[["busiest_ratio", "K"]]
    name2id = o.drop_duplicates("model_name").set_index("model_name")["model"].to_dict()
    axa.axvspan(XMIN - 5, 0, color=LOSS_TINT, lw=0, zorder=0)
    axa.axvline(0, color=AXIS, lw=0.9, zorder=1)
    y, yt, ylab, gpos = 0, [], [], []
    n_one, n_lt5, n_off = 0, 0, 0
    for ds in DS_ORDER:
        gpos.append((ds, y))
        for mname in models:
            r = piv.loc[(ds, mname)]
            raw = 100 * r["raw"]
            g_knn, g_pri, g_em = 100 * r["knn_smooth"] - raw, 100 * r["knn_smooth+prior"] - raw, 100 * r["em_prior"] - raw
            axa.plot([g_knn, g_pri], [y, y], color=DEC_OPEN, lw=2.0, zorder=2, solid_capstyle="butt")
            axa.scatter([g_knn], [y], s=22, facecolor=tint(DEC_OPEN), edgecolor=DEC_OPEN, lw=1.0, zorder=3)
            axa.scatter([g_pri], [y], s=30, marker="D", facecolor=tint(DEC_OPEN, 0.6), edgecolor=DEC_OPEN, lw=1.0, zorder=4)
            off = g_em < XMIN
            axa.scatter([max(g_em, XMIN + 0.4)], [y], s=18, marker="<" if off else "x",
                        color=DKGREY, lw=1.0, zorder=1)
            b = em_br.loc[(ds, name2id[mname])]
            one = bool(b["busiest_ratio"] >= b["K"] - 1e-9)
            n_one += one
            n_lt5 += bool(100 * r["em_prior"] < 5)
            n_off += off
            values["a"][f"{ds}|{mname}"] = {"raw_acc": raw, "gain_knn": g_knn, "gain_knn_prior": g_pri,
                                           "gain_em": g_em, "em_acc": 100 * r["em_prior"],
                                           "em_all_on_one_option": one}
            yt.append(y)
            ylab.append(mname.replace(" v1.0", ""))
            y += 1
        y += 0.9
    rows = [v for k, v in values["a"].items()]
    values["a"]["_summary"] = {
        "n_rows": len(rows),
        "mean_gain_knn": float(np.mean([v["gain_knn"] for v in rows])),
        "mean_gain_knn_prior": float(np.mean([v["gain_knn_prior"] for v in rows])),
        "n_prior_adds": int(sum(v["gain_knn_prior"] > v["gain_knn"] for v in rows)),
        "max_gain_knn_prior": float(max(v["gain_knn_prior"] for v in rows)),
        "n_em_below_axis": n_off, "n_em_acc_below_5pct": n_lt5, "n_em_all_on_one_option": n_one,
        "mean_gain_sinkhorn": float(o[o["technique"] == "sinkhorn"]["gain_pts"].mean()),
        "mean_gain_sinkhorn_prior": float(o[o["technique"] == "sinkhorn+prior"]["gain_pts"].mean())}
    axa.set_yticks(yt)
    axa.set_yticklabels(ylab, fontsize=FONT_MIN)
    axa.tick_params(axis="y", length=0)
    axa.set_ylim(y - 0.6, -3.1)
    axa.spines["left"].set_visible(False)
    for ds, y0 in gpos:
        axa.text(-0.02, y0 - 0.8, DS_NAME[ds], transform=axa.get_yaxis_transform(), ha="right", va="center",
                 fontsize=7, fontweight="bold", color=INK)
    axa.set_xlim(XMIN, 18)
    signed_ticks(axa, "x", [-10, -5, 0, 5, 10, 15])
    axa.set_xlabel("Gain over raw (accuracy points)")
    axa.set_title("(a) Open ≤ 4B: kNN helps, EM fails", loc="left", fontweight="bold", color=INK,
                  pad=13, fontsize=8.6)
    badge(axa, "post hoc (dev) · 4 open ≤ 4B × 6 datasets")
    # direct key on top
    for ky, kw, txt in [(-2.75, dict(facecolor=tint(DEC_OPEN), edgecolor=DEC_OPEN, lw=1.0), "kNN smoothing"),
                        (-1.95, dict(marker="D", facecolor=tint(DEC_OPEN, 0.6), edgecolor=DEC_OPEN, lw=1.0),
                         "kNN smoothing + label prior")]:
        axa.scatter([5.0], [ky], s=26, clip_on=False, **kw)
        axa.text(5.9, ky, txt, fontsize=FONT_MIN, color=INK2, va="center")
    axa.scatter([-10.8], [-2.35], s=18, marker="x", color=DKGREY, lw=1.0, clip_on=False)
    axa.text(-10.0, -2.35, "EM prior\nestimate", fontsize=FONT_MIN, color=INK2, va="center", linespacing=1.0)
    axa.text(XMIN + 0.3, y + 0.45, f"◂ EM below −12 in {n_off}/{len(rows)} rows; under 5% accuracy\n"
             f"   in {n_lt5}/{len(rows)}, every query on one option in {n_one}/{len(rows)}",
             fontsize=FONT_MIN, color=INK, va="center", linespacing=1.05)
    axa.set_ylim(y + 1.3, -3.3)

    panel_b(axb, values)
    s = values["a"]["_summary"]
    alt = ("Two panels. (a) Dumbbell chart, one row per open decision model up to 4B parameters and dataset (6 "
           "datasets, dev split), of accuracy gain over raw: kNN smoothing alone gains "
           f"{s['mean_gain_knn']:.1f} points on average and adding the label prior raises this to "
           f"{s['mean_gain_knn_prior']:.1f}, up to about 16 points on WoS and LEDGAR; crosses mark EM prior "
           "estimation, which falls far below raw in most rows. (b) Forest plot of four test-split contrasts for "
           "three API decision models, each with its pre-registered prediction: on WoS, kNN smoothing with the prior "
           "beats raw with the prior and CSLS beats raw by about 2 points; on LEDGAR the first contrast lies inside "
           "the plus-or-minus 2 point equivalence band and CSLS loses about 6 points, all as predicted.")
    save(fig, version, "fig5_decision", values, alt)


def panel_b(axb, values):
    clu = pd.read_csv(APIDEV / "wos_clustered_bootstrap.csv").set_index("id")
    rows_b = []
    for ds, f in [("WoS", "wos_test_confirm.csv"), ("LEDGAR", "ledgar_test_confirm.csv")]:
        t = pd.read_csv(APIDEV / f)
        for _, r in t.iterrows():
            lab = "kNN vs raw, both + prior" if r["method"] == "knn_smooth+prior" else "CSLS vs raw"
            pred = WOS_PRED if ds == "WoS" else ("predicted ±2" if "equivalent" in str(r["prediction"])
                                                 else "predicted < 0")
            clo = chi = np.nan
            if ds == "WoS" and r["id"] in clu.index and clu.loc[r["id"], "part"] == "test":
                assert abs(clu.loc[r["id"], "prereg_lo"] - r["lo"]) < 1e-9, "prereg CI mismatch"
                clo, chi = 100 * clu.loc[r["id"], "clu_lo"], 100 * clu.loc[r["id"], "clu_hi"]
            rows_b.append((ds, lab, "pooled", 100 * r["diff"], 100 * r["lo"], 100 * r["hi"], clo, chi,
                           bool(r["supported"]), pred))
            for k, nm in APIS.items():
                rows_b.append((ds, lab, nm, 100 * r[f"{k}_diff"], 100 * r[f"{k}_lo"], 100 * r[f"{k}_hi"], np.nan,
                               np.nan, None, pred))
    rb = pd.DataFrame(rows_b, columns=["ds", "contrast", "who", "diff", "lo", "hi", "clu_lo", "clu_hi",
                                       "supported", "pred"])
    yy, yt2, yl2, groups = 1.0, [], [], []
    axb.axvspan(-25, 0, color=LOSS_TINT, lw=0, zorder=0)
    for (ds, con), g in rb.groupby(["ds", "contrast"], sort=False):
        pooled = g[g["who"] == "pooled"].iloc[0]
        verdict = "✓" if pooled["supported"] else "✗"
        groups.append((f"{ds}: {con}", f"{pooled['pred']} {verdict}" + ("  · grey: query-clustered CI" if (ds == "WoS" and "kNN" in con) else ""), yy))
        if pooled["pred"].startswith("predicted ±2"):
            axb.add_patch(plt.Rectangle((-2, yy - 0.5), 4, 3.55 + 0.5, color="#e6e6e6", lw=0, zorder=0.5))
            axb.text(2.2, yy + 3.1, "±2\nequivalence", fontsize=FONT_MIN, color=INK2, va="center",
                     linespacing=1.0)
        for _, r in g.iterrows():
            p = r["who"] == "pooled"
            axb.plot([r["lo"], r["hi"]], [yy, yy], color=INK if p else DEC_API, lw=2.0 if p else 1.0)
            axb.scatter([r["diff"]], [yy], s=34 if p else 14, marker="D" if p else "o",
                        color=INK if p else DEC_API, edgecolor="white", lw=0.5, zorder=3)
            if p:
                if not np.isnan(r["clu_lo"]):
                    axb.plot([r["clu_lo"], r["clu_hi"]], [yy + 0.32, yy + 0.32], color="#8a8a8a", lw=1.3)
                neg = r["diff"] < 0
                axb.text(r["lo"] - 0.5 if neg else max(r["hi"], r["clu_hi"] if not np.isnan(r["clu_hi"]) else -99)
                         + 0.5, yy, fmt_pts(r["diff"]), fontsize=7.2, fontweight="bold", color=INK, va="center",
                         ha="right" if neg else "left")
            yt2.append(yy)
            yl2.append("pooled" if p else r["who"])
            yy += 1.0 if p else 0.85
        yy += 2.1
    values["b"] = rb.round(3).to_dict(orient="records")
    axb.axvline(0, color=AXIS, lw=0.9)
    axb.set_yticks(yt2)
    axb.set_yticklabels(yl2, fontsize=FONT_MIN, color=INK2)
    for lab in axb.get_yticklabels():
        if lab.get_text() == "pooled":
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
    axb.set_title("(b) API: +2 on WoS, none on LEDGAR", loc="left", fontweight="bold", color=INK, pad=13,
                  fontsize=8.6)
    badge(axb, "test · separate pre-registrations · 3 APIs")


def build_b(version: str):
    """Panel (b) alone, full width (16-page plan, 2026-12-05): the main text keeps only the confirmatory result."""
    style()
    fig, axb = plt.subplots(1, 1, figsize=(6.4, 3.0))
    values = {"b": {}}
    panel_b(axb, values)
    axb.set_title("API decision models: +2 points on WoS, none on LEDGAR, as pre-registered", loc="left",
                  fontweight="bold", color=INK, pad=13, fontsize=8.6)
    alt = ("Forest plot of four test-split contrasts for three API decision models, each with its pre-registered "
           "prediction: on WoS, kNN smoothing with the prior beats raw with the prior and CSLS beats raw by about 2 "
           "points; on LEDGAR the first contrast lies inside the plus-or-minus 2 point equivalence band and CSLS "
           "loses about 6 points, all as predicted.")
    save(fig, version, "fig5_decision_b", values, alt)


if __name__ == "__main__":
    build(version_arg())
    build_b(version_arg())
