"""Figure 4 (v3): in embedders, the busiest options draw more picks than chance, keep their errors under abstention,
and take out-of-scope queries as often as in-scope ones.

(a) Busiest option's picks / the same quantity under a uniform-error chance model (An2: correct with the observed
    accuracy, errors spread uniformly over the other K-1 options, balanced test sets; simulated), vs K on a log axis,
    with the bootstrap 95% CI over encoder x subset rows. Source: paper/data_an2_chance.csv (written by
    paper/scripts/make_paper_numbers.py; read only). v2 used the E-null "symmetric confusion" ratio, which on balanced
    test sets equals 2r/(r+1) exactly (review round 2) and was dropped.
(b) Change in the hub share of errors when abstaining on the least confident 10% / 20% of queries (An3), hubs chosen
    on validation picks; one dot per encoder x dataset (20); mean with an encoder-clustered bootstrap 95% CI.
    Source: results/review_v1/an3/an3.csv, hubs_from == 'val'.
(c) Share of CLINC150 out-of-scope queries picked onto the 10 busiest options (chosen on validation), Wilson 95% CI,
    next to the share of in-scope test picks that land on the same 10 options (the right reference: the busiest
    options draw more than 10/150 of in-scope picks by construction). Sources: results/review_v1/h5/h5.csv;
    data/h5_inscope_ref.csv (scripts/h5_inscope_ref.py, cache-only).
Evidence tier: test split; additional analyses with the model or predictions fixed before computing (An2, review_v1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (AXIS, CAT, DKGREY, FONT_MIN, INK, INK2, PLAN, REV1, ROOT, badge, save, signed_ticks, style,
                    version_arg)

OPEN = CAT["Embedding (open)"]
API = CAT["Embedding (API)"]
API_ENC = {"openai-large", "openai-small", "gemini"}
NAMES = {"bge-small": "BGE-small", "bge-large": "BGE-large", "e5-large": "E5-large", "gte-large": "GTE-large",
         "modernbert": "ModernBERT", "openai-large": "OpenAI 3-large", "openai-small": "OpenAI 3-small",
         "gemini": "Gemini"}


def cluster_mean_ci(values, clusters, b=4000, seed=0):
    v = pd.Series(np.asarray(values, float)).groupby(np.asarray(clusters))
    sums, cnts = v.sum().to_numpy(), v.count().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (b, len(sums)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(sums.sum() / cnts.sum()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def build(version: str):
    style()
    fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(6.6, 2.85),
                                        gridspec_kw={"width_ratios": [1.1, 0.8, 1.1], "wspace": 0.95})
    values = {}

    # (a) excess over uniform-error chance
    an2 = pd.read_csv(ROOT / "paper" / "data_an2_chance.csv")
    va = {}
    for ds, ls in [("clinc150", "-"), ("banking77", "--")]:
        a = an2[an2["dataset"] == ds].sort_values("K")
        axa.fill_between(a["K"], a["excess_lo"], a["excess_hi"], color=OPEN, alpha=0.12, lw=0)
        axa.plot(a["K"], a["excess"], color=OPEN, lw=2.0, ls=ls, marker="o", ms=3.2, mec="white", mew=0.5)
        va[ds] = {"excess_by_K": a.set_index("K")["excess"].round(3).to_dict(),
                  "ci_at_full": [float(a["excess_lo"].iloc[-1]), float(a["excess_hi"].iloc[-1])],
                  "observed_ratio_by_K": a.set_index("K")["observed"].round(3).to_dict(),
                  "chance_ratio_by_K": a.set_index("K")["null"].round(3).to_dict()}
    values["a"] = va
    axa.text(160, va["clinc150"]["excess_by_K"][150], "CLINC150\n(solid)", fontsize=FONT_MIN, color=OPEN,
             va="center", fontweight="bold", linespacing=1.0)
    axa.text(9, 2.35, "BANKING77\n(dashed)", fontsize=FONT_MIN, color=OPEN, va="center", fontweight="bold",
             linespacing=1.0)
    axa.axhline(1, color="#8a8a8a", lw=0.9, ls=(0, (2, 2)))
    axa.text(8, 0.93, "chance: errors spread uniformly", fontsize=FONT_MIN, color=INK2, va="top")
    axa.set_xscale("log", base=2)
    axa.set_xticks([8, 16, 32, 64, 150])
    axa.set_xticklabels(["8", "16", "32", "64", "150"])
    axa.minorticks_off()
    axa.set_xlim(7, 560)
    axa.spines["bottom"].set_bounds(8, 150)
    axa.set_ylim(0.72, 3.2)
    axa.set_yticks([1, 1.5, 2, 2.5, 3])
    axa.set_yticklabels(["1×", "1.5×", "2×", "2.5×", "3×"])
    axa.set_xlabel("Number of options K")
    axa.set_ylabel("Busiest option's picks ÷ chance (×)")
    axa.set_title("(a) Up to 2× chance", loc="left", fontweight="bold", color=INK, pad=13, fontsize=8.6)
    badge(axa, "test · null fixed in advance · 5 open")

    # (b) abstention
    a = pd.read_csv(REV1 / "an3" / "an3.csv")
    a = a[a["hubs_from"] == "val"]
    base = 100 * a["hub_share_all_errors"].to_numpy()
    rng = np.random.default_rng(3)
    vb = {}
    for x, col_, lab in [(0, "hub_share_retained_errors_cov90", "keep 90%"),
                         (1.35, "hub_share_retained_errors_cov80", "keep 80%")]:
        dlt = 100 * a[col_].to_numpy() - base
        axb.scatter(x + rng.uniform(-0.16, 0.16, len(dlt)), dlt, s=14, color=OPEN, alpha=0.8, edgecolor="white",
                    lw=0.4, zorder=3)
        m, lo, hi = cluster_mean_ci(dlt, a["encoder"].to_numpy())
        axb.plot([x + 0.27, x + 0.27], [lo, hi], color=INK, lw=1.6, zorder=4)
        axb.scatter([x + 0.27], [m], s=26, marker="D", color=INK, zorder=5)
        axb.text(x + 0.45, m, f"{m:+.1f}".replace("-", "−"), fontsize=7.2, fontweight="bold", color=INK,
                 va="center")
        axb.text(x + 0.1, 11.4, f"{int((dlt > 0).sum())}/{len(dlt)}" + chr(10) + "rise", fontsize=FONT_MIN, color=INK2, ha="center", linespacing=1.0)
        vb[lab] = {"mean_change_pts": m, "encoder_clustered_ci": [lo, hi], "n_rise": int((dlt > 0).sum()),
                   "n": int(len(dlt))}
    axb.axhline(0, color=AXIS, lw=0.9)
    axb.set_xticks([0, 1.35])
    axb.set_xticklabels(["keep\n90%", "keep\n80%"])
    axb.set_xlim(-0.35, 2.15)
    axb.set_ylim(-5.5, 13)
    signed_ticks(axb, "y", [-5, 0, 5, 10])
    axb.set_ylabel("Change in hub share\nof errors (points)")
    axb.set_title("(b) Abstaining keeps hubs", loc="left", fontweight="bold", color=INK, pad=13, fontsize=8.6)
    badge(axb, "test · hashed prediction failed")
    values["b"] = vb
    values["b"]["mean_share_all_errors_pct"] = float(base.mean())

    # (c) OOS absorbed vs in-scope share on the same 10 hubs
    h = pd.read_csv(REV1 / "h5" / "h5.csv")
    ref = pd.read_csv(PLAN / "data" / "h5_inscope_ref.csv").set_index("encoder")
    assert np.allclose(ref.loc[h["encoder"], "oos_absorbed"].to_numpy(), h["absorbed"].to_numpy()), "h5 mismatch"
    h["inscope"] = ref.loc[h["encoder"], "inscope_share"].to_numpy()
    h["api"] = h["encoder"].isin(API_ENC)
    h = h.sort_values(["api", "absorbed"], ascending=[False, True]).reset_index(drop=True)
    ypos, y = [], 0
    for i, r in h.iterrows():
        if i > 0 and r["api"] != h.loc[i - 1, "api"]:
            y += 0.9
        ypos.append(y)
        y += 1
    uni = 100 * 10 / 150
    for yv, (_, r) in zip(ypos, h.iterrows()):
        c = API if r["api"] else OPEN
        axc.plot([100 * r["lo"], 100 * r["hi"]], [yv, yv], color=c, lw=1.5)
        axc.scatter([100 * r["absorbed"]], [yv], s=24, color=c, edgecolor="white", lw=0.6, zorder=3)
        axc.scatter([100 * r["inscope"]], [yv], s=60, marker="|", color=DKGREY, lw=1.4, zorder=2)
    axc.axvline(uni, color="#8a8a8a", lw=0.9, ls=(0, (2, 2)))
    axc.text(uni + 0.25, max(ypos) + 0.75, "uniform share 10/150", fontsize=FONT_MIN, color=INK2, va="center", ha="left")
    # direct key
    axc.scatter([12.4], [-1.75], s=60, marker="|", color=DKGREY, lw=1.4, clip_on=False)
    axc.text(13.0, -1.75, "in-scope picks", fontsize=FONT_MIN, color=INK2, va="center")
    axc.scatter([12.4], [-1.05], s=22, color=OPEN, clip_on=False)
    axc.text(13.0, -1.05, "OOS queries", fontsize=FONT_MIN, color=INK2, va="center")
    axc.set_yticks(ypos)
    axc.set_yticklabels([NAMES[e] for e in h["encoder"]], fontsize=FONT_MIN + 0.2, color=INK)
    n_api = int(h["api"].sum())
    for yy, txt in [(ypos[0] - 0.85, "API"), (ypos[n_api] - 0.85, "Open")]:
        axc.text(-0.02, yy, txt, transform=axc.get_yaxis_transform(), ha="right", fontsize=FONT_MIN,
                 color=INK, fontweight="bold", va="center")
    axc.tick_params(axis="y", length=0)
    axc.spines["left"].set_visible(False)
    axc.set_xlim(4.5, 16.5)
    axc.set_ylim(max(ypos) + 1.2, -2.2)
    axc.set_xlabel("Share picked onto the 10\nbusiest options (%)")
    axc.set_title("(c) OOS lands on hubs too", loc="left", fontweight="bold", color=INK, pad=13, fontsize=8.6)
    badge(axc, "test · in-scope reference post hoc")
    values["c"] = {"uniform_pct": uni, "oos_absorbed_pct": dict(zip(h["encoder"], (100 * h["absorbed"]).round(2))),
                   "inscope_share_pct": dict(zip(h["encoder"], (100 * h["inscope"]).round(2))),
                   "oos_minus_inscope_pts": dict(zip(h["encoder"], (100 * (h["absorbed"] - h["inscope"])).round(2))),
                   "n_oos_lo_above_uniform": int((100 * h["lo"] > uni).sum()),
                   "n_oos_ci_contains_inscope": int(((h["lo"] <= h["inscope"]) & (h["inscope"] <= h["hi"])).sum())}
    # OOS minus in-scope: Newcombe hybrid-score 95% CI per encoder (independent query sets, Wilson ends)
    h["in_lo"] = ref.loc[h["encoder"], "in_lo"].to_numpy()
    h["in_hi"] = ref.loc[h["encoder"], "in_hi"].to_numpy()
    dd = h["absorbed"] - h["inscope"]
    nlo = dd - np.sqrt((h["absorbed"] - h["lo"]) ** 2 + (h["in_hi"] - h["inscope"]) ** 2)
    nhi = dd + np.sqrt((h["hi"] - h["absorbed"]) ** 2 + (h["inscope"] - h["in_lo"]) ** 2)
    values["c"]["oos_minus_inscope_newcombe_ci_pts"] = {e: [round(100 * a, 2), round(100 * b, 2), round(100 * c_, 2)]
                                                        for e, a, b, c_ in zip(h["encoder"], dd, nlo, nhi)}
    values["c"]["n_diff_ci_contains_0"] = int(((nlo <= 0) & (nhi >= 0)).sum())
    values["c"]["n_diff_ci_below_0"] = int((nhi < 0).sum())
    values["c"]["n_diff_ci_above_0"] = int((nlo > 0).sum())
    rng = np.random.default_rng(0)
    bs = [float(np.mean(rng.choice(dd.to_numpy(), len(dd)))) for _ in range(4000)]
    values["c"]["mean_oos_minus_inscope_pts_encoder_boot"] = [round(100 * float(dd.mean()), 2),
                                                              round(100 * float(np.percentile(bs, 2.5)), 2),
                                                              round(100 * float(np.percentile(bs, 97.5)), 2)]
    values["c"]["tier_note"] = ("only E-H5-1 (OOS absorbed > 6.7%) was hashed; the in-scope reference was added "
                                "post hoc in figure review round 2")
    alt = ("Three panels on embedders, test split. (a) Line chart on a log axis of the number of options: the busiest "
           "option's picks divided by its value under a chance model with errors spread uniformly rises from about "
           "1.1 times at 8 options to about 2 times at the full option set on CLINC150 and BANKING77. (b) Dot strips: "
           "abstaining on the least confident 10 or 20 percent of queries raises the share of errors that land on hub "
           "options by about 3 to 4 points on average, in most of the 20 encoder and dataset cells. (c) Dot plot with "
           "95 percent intervals for eight encoders: the 10 busiest options take about 8 to 14 percent of CLINC150 "
           "out-of-scope queries, about the same as their share of in-scope picks (about 9 to 13 percent, black "
           "ticks), and above a uniform share of 6.7 percent.")
    save(fig, version, "fig4_hubs", values, alt)


if __name__ == "__main__":
    build(version_arg())
