"""fig9_api_bank_gain (EXPLORATORY, dev splits, POST HOC): bank-attributable gain vs raw accuracy for closed
decision APIs.

One marker per closed-API model-dataset pair (results/api_dev/cross_pair.csv):
  y = (kNN smoothing + label prior) - (raw + label prior), in accuracy points: the part of the gain that needs
      the unlabelled bank;
  x = raw accuracy (%).
Groups (counts printed in the legend, and they sum to the total): the four standard datasets (blue circles); the
harder datasets other than WoS and LEDGAR (orange squares); Web of Science (filled vermillion diamonds; its test-split
gain was later confirmed under a separate pre-registration); LEDGAR (filled black triangles; its test-split null was
confirmed under a third pre-registration). These are development-split points. Dotted line at 0. Okabe-Ito colours
plus marker shapes.

2026-12-04: legend counts reconciled with the text (standard + harder = all pairs, WoS and LEDGAR counted inside
"harder"), LEDGAR marked, "kNN smoothing" spelled out.

    python paper/scripts/make_fig_api_dev.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fig_common import BLACK, BLUE, GREY, ORANGE, ROOT, VERM, plt, save, style  # noqa: E402


def main():
    d = pd.read_csv(ROOT / "results" / "api_dev" / "cross_pair.csv")
    d = d[d.closed_api.astype(str) == "True"].copy()
    d["x"], d["y"] = d.acc * 100, d.bank_knn * 100
    style(7.5)
    fig, ax = plt.subplots(figsize=(3.3, 2.45))
    ax.axhline(0, color=GREY, ls=":", lw=0.8, zorder=1)
    std = d[d.source == "armB_dev"]
    hard = d[d.source == "unsat_pilot"]
    pil = hard[~hard.dataset.isin(["wos", "ledgar"])]
    wos, led = hard[hard.dataset == "wos"], hard[hard.dataset == "ledgar"]
    assert len(std) + len(hard) == len(d)
    ax.scatter(std.x, std.y, s=14, marker="o", facecolor="none", edgecolor=BLUE, lw=0.9, zorder=3,
               label=f"standard datasets ({len(std)})")
    ax.scatter(pil.x, pil.y, s=14, marker="s", facecolor="none", edgecolor=ORANGE, lw=0.9, zorder=3,
               label=f"harder: other ({len(pil)})")
    ax.scatter(wos.x, wos.y, s=26, marker="D", facecolor=VERM, edgecolor=BLACK, lw=0.6, zorder=4,
               label=f"harder: Web of Science ({len(wos)})")
    ax.scatter(led.x, led.y, s=26, marker="^", facecolor=BLACK, edgecolor="white", lw=0.5, zorder=4,
               label=f"harder: LEDGAR ({len(led)})")
    ax.set_xlabel("Raw accuracy of the decision API (%)")
    ax.set_ylabel("Bank gain (points): (kNN smoothing\n+ prior) − (raw + prior)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.32, -0.2), ncol=2, handletextpad=0.3,
              columnspacing=0.8, title=f"{len(d)} model–dataset pairs: {len(std)} standard + {len(hard)} harder",
              title_fontsize=7, alignment="left")
    save(fig, "fig9_api_bank_gain", printed_width_in=0.55 * 6.5)


if __name__ == "__main__":
    main()
