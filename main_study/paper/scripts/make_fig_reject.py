"""Figure 8 (D5, exploratory): OOS AUROC by reject mechanism and kind of out-of-scope query.

Reads the per-encoder rows of the D5 run (read-only) and draws two panels sharing the mechanism rows:
  left  = CLINC150 real out-of-scope queries (diffuse), one hollow dot per open encoder, filled dot = mean;
  right = held-out intents (the unserved intent recurs in traffic), one hollow dot per dataset (mean of the 5 open
          encoders), filled dot = mean of the 4 datasets.
Dashed line: centring + IS confidence alone (M0 on centring + IS) in that panel; dotted line: chance (0.5).
2026-12-04: names unified ("centring + IS"); the "chance" and "centring + IS alone" line labels sit on different
levels (they overlapped in the right panel); text checked for clipping and for 7 pt at 	extwidth.

Paper build (test split; the default; it refuses to run before the test rows exist):
    python paper/scripts/make_fig_reject.py
Layout check on validation rows (never into the paper's figs folder):
    python paper/scripts/make_fig_reject.py --src results/reject_rehearsal/rows.csv --out <scratch dir>
"""
import argparse
from pathlib import Path

import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fig_common import plt, save, style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "paper" / "latex" / "figs"
OPEN5 = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
HELDOUT = ["clinc150_holdout", "banking77_holdout", "hwu64_holdout", "massive_en_holdout"]
BLUE, ORANGE, VERM, GREY, BLACK, GREEN, PURPLE = ("#0072B2", "#E69F00", "#D55E00", "#999999", "#000000",
                                                   "#009E73", "#CC79A7")
POOL = ("gen", 100)  # the pre-registered pool for T1-T5
# (label, base, mech, colour). M3-M6 score confidence independently of the base, so one row each (Sinkhorn base).
ROWS = [
    ("raw cosine (M0)", "raw", "M0", GREY),
    ("Sinkhorn (M0)", "sinkhorn", "M0", VERM),
    ("kNN smoothing* (M0)", "x_knn_smooth", "M0", PURPLE),
    ("Sinkhorn + “none of these” (M1)", "sinkhorn", "M1", VERM),
    ("pool term of M3 alone (M3p)", "sinkhorn", "M3p", GREY),
    ("OOS pool − traffic density (M3)", "sinkhorn", "M3", GREY),
    ("decide with any, score with centring + IS (M4)", "sinkhorn", "M4", ORANGE),
    ("centring + IS + traffic density* (M6)", "sinkhorn", "M6", GREEN),
    ("centring + IS + OOS pool − density (M5)", "sinkhorn", "M5", BLUE),
]
POOLED = {"M2", "M3", "M3p", "M5"}


def pick(d, base, mech):
    q = (d.base == base) & (d.mech == mech)
    if mech in POOLED:
        q &= (d.pool_src == POOL[0]) & (d.pool_n.astype(int) == POOL[1])
    return d[q]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "results" / "reject_test" / "rows.csv"))
    ap.add_argument("--out", default=str(FIGS))
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if not src.exists():
        raise SystemExit(f"{src} not found: the D5 test rows are not in yet")
    if out.resolve() == FIGS.resolve() and "rehearsal" in str(src):
        raise SystemExit("validation rows never go into the paper's figures")
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(src)
    d = d[d.encoder.isin(OPEN5)]

    style(7.5)
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.75), sharey=True, gridspec_kw={"wspace": 0.08})
    ys = list(range(len(ROWS)))[::-1]
    for ax, panel in zip(axes, ["clinc_real", "heldout"]):
        if panel == "clinc_real":
            sub = d[d.variant == "clinc_real"]
            unit, title = "encoder", "CLINC150 real out-of-scope\nqueries (diffuse)"
        else:
            sub = d[d.variant.isin(HELDOUT)]
            unit, title = "variant", "Held-out intents, 4 datasets\n(recur in traffic)"
        cis = pick(sub, "centring_inverted_softmax", "M0").groupby(unit).oos_auroc.mean().mean()
        ax.axvline(cis, color=ORANGE, ls=(0, (4, 2)), lw=0.8, zorder=1)
        ax.axvline(0.5, color=GREY, ls=":", lw=0.8, zorder=1)
        for y, (_, base, mech, col) in zip(ys, ROWS):
            pts = pick(sub, base, mech).groupby(unit).oos_auroc.mean()
            if pts.empty:
                continue
            ax.scatter(pts.values, [y] * len(pts), s=12, facecolors="none", edgecolors=col, lw=0.7, zorder=2)
            ax.scatter([pts.mean()], [y], s=26, color=col, edgecolors=BLACK if col != BLACK else "white", lw=0.4,
                       zorder=3)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xlim(0.15, 1.0)
        ax.grid(axis="x", color="#eeeeee", lw=0.5, zorder=0)
        # line labels on two levels so they never overlap: chance at the bottom, centring + IS at the top
        ax.text(cis - 0.01, len(ROWS) - 0.4, "centring + IS alone", color="#B07800", fontsize=7, ha="right",
                va="bottom")
        ax.text(0.49, -0.55, "chance", color="#666666", fontsize=7, ha="right", va="bottom")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in ROWS])
    axes[0].set_ylim(-0.65, len(ROWS) + 0.15)
    fig.supxlabel("Out-of-scope AUROC (higher is better)", fontsize=7.5, x=0.62, y=-0.02)
    save(fig, "fig8_reject", out=out, printed_width_in=6.5)


if __name__ == "__main__":
    main()
