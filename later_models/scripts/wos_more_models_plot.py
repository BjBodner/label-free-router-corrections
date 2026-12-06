"""Figure 17: the two Web of Science gains per decision model (dev queries 0-1199, 95% paired-bootstrap CI).

Reads results/wos_more_models/{per_model,pooled}.csv (scripts/wos_more_models.py) and
results/wos_test/confirm_test.csv (the confirmatory test of the original three APIs).
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "wos_more_models"
FIG = ROOT / "results" / "progress" / "figures"
ONEDRIVE = Path(r"C:\Users\user\OneDrive\Papers\hubness\progress\figures")
NAME = {"or-ms-decision-1": "Microsoft-Decision-1", "or-d1-ultra": "Liquid D1-Ultra", "or-drex-v2": "Nace Drex v2",
        "or-clef-flash": "Cloudflare Clef-flash", "jev-1.14": "Jev 1.14", "openai-decisions": "OpenAI Decisions",
        "gemini-decision-1": "gemini-decision-1"}
TITLE = {"C1": "A. kNN smoothing + prior vs the prior alone", "C2": "B. CSLS (k = 10) vs raw"}


def main():
    pm = pd.read_csv(OUT / "per_model.csv")
    pool = pd.read_csv(OUT / "pooled.csv").set_index("id")
    test = pd.read_csv(ROOT / "results" / "wos_test" / "confirm_test.csv").set_index("id")
    pm = pd.concat([pm[pm.group == "original"], pm[pm.group == "new"]]).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    labels = [f"{NAME[m]}  ({100 * a:.0f}% raw)" for m, a in zip(pm.model, pm.acc_raw)]
    for ax, cid in zip(axes, ["C1", "C2"]):
        for i, r in pm.iterrows():
            col = "#0072B2" if r.group == "new" else "#999999"
            ax.plot([100 * r[f"{cid}_lo"], 100 * r[f"{cid}_hi"]], [i, i], color=col, lw=2)
            ax.scatter(100 * r[f"{cid}_diff"], i, color=col, s=40, zorder=3, marker="o" if r.group == "new" else "s")
        n = len(pm)
        for y, (d, lo, hi), col, mk, lab in [
                (n + 0.4, (test.loc[cid, "diff"], test.loc[cid, "lo"], test.loc[cid, "hi"]), "#999999", "D",
                 "original 3, TEST split (confirmatory)"),
                (n + 1.2, (pool.loc[cid, "diff"], pool.loc[cid, "lo"], pool.loc[cid, "hi"]), "#0072B2", "D",
                 "new 4, pooled (dev)")]:
            ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=3)
            ax.scatter(100 * d, y, color=col, marker=mk, s=60, zorder=3)
        ax.axhline(n - 0.3, color="#DDDDDD", lw=1)
        ax.axvline(0, color="#555555", lw=1)
        ax.set_title(TITLE[cid], loc="left", fontsize=10.5)
        ax.set_xlabel("accuracy change, points (95% CI)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(list(range(len(pm))) + [len(pm) + 0.4, len(pm) + 1.2])
    axes[0].set_yticklabels(labels + ["original 3, pooled, TEST", "new 4, pooled, dev"], fontsize=9)
    axes[0].invert_yaxis()
    rho = spearmanr(pm.max_pick_over_true, pm.C1_diff).statistic
    fig.suptitle(f"Both Web of Science gains are positive for all seven decision models and above zero for all four new "
                 f"ones: pooled over the new OpenRouter models\n{100 * pool.loc['C1', 'diff']:+.1f} (kNN smoothing + "
                 f"prior) and {100 * pool.loc['C2', 'diff']:+.1f} (CSLS). Grey = the three APIs the corrections were "
                 f"chosen on; blue = new models. Dev queries 0-1199",
                 x=0.01, ha="left", fontsize=10.5)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.85, bottom=0.12)
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "17_wos_more_models.png"
    fig.savefig(out, dpi=160)
    if ONEDRIVE.exists():
        shutil.copy(out, ONEDRIVE / out.name)
    print(out, f"spearman(skew, C1 gain) = {rho:.2f}",
          f"spearman(skew, C2 gain) = {spearmanr(pm.max_pick_over_true, pm.C2_diff).statistic:.2f}")


if __name__ == "__main__":
    main()
