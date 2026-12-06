"""Figure 13: Arm B across datasets. One point per (decision model, dataset): raw accuracy vs the accuracy change from
each correction, with 95% bootstrap CIs. Reads results/decision/arm_b_dev*.csv."""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ONEDRIVE = Path(r"C:\Users\user\OneDrive\Papers\hubness\progress\figures")
DS = {"clinc150": ("CLINC150 (K=150)", "#0072B2", "o"), "banking77": ("BANKING77 (K=77)", "#E69F00", "s"),
      "hwu64": ("HWU64 (K=64)", "#009E73", "^"), "massive_en": ("MASSIVE (K=60)", "#CC79A7", "D")}   # Okabe-Ito
CORR = [("csls", "CSLS"), ("inverted_softmax", "Inverted softmax"), ("sinkhorn", "Sinkhorn")]


def load() -> pd.DataFrame:
    fs = sorted((ROOT / "results" / "decision").glob("arm_b_dev*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["dataset"] = d["dataset"].fillna("clinc150")
    d = d[d.model != "or-jev-1.14"]           # same model as jev-1.14 via another host; counted once
    raw = d[d.correction == "raw"].set_index(["model", "dataset"])["acc"]
    d["raw"] = [raw[(m, s)] for m, s in zip(d.model, d.dataset)]
    return d


def main():
    d = load()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    notes = []
    for ax, (c, lab) in zip(axes, CORR):
        g = d[d.correction == c]
        for s, (name, col, mk) in DS.items():
            h = g[g.dataset == s]
            if h.empty:
                continue
            ax.errorbar(100 * h.raw, 100 * h.gain, yerr=[100 * (h.gain - h.gain_lo), 100 * (h.gain_hi - h.gain)],
                        fmt=mk, ms=5, color=col, lw=1, alpha=0.9, label=name)
        ax.axhline(0, color="#555", lw=1)
        rho = spearmanr(g.raw, g.gain).statistic
        n_up, n_down = int((g.gain_lo > 0).sum()), int((g.gain_hi < 0).sum())
        ax.set_title(f"{lab}: helps {n_up}, hurts {n_down} of {len(g)}  (ρ = {rho:.2f})", loc="left", fontsize=10)
        ax.set_xlabel("Raw accuracy (%)")
        ax.spines[["top", "right"]].set_visible(False)
        notes.append((lab, n_up, n_down, len(g), rho))
    axes[0].set_ylabel("Accuracy change vs raw, points (95% CI)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    sk = d[d.correction == "sinkhorn"]
    n_sk_down, n_pairs = int((sk.gain_hi < 0).sum()), len(sk)
    by_ds = sk.groupby("dataset").gain.mean()
    worst_ds = DS[by_ds.idxmin()][0].split(" (")[0]
    up = d[d.correction.isin(["csls", "inverted_softmax"]) & (d.gain_lo > 0)].groupby(["model", "dataset"]).ngroups
    fig.suptitle(f"Across {n_pairs} model–dataset pairs, Sinkhorn significantly hurts {n_sk_down}; CSLS or inverted softmax "
                 f"helps {up}\n{worst_ds} is hurt most (mean Sinkhorn change {100 * by_ds.min():+.1f} points)",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, "Dev splits only, 600 dev and 300 bank queries per pair; all options shown in a seeded shuffle. "
             "ρ: Spearman correlation of raw accuracy with the gain.", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = ROOT / "results" / "progress" / "figures" / "13_arm_b_cross_dataset.png"
    fig.savefig(out, dpi=160)
    if ONEDRIVE.exists():
        shutil.copy(out, ONEDRIVE / out.name)
    for n in notes:
        print(n)


if __name__ == "__main__":
    main()
