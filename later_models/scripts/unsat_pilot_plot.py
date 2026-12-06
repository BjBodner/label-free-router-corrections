"""Figure 16: unsaturated-dataset pilot (dev only).

Left: raw accuracy of each closed decision API on each candidate dataset (600 exploratory dev queries, Wilson 95% CI);
the 40-85% keep band shaded.
Right: the five pre-registered predictions R1-R5 (docs/unsat_replication_prereg.md), pooled over the three APIs:
the exploratory estimate (dev queries 0-599, where the pattern was picked) and the replication (600-1199, unseen),
each with a paired-bootstrap 95% CI.
"""
import importlib.util
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import stats  # noqa: E402

spec = importlib.util.spec_from_file_location("rep", ROOT / "scripts" / "unsat_replication.py")
REP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(REP)

ONEDRIVE = Path(r"C:\Users\user\OneDrive\Papers\hubness\progress\figures")
FIG = ROOT / "results" / "progress" / "figures"
OUT = ROOT / "results" / "unsat_pilot"
DS_NAME = {"ledgar": "LEDGAR (K=100)", "massive_sw": "MASSIVE Swahili (60)", "massive_am": "MASSIVE Amharic (60)",
           "mtop_en": "MTOP English (113)", "wos": "Web of Science (142)", "empathetic": "EmpatheticDialogues (32)"}
API = {"jev-1.14": ("Jev 1.14", "#0072B2", "o"), "openai-decisions": ("OpenAI Decisions", "#E69F00", "s"),
       "gemini-decision-1": ("gemini-decision-1", "#009E73", "D")}
NICE = {"raw": "raw", "raw+prior": "prior alone", "csls": "CSLS", "knn_smooth+prior": "kNN smoothing + prior"}
SHORT = {"wos": "WoS", "massive_sw": "MASSIVE-sw", "mtop_en": "MTOP"}


def pooled(R, base, meth):
    a = np.concatenate([R[m][base] for m in REP.MODELS]).astype(float)
    b = np.concatenate([R[m][meth] for m in REP.MODELS]).astype(float)
    bs = stats.paired_bootstrap(lambda x: x.mean(), a, b)
    return 100 * bs["diff"], 100 * bs["lo"], 100 * bs["hi"]


def main():
    s = pd.read_csv(OUT / "screen.csv")
    rep = pd.read_csv(OUT / "replication.csv").set_index("id")
    order = s.groupby("dataset").acc.mean().sort_values().index.tolist()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.55})
    ax.axvspan(40, 85, color="#EDEDED", zorder=0)
    for j, (m, (lab, col, mk)) in enumerate(API.items()):
        g = s[s.model == m].set_index("dataset")
        for i, d in enumerate(order):
            r = g.loc[d]
            y = i + (j - 1) * 0.22
            ax.plot([100 * r.acc_lo, 100 * r.acc_hi], [y, y], color=col, lw=1.5)
            ax.scatter(100 * r.acc, y, color=col, marker=mk, s=30, zorder=3, label=lab if i == 0 else None)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([DS_NAME[d] for d in order], fontsize=9)
    ax.set_xlabel("raw accuracy, % (600 dev queries; grey = 40-85% keep band)")
    ax.set_xlim(40, 100)
    ax.set_title("A. The six candidates are not saturated", loc="left", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    cache = {}
    for i, (pid, name, base, meth, kind) in enumerate(REP.PRED):
        if name not in cache:
            cache[name] = REP.correctness(name, 0, 600)
        e = pooled(cache[name], base, meth)
        r = rep.loc[pid]
        rr = (100 * r["diff"], 100 * r["lo"], 100 * r["hi"])
        for k, (v, col, mk, lab) in enumerate([(e, "#BBBBBB", "o", "exploratory (queries 0-599, pattern picked here)"),
                                               (rr, "#0072B2", "D", "replication (600-1199, unseen)")]):
            y = i + (k - 0.5) * 0.3
            bx.plot([v[1], v[2]], [y, y], color=col, lw=2)
            bx.scatter(v[0], y, color=col, marker=mk, s=36, zorder=3, label=lab if i == 0 else None)
        verdict = "supported" if r["supported"] else "not supported"
        bx.text(1.02, i, verdict, transform=bx.get_yaxis_transform(), va="center", fontsize=8.5,
                color="#0072B2" if r["supported"] else "#D55E00", fontweight="bold")
    if any(k == "within2" for *_, k in REP.PRED):
        i5 = [i for i, p in enumerate(REP.PRED) if p[4] == "within2"][0]
        bx.add_patch(plt.Rectangle((-2, i5 - 0.45), 4, 0.9, color="#56B4E9", alpha=0.15, zorder=0))
    bx.axvline(0, color="#555", lw=1)
    bx.set_yticks(range(len(REP.PRED)))
    bx.set_yticklabels([f"{pid} {SHORT[n]}: {NICE[m]}\n    vs {NICE[b]}" for pid, n, b, m, _ in REP.PRED], fontsize=8.5)
    bx.invert_yaxis()
    bx.set_xlabel("accuracy change, points (pooled over 3 APIs, ~1,800 query-API pairs; 95% CI)")
    bx.set_title("B. Pre-registered replication (R5 shaded: predicted within ±2)", loc="left", fontsize=10.5)
    bx.spines[["top", "right"]].set_visible(False)
    bx.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
    n_sup = int(rep.supported.sum())
    fig.suptitle(f"On Web of Science the bank helps the closed decision APIs on unseen queries ({rep.loc['R1', 'diff'] * 100:+.1f} "
                 f"points, kNN smoothing + prior vs the prior alone); on MTOP\nthe train frequencies alone give "
                 f"{rep.loc['R4', 'diff'] * 100:+.1f}; the MASSIVE Swahili gain did not replicate "
                 f"({rep.loc['R3', 'diff'] * 100:+.1f}). {n_sup} of 5 predictions supported",
                 x=0.01, ha="left", fontsize=11.5)
    fig.subplots_adjust(left=0.14, right=0.89, top=0.84, bottom=0.2)
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "16_unsat_pilot.png"
    fig.savefig(out, dpi=160)
    if ONEDRIVE.exists():
        shutil.copy(out, ONEDRIVE / out.name)
    print(out)


if __name__ == "__main__":
    main()
