"""Figure 12: Arm B correction gains per decision model (CLINC150 dev), from results/decision/arm_b_dev.csv."""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ONEDRIVE = Path(r"C:\Users\user\OneDrive\Papers\hubness\progress\figures")
NAMES = {"kev-0.8b": "Kev 0.8B (open)", "openjev-1.7b": "OpenJev 1.7B (open)", "or-kev-4b": "Kev 4B",
         "openai-decisions": "OpenAI Decisions", "or-jev-1.14": "Jev 1.14 (OpenRouter)", "jev-1.14": "Jev 1.14 (TypeSafe)",
         "gemini-decision-1": "Gemini Decision 1", "or-drex-v2": "DREX v2", "or-d1-ultra": "d1-ultra",
         "or-ms-decision-1": "Microsoft Decision 1", "pplx-decider": "Perplexity Decider",
         "pplx-decider-flash": "Perplexity Decider Flash", "or-clef-flash": "Clef flash"}
C = [("csls", "CSLS", "#0072B2", -0.22), ("inverted_softmax", "Inverted softmax", "#E69F00", 0),
     ("sinkhorn", "Sinkhorn", "#009E73", 0.22)]   # Okabe-Ito


def main():
    d = pd.read_csv(ROOT / "results" / "decision" / "arm_b_dev.csv")
    raw = d[d.correction == "raw"].set_index("model")["acc"].sort_values()
    g = d[d.correction.isin([c for c, *_ in C])]
    weak = sorted(g[(g.gain > 0) & (g.p_holm < 0.05)].model.unique())
    top = 100 * g[~g.model.isin(weak)].gain.max()
    fig, ax = plt.subplots(figsize=(9, 6.6))
    for j in range(0, len(raw), 2):
        ax.axhspan(j - 0.5, j + 0.5, color="#f2f2f2", zorder=0)
    for j, m in enumerate(raw.index):
        for c, lab, col, off in C:
            r = d[(d.model == m) & (d.correction == c)].iloc[0]
            ax.errorbar(100 * r.gain, j + off, xerr=[[100 * (r.gain - r.gain_lo)], [100 * (r.gain_hi - r.gain)]],
                        fmt="o", ms=5, color=col, lw=1.5, label=lab if j == 0 else None)
    ax.axvline(0, color="#555", lw=1)
    ax.set_yticks(range(len(raw)))
    ax.set_yticklabels([f"{NAMES.get(m, m)}  ({100 * raw[m]:.1f}%)" for m in raw.index])
    ax.set_xlabel("Accuracy change vs raw, percentage points (95% bootstrap CI)")
    fig.suptitle(f"Corrections help only the {len(weak)} weakest decision models; on the other {len(raw) - len(weak)},\n"
                 f"no gain is above {top:.1f} point and Sinkhorn mostly hurts", x=0.01, ha="left", fontsize=12)
    ax.set_title("CLINC150 dev, K = 150, 600 queries; sorted by raw accuracy (in brackets)", loc="left", fontsize=9.5, color="#444")
    ax.legend(loc="lower left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(-0.6, len(raw) - 0.4)
    em = 100 * d[d.correction == "em_prior"].gain
    fig.text(0.01, 0.005, f"EM prior omitted: it collapses on every model ({em.max():.1f} to {em.min():.1f} points).".replace("-", "−"),
             fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = ROOT / "results" / "progress" / "figures" / "12_arm_b_dev_gains.png"
    fig.savefig(out, dpi=160)
    if ONEDRIVE.exists():
        shutil.copy(out, ONEDRIVE / out.name)


if __name__ == "__main__":
    main()
