"""Iteration 6+ figures: 2026 open embedders on the CLINC150 *dev* split (exploratory, test untouched).

    python scripts/dev2026_plots.py [out_dir]

Reads every finished encoder of results/pilot2026_dev*/<run>/ (correct__*.npz and tests__*.csv are written per
encoder while a run is still going, so the figures can be refreshed mid-run). Writes:
  7_dev2026_encoders.png  high level: accuracy at K=150 per encoder, raw vs each correction
  8_f2llm_ladder.png      H3 preview: F2LLM-v2 size ladder at a common 256-dim cut (+ full-dim points)
  9_dev2026_gains.png     low level: gain over raw per correction with 95% bootstrap CIs
and results/progress/dev2026_k150.csv with the numbers behind them.
Okabe-Ito hues fixed per correction (same as progress_plots.py); every series is direct-labelled.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from progress_plots import COLOR, GRID, INK, MUTED, NAME, spread, title  # noqa: E402,F401

COLOR = {**COLOR, "sinkhorn": "#E69F00", "nnn": "#56B4E9"}
NAME = {**NAME, "sinkhorn": "Sinkhorn", "nnn": "NNN"}
ORDER = ["raw", "centring", "option_prior", "csls", "inverted_softmax", "nnn", "sinkhorn"]
SIZE_M = {"80m": 80, "160m": 160, "330m": 330, "0.6b": 600, "1.7b": 1700, "4b": 4000}
LABEL = {"bge-large": "BGE-large (2023 anchor)", "granite-r2-311m": "Granite r2 311M", "embeddinggemma-2": "EmbeddingGemma-2",
         "harrier-0.6b": "harrier 0.6B", "qwen3-embed-0.6b": "Qwen3-Emb 0.6B", "qwen3-embed-4b": "Qwen3-Emb 4B"}


def label(enc: str) -> str:
    if enc.startswith("f2llm-v2-"):
        s = enc.removeprefix("f2llm-v2-")
        return f"F2LLM-v2 {s.replace('-d256', '').upper()}" + (" @256d" if s.endswith("-d256") else " full-dim")
    return LABEL.get(enc, enc)


def collect() -> pd.DataFrame:
    rows = []
    for run in sorted(ROOT.glob("results/pilot2026_dev*/*")):
        if run.name.startswith("_") or not run.is_dir():
            continue
        for f in run.glob("correct__*__clinc150__name.npz"):
            enc = f.name.split("__")[1]
            C = np.load(f)
            T = pd.read_csv(run / f"tests__{enc}__clinc150__name.csv").set_index("correction")
            for c in C.files:
                r = {"run": run.parent.name + "/" + run.name, "encoder": enc, "correction": c,
                     "acc": float(C[c].mean()), "n": int(C[c].size)}
                if c in T.index:
                    r.update(gain=T.loc[c, "gain"], gain_lo=T.loc[c, "gain_lo"], gain_hi=T.loc[c, "gain_hi"],
                             p_holm=T.loc[c, "p_holm"], fixes=int(T.loc[c, "b_only"]), breaks=int(T.loc[c, "a_only"]))
                rows.append(r)
    df = pd.DataFrame(rows).drop_duplicates(["encoder", "correction"], keep="last")
    return df


def fig_encoders(df, out):
    encs = df[df.correction == "raw"].sort_values("acc").encoder.tolist()
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(encs) + 1.4))
    for i, e in enumerate(encs):
        d = df[df.encoder == e].set_index("correction").acc * 100
        ax.plot([d.min(), d.max()], [i, i], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        for c in ["raw", "csls", "inverted_softmax", "sinkhorn"]:
            if c in d:
                ax.scatter(d[c], i, s=60 if c in ("raw", "sinkhorn") else 36, color=COLOR[c], zorder=3,
                           edgecolor="white", linewidth=1.5)
        ax.annotate(f"{d['raw']:.1f} → {d.max():.1f}", (d.max(), i), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(encs)), [label(e) for e in encs])
    ax.set_xlabel("accuracy at K = 150 on CLINC150 dev (%)")
    for c in ["raw", "csls", "inverted_softmax", "sinkhorn"]:
        ax.scatter([], [], color=COLOR[c], label=NAME[c], s=40)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    best = df.loc[df.acc.idxmax()]
    raw = df[df.correction == "raw"].set_index("encoder").acc
    top_raw = raw.idxmax()
    head = (f"{label(top_raw)} is the strongest encoder before correction" if top_raw != "bge-large"
            else "None of the 2026 encoders tested so far beats the 2023 BGE-large anchor")
    title(fig, head,
          f"Best so far on dev: {NAME[best.correction]} on {label(best.encoder)}, {best.acc * 100:.1f}% "
          f"({len(encs)} encoders, n = {int(best.n)} dev queries, all 150 intents as options)")
    fig.savefig(out / "7_dev2026_encoders.png")
    plt.close(fig)


def fig_ladder(df, out):
    lad = df[df.encoder.str.startswith("f2llm-v2-")].copy()
    if lad.empty:
        return
    lad["size"] = lad.encoder.str.replace("f2llm-v2-", "").str.replace("-d256", "").map(SIZE_M)
    lad["cut"] = np.where(lad.encoder.str.endswith("-d256"), "256d", "full")
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ends = []
    for c in ["raw", "inverted_softmax", "sinkhorn"]:
        d = lad[(lad.correction == c) & (lad.cut == "256d")].sort_values("size")
        if d.empty:
            continue
        ax.plot(d["size"], d.acc * 100, color=COLOR[c], lw=2, marker="o", ms=6, mec="white", mew=1.5)
        f = lad[(lad.correction == c) & (lad.cut == "full")]
        ax.scatter(f["size"], f.acc * 100, marker="D", s=40, facecolor="white", edgecolor=COLOR[c], lw=1.8, zorder=3)
        ends.append((d["size"].iloc[-1], d.acc.iloc[-1] * 100, NAME[c]))
    for (x, _, t), y in zip(ends, spread([e[1] for e in ends], 2.2)):
        ax.annotate(t, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    anchor = df[(df.encoder == "bge-large") & (df.correction == "raw")].acc
    if len(anchor):
        ax.axhline(anchor.iloc[0] * 100, color=MUTED, lw=1, ls="--")
        ax.annotate("BGE-large raw", (lad["size"].min(), anchor.iloc[0] * 100), xytext=(0, 4),
                    textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xticks(sorted(lad["size"].unique()), [f"{s}M" if s < 1000 else f"{s / 1000:g}B" for s in sorted(lad["size"].unique())])
    ax.minorticks_off()
    ax.set_xlabel("F2LLM-v2 parameters (log scale); circles = 256-dim Matryoshka cut, open diamonds = full dimension")
    ax.set_ylabel("accuracy at K = 150 (%)")
    r = lad[(lad.correction == "raw") & (lad.cut == "256d")].sort_values("size").acc.to_numpy()
    mono = len(r) > 1 and bool(np.all(np.diff(r) > 0))
    title(fig, "H3 preview: " + ("accuracy rises with every size step in the F2LLM-v2 ladder" if mono
                                 else "accuracy does not rise at every size step in the F2LLM-v2 ladder") +
          f" ({len(r)} sizes so far)",
          "Same family, same instruction, same 256 dimensions, so size is the only thing that changes")
    fig.savefig(out / "8_f2llm_ladder.png")
    plt.close(fig)


def fig_gains(df, out):
    g = df[df.correction != "raw"].dropna(subset=["gain"])
    encs = df[df.correction == "raw"].sort_values("acc").encoder.tolist()
    cors = [c for c in ORDER if c in g.correction.unique()]
    fig, axes = plt.subplots(1, len(cors), figsize=(2.05 * len(cors) + 1.6, 0.36 * len(encs) + 1.6), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), cors):
        d = g[g.correction == c].set_index("encoder").reindex(encs)
        y = np.arange(len(encs))
        sig = d.p_holm < 0.05
        ax.hlines(y, d.gain_lo * 100, d.gain_hi * 100, color=COLOR[c], lw=2)
        ax.scatter(d.gain * 100, y, color=np.where(sig, COLOR[c], "white"), edgecolor=COLOR[c], s=34, lw=1.5, zorder=3)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(NAME[c], color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("points vs raw")
    np.atleast_1d(axes)[0].set_yticks(range(len(encs)), [label(e) for e in encs])
    always = [NAME[c] for c in cors if ((g[g.correction == c].gain_lo > 0).all())]
    hurts = [NAME[c] for c in cors if ((g[g.correction == c].gain_hi < 0).any())]
    head = (" and ".join(always) + (" helps" if len(always) == 1 else " help") + " every encoder" if always
            else "No correction helps every encoder")
    if hurts:
        head += "; " + " and ".join(hurts) + (" hurts" if len(hurts) == 1 else " hurt") + " at least one"
    title(fig, head[0].upper() + head[1:],
          "Gain at K = 150 over raw cosine, 95% paired-bootstrap CI; filled = significant after Holm (p < 0.05)")
    fig.savefig(out / "9_dev2026_gains.png")
    plt.close(fig)


HL = {"bge-large": "#0072B2", "harrier-0.6b": "#CC79A7", "qwen3-embed-0.6b": "#009E73"}   # highlighted; rest grey


def cells() -> pd.DataFrame:
    fs = [f for f in sorted(ROOT.glob("results/pilot2026_dev*/*/cells.csv")) if not f.parent.name.startswith("_")]
    return pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["encoder", "K", "correction"], keep="last") if fs else None


def fig_kcurve(c, out):
    """Low level: hub concentration of raw cosine and the Sinkhorn gain, both against K."""
    raw = c[c.correction == "raw"].pivot(index="K", columns="encoder", values="top10_pick_over_true")
    acc = c.pivot_table(index=["K", "correction"], columns="encoder", values="acc")
    gain = (acc.xs("sinkhorn", level="correction") - acc.xs("raw", level="correction")) * 100
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, d, yl in [(axes[0], raw, "top-10 options: picks per true query (raw cosine)"),
                      (axes[1], gain, "Sinkhorn gain over raw (points)")]:
        for e in [e for e in d.columns if e not in HL] + [e for e in HL if e in d.columns]:
            hl = e in HL
            ax.plot(d.index, d[e], color=HL.get(e, "#BBBBBB"), lw=2.2 if hl else 1.2, marker="o",
                    ms=5 if hl else 3, mec="white", mew=1, zorder=3 if hl else 2)
        ends = [(e, d[e].iloc[-1]) for e in HL if e in d.columns]
        for (e, _), y in zip(ends, spread([v for _, v in ends], 0.06 * (d.max().max() - d.min().min()))):
            ax.annotate(label(e), (d.index[-1], y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=HL[e])
        ax.set_xscale("log")
        ax.set_xticks(d.index, [str(k) for k in d.index])
        ax.minorticks_off()
        ax.set_xlabel("options shown (K, log scale)")
        ax.set_ylabel(yl)
        ax.set_xlim(right=d.index[-1] * 2.6)
    axes[0].annotate("grey: the other 2026 encoders", (0.02, 0.96), xycoords="axes fraction", fontsize=8, color=MUTED, va="top")
    rises = int((raw.diff().iloc[1:] > 0).all().sum())
    grows = int((gain.diff().iloc[1:] > 0).all().sum())
    title(fig, f"Hubs strengthen with K for {rises} of {raw.shape[1]} encoders; the Sinkhorn gain grows at every "
               f"step for {grows} of {gain.shape[1]}",
          "CLINC150 dev, 30 random option subsets per K (K = 150 is all intents); 1.0 = an option is picked no more "
          "often than it is true")
    fig.savefig(out / "10_dev2026_kcurve.png")
    plt.close(fig)


def fig_hub_vs_gain(c, out):
    """Does an encoder's raw hub concentration at max K predict how much the best correction recovers?"""
    k = c.K.max()
    d = c[c.K == k].pivot(index="encoder", columns="correction", values="acc")
    hub = c[(c.K == k) & (c.correction == "raw")].set_index("encoder").top10_pick_over_true
    g = (d.sinkhorn - d.raw) * 100
    from scipy.stats import spearmanr
    rho = spearmanr(hub, g.reindex(hub.index)).statistic
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for e in hub.index:
        ax.scatter(hub[e], g[e], s=46, color=HL.get(e, "#7A7A7A"), edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(label(e), (hub[e], g[e]), xytext=(6, 3), textcoords="offset points", fontsize=7.8, color=INK)
    ax.set_xlabel(f"hub concentration of raw cosine at K = {k} (top-10 picks per true query)")
    ax.set_ylabel(f"Sinkhorn gain at K = {k} (points)")
    head = ("Encoders with stronger hubs gain more from Sinkhorn" if rho >= 0.5 else
            "Raw hub concentration only weakly tracks the Sinkhorn gain across encoders")
    title(fig, f"{head} (Spearman ρ = {rho:.2f}, {len(hub)} encoders)",
          "Exploratory, CLINC150 dev only; a preview of the hub-to-gain link, not a confirmatory test")
    fig.savefig(out / "11_dev2026_hub_vs_gain.png")
    plt.close(fig)
    return rho


def main(out=None):
    out = Path(out) if out else ROOT / "results" / "progress" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(ROOT / "results" / "progress" / "dev2026_k150.csv", index=False)
    fig_encoders(df, out)
    fig_ladder(df, out)
    fig_gains(df, out)
    c = cells()
    if c is not None:
        fig_kcurve(c, out)
        print("Spearman rho hub vs Sinkhorn gain:", round(fig_hub_vs_gain(c, out), 3))
    print(df.pivot(index="encoder", columns="correction", values="acc").mul(100).round(1).to_string())
    return df


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
