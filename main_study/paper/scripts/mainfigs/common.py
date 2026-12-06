"""Shared paths, palette, style and loaders for the figures-plan drafts.

PAPER COPY (2026-12-04) of research_notes/figures_plan/scripts/common.py. Identical except that save() writes
paper/latex/figs/main_<name>.{png,pdf} and main_<name>_values.json instead of drafts/<version>/.

Read-only on every data file. Every number drawn or printed comes from the files below;
each figure script also writes the values it plotted to drafts/<version>/<fig>_values.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # .../hubness
HUBOPT = Path("C:/repos/hub-options")
CONS = ROOT / "results" / "consolidated"
REV1 = ROOT / "results" / "review_v1"
APIDEV = ROOT / "results" / "api_dev"
PLAN = ROOT / "research_notes" / "figures_plan"

# ---- palette: Okabe-Ito, validated with dataviz/scripts/validate_palette.js --pairs all ----
# blue family = embedders, orange family = decision models; darker = open weights, lighter = API.
CAT = {
    "Embedding (open)": "#0072B2",
    "Embedding (API)": "#56B4E9",
    "Decision model (open weights)": "#D55E00",
    "Decision model (API)": "#E69F00",
}
CAT_SHORT = {
    "Embedding (open)": "Open embedders",
    "Embedding (API)": "API embedders",
    "Decision model (open weights)": "Open decision models",
    "Decision model (API)": "API decision models",
}
CAT_ORDER = list(CAT)
GREEN = "#009E73"      # prior-aware corrections (Fig 3)
PURPLE = "#CC79A7"     # spare
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
GREY = "#9a9a9a"
DKGREY = "#555555"     # non-summary emphasis lines (black is reserved for summaries: means, pooled estimates)
LOSS_TINT = "#faf6f2"  # warm tint for "loses accuracy" region (v2: lighter)
LOSS = "#8c7b6b"       # warm grey for losses in Fig 1 bubbles
FONT_MIN = 6.5         # font floor for every text element (v2)
PRINT_W = 6.5          # paper/latex/main.tex: letterpaper, 1in margins -> \textwidth = 6.5 in; include at 1:1 (v3)
Y_GAIN = "Gain (accuracy points)"

# split encoding used in every figure: filled = test split, hollow = dev split (exploratory)


def badge(ax, text, y=1.005):
    """Status line (split / evidence tier) directly under the panel title, left-aligned, 6.5 pt grey."""
    ax.text(0.0, y, text, transform=ax.transAxes, fontsize=FONT_MIN, color=INK2, ha="left", va="bottom")


def signed_ticks(ax, axis="y", ticks=None):
    ticks = ticks if ticks is not None else (ax.get_yticks() if axis == "y" else ax.get_xticks())
    labs = ["0" if t == 0 else fmt_pts(t).replace(".0", "") for t in ticks]
    if axis == "y":
        ax.set_yticks(ticks)
        ax.set_yticklabels(labs)
    else:
        ax.set_xticks(ticks)
        ax.set_xticklabels(labs)


def cluster_boot(df, value="gain_pts", cluster="model", b=2000, seed=0):
    """Mean over cells and its 95% CI from a bootstrap that resamples clusters (models)."""
    g = df.groupby(cluster)[value].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    if len(g) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(b, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


FIGS = ROOT / "paper" / "latex" / "figs"   # paper copy (2026-12-04): renders go straight into the paper


def outdir(version: str) -> Path:
    d = FIGS  # was PLAN / "drafts" / version; the version argument is ignored in the paper copy
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, version: str, name: str, values: dict, alt: str):
    d = outdir(version)
    # Fixed physical width (review round 2): crop tight vertically, but pad the tight box horizontally to exactly
    # PRINT_W inches so every figure is included at 1:1 scale and fonts keep the same size across figures.
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w = tb.x1 - tb.x0
    pad = 0.03
    if w > PRINT_W:
        print(f"warning: {name} tight width {w:.2f} in exceeds {PRINT_W} in")
    extra = max((PRINT_W - w) / 2, 0.0)
    box = Bbox.from_extents(tb.x0 - extra, tb.y0 - pad, tb.x1 + extra, tb.y1 + pad)
    name = f"main_{name}"  # paper file names: main_fig2_headroom.*, main_fig3_skew.*, main_fig5_decision.*
    fig.savefig(d / f"{name}.png", bbox_inches=box)
    fig.savefig(d / f"{name}.pdf", bbox_inches=box)
    values = {"_alt_text": alt, "_excluded_cells": EXCLUDED_NOTE, **values}
    (d / f"{name}_values.json").write_text(json.dumps(values, indent=2, default=_np))
    plt.close(fig)
    print(f"wrote {d / name}.png/.pdf")


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# Cells excluded from every figure (parent session, 2026-12-04): EmbeddingGemma-2 on BANKING77 dev scores 99% raw;
# BANKING77 dev is carved from train, so likely train contamination. build_consolidated.py marks it in column 'flag'
# ("suspect: train contamination"); until that column exists, the rule below applies the same exclusion.
EXCLUDED_NOTE = ("EmbeddingGemma-2 on BANKING77 (dev) excluded: likely train contamination "
                 "(99% raw accuracy; BANKING77 dev is carved from train)")


def _suspect(d: pd.DataFrame) -> pd.Series:
    rule = (d["model"].astype(str).str.lower().str.contains("embeddinggemma-2")
            & (d["dataset"].astype(str).str.lower() == "banking77") & d["split"].astype(str).str.startswith("dev"))
    if "flag" in d.columns:
        rule = rule | d["flag"].fillna("").astype(str).str.contains("suspect")
    return rule


def drop_suspect(d: pd.DataFrame) -> pd.DataFrame:
    return d[~_suspect(d)].copy()


def load_long() -> pd.DataFrame:
    d = pd.read_csv(CONS / "all_results_long.csv")
    d["is_dev"] = d["split"].str.startswith("dev")
    return drop_suspect(d)


def version_arg(default="v1") -> str:
    return sys.argv[1] if len(sys.argv) > 1 else default


def fmt_pts(x: float) -> str:
    s = f"{x:+.1f}".replace("-", "\u2212")
    return s


def spread(ys, gap):
    """Return label y positions, in input order, moved apart so neighbours are at least `gap` apart."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)[order]
    for i in range(1, len(out)):
        if out[i] - out[i - 1] < gap:
            out[i] = out[i - 1] + gap
    # recentre so the block keeps the original mean
    out += (np.mean(np.array(ys)[order]) - out.mean()) * 0.5
    for i in range(1, len(out)):
        if out[i] - out[i - 1] < gap:
            out[i] = out[i - 1] + gap
    res = np.empty_like(out)
    res[order] = out
    return res


def load_long_merged() -> pd.DataFrame:
    """Consolidated long table, plus the 2026 open-embedder dev rows from hub-options embed_dev while the
    consolidated rebuild has not yet absorbed them (the parent session's build script will add them as
    split 'dev (full)', source 'hub-options embed_all_methods.csv'). Rows are tagged in column 'interim'."""
    d = load_long()
    d["interim"] = False
    # the older CLINC150 pilot rows (split 'dev', source pilot2026_dev) are superseded by the full-dev rows
    d = d[~((d["type"] == "Embedding (open)") & (d["split"] == "dev"))]
    if (d["source"] == "hub-options embed_all_methods.csv").any():
        # rebuilt consolidated (commit e42b70a): classic corrections on 2026 encoders come from the frozen
        # embedding-space code (dev2026_intent/topic, K sweep); kNN, EM and '+ prior' rows from the probability-space
        # script (embed_all_methods). Technique names do not overlap between the two sources.
        return d
    e = pd.read_csv(HUBOPT / "results" / "embed_dev" / "embed_all_methods.csv")
    e = e.rename(columns={"encoder": "model", "method": "technique"})
    e["gain_pts"] = 100 * e["gain"].fillna(0.0)
    e["split"] = "dev (full)"
    e["type"] = "Embedding (open)"
    e["model_name"] = e["model"]
    e["full_K"] = True
    e["source"] = "hub-options embed_all_methods.csv (read directly; interim)"
    e["n"] = e["n_dev"]
    e["is_dev"] = True
    e["interim"] = True
    # the older CLINC150 pilot rows for the same 2026 encoders are superseded by the full-dev rows
    d = d[~((d["type"] == "Embedding (open)") & (d["split"] == "dev"))]
    cols = [c for c in d.columns if c in e.columns]
    return drop_suspect(pd.concat([d, e[cols]], ignore_index=True))


def load_prob_2026() -> pd.DataFrame:
    """All 2026 open-embedder dev rows in ONE implementation: probability space (softmax(S/T), the decision-model
    METHODS of hub-options scripts/score_embed_all_methods.py), read from hub-options embed_dev/embed_all_methods.csv
    (4 intent datasets, 15 encoders) and embed_all_methods_topic.csv (WoS, LEDGAR, 11 encoders). Round-3 fix: the
    consolidated table takes the classic corrections for these encoders from the embedding-space code instead."""
    parts = []
    for f in ("embed_all_methods.csv", "embed_all_methods_topic.csv"):
        e = pd.read_csv(HUBOPT / "results" / "embed_dev" / f)
        e["file"] = f
        parts.append(e)
    e = pd.concat(parts, ignore_index=True).rename(columns={"encoder": "model", "method": "technique"})
    e["gain_pts"] = 100 * e["gain"].fillna(0.0)
    e["split"] = "dev (full)"
    e["type"] = "Embedding (open)"
    e["full_K"] = True
    e["is_dev"] = True
    e["source"] = "hub-options embed_dev/" + e["file"]
    e = e[e["model"] != "harrier-27b"]   # > 4B reference row added after the figures (bdc3b9c); not plotted
    return drop_suspect(e)


def tint(color: str, amount: float = 0.35) -> str:
    """Colour mixed with white: amount = share of the colour (v3 dev-split fill: tint fill + full-colour edge)."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(color)
    return mc.to_hex((1 - amount + amount * r, 1 - amount + amount * g, 1 - amount + amount * b))
