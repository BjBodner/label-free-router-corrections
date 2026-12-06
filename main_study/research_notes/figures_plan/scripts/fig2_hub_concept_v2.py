"""Figure 2 (concept): a hub, the fix, and when the fix backfires. Draft 2 (after a fresh-eye review; draft 1 is
fig2_hub_concept_v1.py).

A schematic computed on a 2-D toy router (hub_toy.py), not measured data. Four panels on one row tell one story; each
is a map of the plane shaded by which option a query landing there is routed to (its 'territory'), above a strip of
picks per option.
  (a) raw cosine: the generic option H sits in the middle of the queries and wins more than twice its fair share.
  (b) a balancing correction (Sinkhorn drawn; CSLS and inverted softmax work in the same direction) shrinks H.
  (c) skewed traffic, intent D is half the queries: balancing still gives D one sixth and misroutes most of D.
  (d) the same correction told the real traffic share (+ prior) routes almost everything right.

    python scripts/fig2_hub_concept.py final  -> drafts/final/fig2_hub_concept.png|pdf|_values.json
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.transforms import Bbox

import hub_toy as h
from common import AXIS, GREY, INK, PRINT_W, outdir, style, tint, version_arg

HUBC = "#D55E00"     # vermillion: the hub H and the queries it takes
BUSY = "#0072B2"     # blue: the truly busy intent D
TXT = 7.0            # body text (review: 6.5 pt grey was too small and light)
INK2 = "#444444"
LIM = 2.25
RES = 440
D = 3


def territory(o, off):
    g = np.linspace(-LIM, LIM, RES)
    X, Y = np.meshgrid(g, g)
    lab = h.route(np.c_[X.ravel(), Y.ravel()], o, off).reshape(RES, RES)
    edge = np.zeros_like(lab, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:, :-1] |= edge[:, 1:].copy()   # 2 px wide so it survives print
    return lab, edge


def draw_map(ax, o, q, y, off, show_d=False):
    lab, edge = territory(o, off)
    ext = (-LIM, LIM, -LIM, LIM)
    fill = np.where(lab == h.HUB, 1, 0)
    cols = ["#ffffff", tint(HUBC, 0.22)]
    if show_d:
        fill = np.where(lab == D, 2, fill)
        cols.append(tint(BUSY, 0.22))
    ax.imshow(fill, origin="lower", extent=ext, cmap=ListedColormap(cols), vmin=0, vmax=len(cols) - 1,
              interpolation="nearest", zorder=0)
    ax.imshow(np.where(edge, 1.0, np.nan), origin="lower", extent=ext, cmap=ListedColormap([AXIS]),
              interpolation="nearest", zorder=1)
    p = h.route(q, o, off)
    ok = p == y
    ax.scatter(q[ok, 0], q[ok, 1], s=5, color=GREY, lw=0, zorder=3)
    lost_d = (~ok) & (y == D) if show_d else np.zeros_like(ok)
    taken = (~ok) & (p == h.HUB) & ~lost_d
    other = (~ok) & ~taken & ~lost_d
    ax.scatter(q[other, 0], q[other, 1], s=10, marker="x", color=INK, lw=0.7, zorder=4)
    ax.scatter(q[taken, 0], q[taken, 1], s=10, marker="x", color=HUBC, lw=0.8, zorder=4)
    ax.scatter(q[lost_d, 0], q[lost_d, 1], s=8, marker="x", color=BUSY, lw=0.6, zorder=5)
    for j, (xo, yo) in enumerate(o):
        c = HUBC if j == h.HUB else (BUSY if (show_d and j == D) else INK)
        ax.scatter([xo], [yo], s=28, marker="D", color=c, edgecolor="white", lw=0.6, zorder=6)
        if j == h.HUB:
            xt, yt = xo + 0.30, yo - 0.02
        elif j == D:
            xt, yt = xo + 0.30, yo
        else:
            xt, yt = xo + 0.29 * np.cos(h.ANG[j]), yo + 0.29 * np.sin(h.ANG[j])
        ax.text(xt, yt, h.NAMES[j], ha="center", va="center", fontsize=TXT + 0.4, color=c, fontweight="bold",
                zorder=7, bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.7))
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.6)


def draw_strip(ax, picks, should, label_j, note=None):
    """Bars: picks per option. Dashed tick over each bar: the picks that option should get (fair share on even
    traffic, real traffic share on skewed traffic). Only the bar that matters is labelled."""
    x = np.arange(len(picks))
    cols = ["#9a9a9a"] * len(picks)
    cols[h.HUB] = HUBC
    if label_j == D:
        cols[D] = BUSY
    ax.bar(x, picks, width=0.66, color=cols, zorder=2)
    for j, v in enumerate(should):
        ax.plot([j - 0.45, j + 0.45], [v, v], color=INK, lw=0.8, ls=(0, (2, 1.4)), zorder=3)
    ax.text(label_j, picks[label_j] + 1.5, str(picks[label_j]), ha="center", va="bottom", fontsize=TXT, color=INK,
            fontweight="bold")
    if note:
        ax.text(label_j - 0.6, should[label_j], note, ha="right", va="center", fontsize=TXT, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(h.NAMES, fontsize=TXT, color=INK)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_yticks([])
    ax.set_ylim(0, 50)
    ax.set_xlim(-0.6, len(picks) - 0.4)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def build(version):
    style()
    o = h.options()
    q, y = h.queries(h.EVEN, seed=h.SEED_EVEN)
    q2, y2 = h.queries(h.SKEW, seed=h.SEED_SKEW)
    off = {"raw": h.offsets_raw(q, o), "sink": h.offsets_sinkhorn(q, o, T=h.T_SINK),
           "is": h.offsets_is(q, o, T=h.T_IS),
           "skew_raw": h.offsets_raw(q2, o), "skew_sink": h.offsets_sinkhorn(q2, o, T=h.T_SINK),
           "skew_is": h.offsets_is(q2, o, T=h.T_IS),
           "skew_prior": h.offsets_sinkhorn(q2, o, T=h.T_SINK, target=h.SKEW)}
    sm = {k: h.summary(q if not k.startswith("skew") else q2, y if not k.startswith("skew") else y2, o, v)
          for k, v in off.items()}
    fair = [sum(h.EVEN) / h.K] * h.K

    fig = plt.figure(figsize=(PRINT_W, 2.78))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.22], hspace=0.30, wspace=0.09,
                          left=0.005, right=0.995, top=0.825, bottom=0.135)
    panels = [
        ("(a) A hub takes queries", "H's generic text sits mid-cloud", q, y, "raw", False,
         f"{sm['raw']['correct']} of 90 routed right", sm["raw"]["picks"], fair, h.HUB, None),
        ("(b) Balancing shrinks it", "CSLS, inv. softmax, Sinkhorn", q, y, "sink", False,
         f"{sm['sink']['correct']} of 90 routed right", sm["sink"]["picks"], fair, h.HUB, None),
        ("(c) Skew: it backfires", "D is half the traffic, gets 1/6", q2, y2, "skew_sink", True,
         f"{sm['skew_sink']['correct']} of 90 right (raw: {sm['skew_raw']['correct']})", sm["skew_sink"]["picks"],
         h.SKEW, D, f"D should get {h.SKEW[D]}"),
        ("(d) Fix: the traffic prior", "+ prior: D gets its real share", q2, y2, "skew_prior", True,
         f"{sm['skew_prior']['correct']} of 90 routed right", sm["skew_prior"]["picks"], h.SKEW, D, None),
    ]
    for i, (title, sub, qq, yy, key, show_d, foot, picks, should, lab_j, note) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        draw_map(ax, o, qq, yy, off[key], show_d=show_d)
        ax.set_title(title, loc="left", fontsize=7.6, fontweight="bold", color=INK, pad=12)
        ax.text(0.0, 1.02, sub, transform=ax.transAxes, fontsize=TXT, color=INK2, va="bottom")
        ax.text(0.5, -0.03, foot, transform=ax.transAxes, fontsize=TXT, color=INK, va="top", ha="center",
                fontweight="bold" if i >= 2 else "normal")
        draw_strip(fig.add_subplot(gs[1, i]), picks, should, lab_j, note)

    fig.text(0.005, 0.995, "A hub, the fix, and when the fix backfires", ha="left", va="top", fontsize=8.6,
             fontweight="bold", color=INK)
    fig.text(0.995, 0.995, "schematic: 2-D toy router, not measured data", ha="right", va="top", fontsize=TXT,
             color=INK2, style="italic")
    fig.text(0.005, 0.048, "◆ option     • query routed right     × misrouted: orange = taken by H, "
             "blue = D's query sent elsewhere, black = other", ha="left", va="bottom", fontsize=TXT, color=INK2)
    fig.text(0.005, 0.0, "shaded: the territory routed to H (orange) or D (blue)     bars: picks per option; "
             "dashed: picks it should get", ha="left", va="bottom", fontsize=TXT, color=INK2)

    vals = {
        "_note": "Toy router, not measured data (scripts/hub_toy.py).",
        "toy": {"K": h.K, "even_counts": h.EVEN, "skew_counts": h.SKEW, "T_is": h.T_IS, "T_sinkhorn": h.T_SINK,
                "option_radius": h.OPT_R, "cluster_sd": h.SD, "hub_position": h.HUB_POS.tolist(),
                "seeds": [h.SEED_EVEN, h.SEED_SKEW]},
        **sm,
    }
    alt = (f"Four small maps of a two-dimensional toy router with six options, H and B to F, drawn as diamonds, and "
           f"the queries of six intents as dots on a ring. (a) With raw cosine, option H, whose text is generic, "
           f"sits in the middle of the queries; its shaded territory covers the inner edge of every cluster, so it "
           f"is picked {sm['raw']['picks'][0]} times against a fair share of 15, and {sm['raw']['correct']} of 90 "
           f"queries are routed right. (b) A balancing correction (Sinkhorn) shrinks H's territory until every "
           f"option is picked about 15 times; {sm['sink']['correct']} of 90 are right. (c) When intent D is half of "
           f"the traffic, the same correction still gives D about one sixth of the picks ({sm['skew_sink']['picks'][D]} "
           f"instead of {h.SKEW[D]}) and misroutes most of D's queries: {sm['skew_sink']['correct']} of 90 right, "
           f"against {sm['skew_raw']['correct']} without any correction. (d) Given the real traffic share as its "
           f"target, it routes {sm['skew_prior']['correct']} of 90 right.")
    vals["_alt_text"] = alt

    d = outdir(version)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(r)
    for t in fig.findobj(plt.Text):     # report any text that would push the figure past the print width
        if t.get_text() and t.get_visible():
            bb = t.get_window_extent(r)
            if bb.x1 / fig.dpi > PRINT_W + 0.01 or bb.x0 < -0.01:
                print("overflow:", repr(t.get_text()[:40]), round(bb.x0 / fig.dpi, 2), round(bb.x1 / fig.dpi, 2))
    extra = max((PRINT_W - (tb.x1 - tb.x0)) / 2, 0.0)
    box = Bbox.from_extents(tb.x0 - extra, tb.y0 - 0.03, tb.x1 + extra, tb.y1 + 0.03)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"fig2_hub_concept.{ext}", bbox_inches=box)
    (d / "fig2_hub_concept_values.json").write_text(json.dumps(vals, indent=2))
    plt.close(fig)
    print({k: (v["picks"], v["correct"]) for k, v in sm.items()})
    print("tight width", round(tb.x1 - tb.x0, 2), "height", round(tb.y1 - tb.y0, 2))


if __name__ == "__main__":
    build(version_arg())
