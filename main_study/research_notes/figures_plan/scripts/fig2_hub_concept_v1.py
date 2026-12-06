"""Figure 2 (concept): what a hub is, how the corrections remove it, and how balancing backfires on skewed traffic.

A schematic computed on a 2-D toy router (hub_toy.py), not measured data. Four panels on one row, each a map of the
plane coloured by which option a query landing there would be routed to (its 'territory'), with a strip of picks per
option under it.
  (a) raw cosine: the generic option H sits near the centre of all queries and wins twice its fair share.
  (b) handicap busy options (inverted softmax; CSLS and the option prior work the same way): H's territory shrinks.
  (c) even out the picks (Sinkhorn): every option gets 1/K of the bank.
  (d) skewed traffic (intent D is half the queries): even Sinkhorn squeezes D; with the traffic prior it does not.

    python scripts/fig2_hub_concept.py final  -> drafts/final/fig2_hub_concept.png|pdf|_values.json
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.transforms import Bbox

import hub_toy as h
from common import AXIS, FONT_MIN, GREY, INK, INK2, PRINT_W, outdir, style, tint, version_arg

HUBC = "#D55E00"     # vermillion: the hub and the queries it steals
BUSY = "#0072B2"     # blue: the truly busy intent in (d)
LIM = 2.3
RES = 420


def territory(o, off):
    g = np.linspace(-LIM, LIM, RES)
    X, Y = np.meshgrid(g, g)
    pts = np.c_[X.ravel(), Y.ravel()]
    lab = h.route(pts, o, off).reshape(RES, RES)
    edge = np.zeros_like(lab, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:, :-1] |= edge[:, 1:].copy()   # 2 px wide so it survives print
    return lab, edge


def draw_map(ax, o, q, y, off, hi=None, hi_col=None, dashed_off=None):
    lab, edge = territory(o, off)
    ext = (-LIM, LIM, -LIM, LIM)
    fill = np.where(lab == h.HUB, 1, 0)
    cols = ["#ffffff", tint(HUBC, 0.22)]
    if hi is not None:
        fill = np.where(lab == hi, 2, fill)
        cols.append(tint(hi_col, 0.22))
    ax.imshow(fill, origin="lower", extent=ext, cmap=ListedColormap(cols), vmin=0, vmax=len(cols) - 1,
              interpolation="nearest", zorder=0)
    ax.imshow(np.where(edge, 1.0, np.nan), origin="lower", extent=ext, cmap=ListedColormap([AXIS]),
              interpolation="nearest", zorder=1)
    if dashed_off is not None:      # outline of the busy intent's territory under the alternative routing
        lab2, _ = territory(o, dashed_off)
        g = np.linspace(-LIM, LIM, RES)
        ax.contour(g, g, (lab2 == hi).astype(float), levels=[0.5], colors=[hi_col], linewidths=0.9,
                   linestyles=[(0, (2.2, 1.4))], zorder=2)
    p = h.route(q, o, off)
    ok = p == y
    ax.scatter(q[ok, 0], q[ok, 1], s=4, color=GREY, lw=0, zorder=3)
    for mask, col in [((~ok) & (p == h.HUB), HUBC), ((~ok) & (p != h.HUB), INK)]:
        if hi is not None:
            col = col if col == HUBC else INK
        ax.scatter(q[mask, 0], q[mask, 1], s=11, marker="x", color=col, lw=0.8, zorder=4)
    if hi is not None:   # misrouted queries of the busy intent in its colour
        m = (~ok) & (y == hi)
        ax.scatter(q[m, 0], q[m, 1], s=11, marker="x", color=hi_col, lw=0.8, zorder=5)
    for j, (xo, yo) in enumerate(o):
        c = HUBC if j == h.HUB else (hi_col if j == hi else INK)
        ax.scatter([xo], [yo], s=26, marker="D", color=c, edgecolor="white", lw=0.6, zorder=6)
        dx, dy = (0.0, -0.30) if j == h.HUB else (0.27 * np.cos(h.ANG[j]), 0.27 * np.sin(h.ANG[j]))
        xt, yt = np.clip(xo + dx, -LIM + 0.15, LIM - 0.15), np.clip(yo + dy, -LIM + 0.15, LIM - 0.15)
        ax.text(xt, yt, h.NAMES[j], ha="center", va="center", fontsize=FONT_MIN + 0.5, color=c,
                fontweight="bold", zorder=7)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.6)
    return p


def draw_strip(ax, picks, fair, hi=None, hi_col=None, prior=None):
    x = np.arange(len(picks))
    cols = [HUBC if j == h.HUB else (hi_col if j == hi else "#8a8a8a") for j in x]
    ax.bar(x, picks, width=0.68, color=cols, zorder=2)
    if prior is None:
        ax.axhline(fair, color=INK, lw=0.7, ls=(0, (2, 1.5)), zorder=3)
    else:
        for j, v in enumerate(prior):
            ax.plot([j - 0.42, j + 0.42], [v, v], color=INK, lw=0.7, ls=(0, (2, 1.5)), zorder=3)
        jb = int(np.argmax(prior))
        ax.text(jb - 0.5, prior[jb], f"D's real traffic: {prior[jb]}", ha="right", va="center",
                fontsize=FONT_MIN, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(h.NAMES, fontsize=FONT_MIN, color=INK2)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_yticks([])
    ax.set_ylim(0, 48)
    ax.set_xlim(-0.6, len(picks) - 0.4)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    for j, v in enumerate(picks):
        if j == h.HUB or j == hi:
            ax.text(j, v + 1.2, str(v), ha="center", va="bottom", fontsize=FONT_MIN, color=INK)


def build(version):
    style()
    o = h.options()
    q, y = h.queries(h.EVEN, seed=h.SEED_EVEN)
    q2, y2 = h.queries(h.SKEW, seed=h.SEED_SKEW)
    offs = {"raw": h.offsets_raw(q, o), "is": h.offsets_is(q, o, T=h.T_IS), "sink": h.offsets_sinkhorn(q, o, T=h.T_SINK)}
    off_skew = h.offsets_sinkhorn(q2, o, T=h.T_SINK)
    off_skew_prior = h.offsets_sinkhorn(q2, o, T=h.T_SINK, target=h.SKEW)
    D = 3

    fig = plt.figure(figsize=(PRINT_W, 2.62))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.21], hspace=0.30, wspace=0.10,
                          left=0.005, right=0.995, top=0.79, bottom=0.085)
    panels = [
        ("(a) A hub", "H's generic text sits near the\ncentre of all the queries", "raw"),
        ("(b) Penalise busy options", "inverted softmax, CSLS: subtract\nhow close an option is to the bank", "is"),
        ("(c) Even out the picks", "Sinkhorn: every option gets an\nequal share of the bank", "sink"),
    ]
    vals = {"_alt_text": None, "toy": {"K": h.K, "n_even": int(sum(h.EVEN)), "skew_counts": h.SKEW,
                                       "T_is": h.T_IS, "T_sinkhorn": h.T_SINK, "option_radius": h.OPT_R,
                                       "cluster_sd": h.SD, "hub_position": h.HUB_POS.tolist()}}

    def head(ax, title, sub):
        ax.set_title(title, loc="left", fontsize=7.4, fontweight="bold", color=INK, pad=19)
        ax.text(0.0, 1.02, sub, transform=ax.transAxes, fontsize=FONT_MIN, color=INK2, va="bottom",
                linespacing=1.05)

    def foot(ax, txt):
        ax.text(0.5, -0.025, txt, transform=ax.transAxes, fontsize=FONT_MIN, color=INK, va="top", ha="center")

    for i, (title, sub, key) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        draw_map(ax, o, q, y, offs[key])
        sm = h.summary(q, y, o, offs[key])
        vals[key] = sm
        head(ax, title, sub)
        foot(ax, f"{sm['correct']} of {sm['n']} queries routed right")
        draw_strip(fig.add_subplot(gs[1, i]), sm["picks"], sum(h.EVEN) / h.K)

    ax = fig.add_subplot(gs[0, 3])
    draw_map(ax, o, q2, y2, off_skew, hi=D, hi_col=BUSY, dashed_off=off_skew_prior)
    sm = h.summary(q2, y2, o, off_skew)
    smp = h.summary(q2, y2, o, off_skew_prior)
    smr = h.summary(q2, y2, o, h.offsets_raw(q2, o))
    vals["skew_sinkhorn_even"], vals["skew_sinkhorn_prior"], vals["skew_raw"] = sm, smp, smr
    head(ax, "(d) Backfire under skew", "D is half the traffic; Sinkhorn\ngives it 1/6. Dashed: + prior")
    foot(ax, f"{sm['correct']} of {sm['n']} right (+ prior: {smp['correct']})")
    draw_strip(fig.add_subplot(gs[1, 3]), sm["picks"], None, hi=D, hi_col=BUSY, prior=h.SKEW)

    fig.text(0.995, 0.995, "schematic: 2-D toy router, not measured data", ha="right", va="top",
             fontsize=FONT_MIN, color=INK2, style="italic")
    fig.text(0.005, 0.995, "Hubness, and how the corrections remove it", ha="left", va="top",
             fontsize=8.6, fontweight="bold", color=INK)
    fig.text(0.005, 0.0, "◆ option    • query routed right    × misrouted (orange: taken by H)"
             "    bars: picks per option; dashed: fair share (d: true traffic)", ha="left", va="bottom",
             fontsize=FONT_MIN, color=INK2)

    alt = (f"Four small maps of a two-dimensional toy router with six options, H and B to F, each shown as a diamond "
           f"with the queries of six intents as dots around a ring. (a) Raw cosine: option H, whose text is generic, "
           f"sits near the centre and owns a large shaded territory; it is picked {vals['raw']['picks'][0]} times "
           f"against a fair share of 15, and {vals['raw']['correct']} of 90 queries are routed right. (b) Inverted "
           f"softmax subtracts how close each option is to the bank of past queries; H's territory shrinks to "
           f"{vals['is']['picks'][0]} picks and {vals['is']['correct']} of 90 are right. (c) Sinkhorn gives every "
           f"option an equal share, 15 picks each, {vals['sink']['correct']} of 90 right. (d) When intent D is half "
           f"of the traffic, Sinkhorn still gives it one sixth and misroutes many of its queries "
           f"({sm['correct']} of 90 right); with the true traffic prior as its target it routes {smp['correct']} of "
           f"90 right.")
    vals["_alt_text"] = alt

    d = outdir(version)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    for t in fig.findobj(plt.Text):     # report any text that would push the figure past the print width
        if t.get_text() and t.get_visible():
            bb = t.get_window_extent(fig.canvas.get_renderer())
            if bb.x1 / fig.dpi > PRINT_W + 0.01 or bb.x0 < -0.01:
                print("overflow:", repr(t.get_text()[:40]), round(bb.x0 / fig.dpi, 2), round(bb.x1 / fig.dpi, 2))
    extra = max((PRINT_W - (tb.x1 - tb.x0)) / 2, 0.0)
    box = Bbox.from_extents(tb.x0 - extra, tb.y0 - 0.03, tb.x1 + extra, tb.y1 + 0.03)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"fig2_hub_concept.{ext}", bbox_inches=box)
    (d / "fig2_hub_concept_values.json").write_text(json.dumps(vals, indent=2))
    print(json.dumps({k: v for k, v in vals.items() if k != "_alt_text"}, indent=1))
    print("tight width", round(tb.x1 - tb.x0, 2), "height", round(tb.y1 - tb.y0, 2))


if __name__ == "__main__":
    build(version_arg())
