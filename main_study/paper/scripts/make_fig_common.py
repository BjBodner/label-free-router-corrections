"""Shared figure style for every make_fig*.py script: one name, one colour and one marker per method or encoder.

Display names follow the paper's text (macros \\cis and \\sink in main.tex): centring, centring + IS, Sinkhorn,
kNN smoothing, BGE-small, BGE-large, E5-large, GTE-large, ModernBERT-embed, OpenAI-large, OpenAI-small, Gemini,
JobBERT→ESCO, MTOP-en. Colours are Okabe-Ito, mapped by meaning and used identically in every figure.

`save()` writes PDF + PNG and refuses to write a figure whose text runs outside the saved area (the clipped axis
labels found in the v4 review), so a clipped label fails the build instead of reaching the paper.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "paper" / "latex" / "figs"

# Okabe-Ito
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERM, PURPLE = ("#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
                                                         "#0072B2", "#D55E00", "#CC79A7")
GREY = "#999999"

METHOD = {  # key -> display name
    "raw": "raw cosine",
    "centring": "centring",
    "whitening": "whitening",
    "option_prior": "option prior",
    "csls": "CSLS",
    "inverted_softmax": "inverted softmax",
    "centring_inverted_softmax": "centring + IS",
    "sinkhorn": "Sinkhorn",
    "x_knn_smooth": "kNN smoothing",
    "sinkhorn+oracle": "Sinkhorn + true prior",
    "sinkhorn+est": "Sinkhorn + estimated prior",
    "calprior+oracle": "raw + calibrated log prior",
}
COLOR = {"raw": GREY, "centring": BLUE, "whitening": GREY, "option_prior": GREY, "csls": GREY,
         "inverted_softmax": SKY, "centring_inverted_softmax": ORANGE, "sinkhorn": VERM, "x_knn_smooth": PURPLE,
         "sinkhorn+oracle": GREEN, "sinkhorn+est": GREEN, "calprior+oracle": BLACK}
MARKER = {"centring": "o", "inverted_softmax": "v", "centring_inverted_softmax": "^", "sinkhorn": "s",
          "x_knn_smooth": "P", "sinkhorn+oracle": "D", "sinkhorn+est": "d", "calprior+oracle": "X", "raw": "."}
LINESTYLE = {"centring": "-", "inverted_softmax": (0, (1, 1.2)), "centring_inverted_softmax": (0, (4, 1.5)),
             "sinkhorn": (0, (5, 1.5, 1, 1.5)), "x_knn_smooth": (0, (2, 1)), "sinkhorn+oracle": "-",
             "sinkhorn+est": (0, (3, 1.5)), "calprior+oracle": (0, (6, 2))}

ENCODER = {"bge-small": "BGE-small", "bge-large": "BGE-large", "e5-large": "E5-large", "gte-large": "GTE-large",
           "modernbert": "ModernBERT-embed", "openai-large": "OpenAI-large", "openai-small": "OpenAI-small",
           "gemini": "Gemini"}
DATASET = {"clinc150": "CLINC150", "banking77": "BANKING77", "hwu64": "HWU64", "massive_en": "MASSIVE",
           "jobbert_esco": "JobBERT→ESCO", "mtop_en": "MTOP-en", "wos": "Web of Science", "ledgar": "LEDGAR"}
OPEN5 = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
API3 = ["openai-large", "openai-small", "gemini"]
DS4 = ["clinc150", "banking77", "hwu64", "massive_en"]

MIN_FONT = 7.0  # points, at the size the figure is printed


def style(base=7.5):
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": base, "axes.titlesize": base + 0.5,
                         "axes.labelsize": base, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "font.family": "DejaVu Sans"})


def _texts(fig):
    """Visible, non-empty texts that are actually drawn (tick labels outside the view interval are skipped)."""
    all_tick_labels, drawn = set(), set()
    for ax in fig.axes:
        for axis in ax._axis_map.values():
            for t in axis.get_major_ticks() + axis.get_minor_ticks():
                all_tick_labels.update({id(t.label1), id(t.label2)})
            for t in axis._update_ticks():
                drawn.update({id(t.label1), id(t.label2)})
    for t in fig.findobj(matplotlib.text.Text):
        if not (t.get_visible() and t.get_text().strip()):
            continue
        if id(t) in all_tick_labels and id(t) not in drawn:
            continue
        yield t


def check_fonts(fig, scale=1.0, min_pt=MIN_FONT):
    """Every visible text is at least min_pt after the figure is scaled by `scale` in LaTeX."""
    small = sorted({(round(t.get_fontsize() * scale, 2), t.get_text()[:30]) for t in _texts(fig)
                    if t.get_fontsize() * scale < min_pt - 1e-6})
    if small:
        raise SystemExit(f"text below {min_pt} pt after scaling x{scale:.3f}: {small[:6]}")


def check_inside(fig, bbox_inches=None):
    """No visible text may extend past the saved area (figure box, or the tight box if one is used)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    if bbox_inches is None:
        W, H = fig.bbox.width, fig.bbox.height
        x0, y0, x1, y1 = 0, 0, W, H
    else:
        b = fig.get_tightbbox(r)
        x0, y0, x1, y1 = (v * fig.dpi for v in (b.x0, b.y0, b.x1, b.y1))
    bad = []
    for t in _texts(fig):
        e = t.get_window_extent(r)
        if e.x0 < x0 - 0.5 or e.x1 > x1 + 0.5 or e.y0 < y0 - 0.5 or e.y1 > y1 + 0.5:
            bad.append(t.get_text()[:40])
    if bad:
        raise SystemExit(f"text outside the saved area: {bad}")


def check_overlap(fig, shrink=1.0):
    """No two drawn texts may overlap (boxes shrunk by `shrink` px on each side to ignore touching edges)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for t in _texts(fig):
        e = t.get_window_extent(r)
        boxes.append((t.get_text()[:30], e.x0 + shrink, e.y0 + shrink, e.x1 - shrink, e.y1 - shrink))
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]:
                bad.append((a[0], b[0]))
    if bad:
        raise SystemExit(f"overlapping texts: {bad[:8]}")


def save(fig, name, out=FIGS, tight=True, printed_width_in=None, min_pt=MIN_FONT, overlap=True):
    """Save PDF + PNG. printed_width_in: the width LaTeX will print the figure at (to check fonts after scaling)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight", "pad_inches": 0.03} if tight else {}
    check_inside(fig, "tight" if tight else None)
    if overlap:
        check_overlap(fig)
    if printed_width_in is not None:
        fig.canvas.draw()
        w = fig.get_tightbbox(fig.canvas.get_renderer()).width if tight else fig.get_figwidth()
        check_fonts(fig, printed_width_in / w, min_pt)
    fig.savefig(out / f"{name}.pdf", **kw)
    fig.savefig(out / f"{name}.png", dpi=200, **kw)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def read_numbers_tex(path=ROOT / "paper" / "latex" / "numbers.tex"):
    """Key -> printed string, from the generated numbers.tex."""
    import re
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\expandafter\\def\\csname nv@(.+?)\\endcsname\{(.*)\}\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def printed_float(s):
    """'$-$0.30' -> (-0.3, 2 decimals)."""
    s = s.replace("$-$", "-").replace("\\,", "").replace(",", "").strip()
    nd = len(s.split(".")[1]) if "." in s else 0
    return float(s), nd


def assert_matches(value, key, nv, tol_extra=0.0):
    """value rounded to the key's printed precision must equal the printed number."""
    if key not in nv:
        raise SystemExit(f"numbers.tex has no key {key}")
    p, nd = printed_float(nv[key])
    if abs(round(value + 0.0, nd) - p) > 10 ** (-nd) * 0.5 + tol_extra + 1e-9:
        raise SystemExit(f"{key}: figure value {value:.4f} rounds to {round(value, nd)}, numbers.tex prints {nv[key]}")
    return p, nd
