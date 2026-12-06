"""Full results matrix: every model x every correction, mean gain over the datasets with its range in each cell.

Two tables, split by implementation, because the two groups of models were corrected with different code on
different splits and with different correction sets:
- Table A, embedding space, test split: open embedders 2025 (5) and API embedders (3), 9 corrections.
- Table B, probability space (softmax-normalised scores), dev split, exploratory: open embedders 2026 (16, including
  Harrier-OSS 27B, added after Figure 1 was drawn), open decision models <= 4B (4) and API decision models (10),
  10 corrections.

Cell: mean gain in accuracy points over the datasets (unweighted), at the full option set; below it, [min, max] of the
per-dataset gain. Raw column: mean accuracy (%) and its [min, max]. Bold: the row's best correction (highest mean
gain, >= 0.05 points), chosen after the fact; over the intent datasets this is exactly the cap in Figure 1 (bars).
Shading: blue tint = gain, warm-grey tint = loss, linear in |mean| and saturating at 10 points.

Variants:
- intent4 (default, recommended): CLINC150, BANKING77, HWU64, MASSIVE-en. Every model has all four (EmbeddingGemma-2
  has three: its BANKING77 cell is excluded as likely train contamination), so every row averages the same datasets.
- alldata: every dataset each model was scored on (adds WoS and LEDGAR for 11 of the 2026 embedders and all decision
  models, plus EmpatheticDialogues, MASSIVE-am/sw and MTOP for 3 API decision models), so rows differ in datasets.

Data: the same populations as Figure 1 and the advice matrix (fig1_advice.column_cells, common.load_prob_2026):
results/consolidated/all_results_long.csv (e42b70a) and hub-options results/embed_dev/embed_all_methods*.csv.

    python scripts/tab_full_matrix.py final   -> drafts/final/tab_full_matrix_{intent4,alldata}.tex|_values.json,
                                                 drafts/final/tab_full_matrix_preview.pdf|png (intent4)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

import fig1_advice as F
from common import EXCLUDED_NOTE, LOSS, _np, load_long_merged, load_prob_2026, outdir, tint, version_arg

INTENT4 = ["clinc150", "banking77", "hwu64", "massive_en"]
BLUE = "#0072B2"
SAT = 10.0       # shading saturates at 10 points
MAXTINT = 0.42   # strongest tint (share of colour); ink text stays > 7:1 on it
ADDED_AFTER_FIG1 = {"harrier-27b"}

HEAD = {"option_prior": "Option\\\\prior", "csls": "CSLS", "inverted_softmax": "Inv.\\\\softmax",
        "sinkhorn": "Sink-\\\\horn", "knn_smooth": "kNN\\\\smooth.", "em_prior": "EM\\\\prior",
        "centring": "Centr-\\\\ing", "whitening": "Whiten-\\\\ing", "centring_inverted_softmax": "Centr.\\\\+ IS",
        "proto_refine": "Proto.\\\\refine", "raw+prior": "Prior\\\\only", "inverted_softmax+prior": "Inv.\\\\softmax",
        "sinkhorn+prior": "Sink-\\\\horn", "knn_smooth+prior": "kNN\\\\smooth."}
BLOCKS = {
    "A": {"groups": ["emb_open_test", "emb_api"], "split": "test",
          "spans": [("On any model's scores", ["option_prior", "csls", "inverted_softmax", "sinkhorn", "knn_smooth"]),
                    ("On embeddings only", ["centring", "whitening", "centring_inverted_softmax", "proto_refine"])]},
    "B": {"groups": ["emb_open_dev"], "split": "dev",
          "spans": [("On any model's scores", ["option_prior", "csls", "inverted_softmax", "sinkhorn", "knn_smooth",
                                               "em_prior"]),
                    ("With the label prior (+ prior)", ["raw+prior", "inverted_softmax+prior", "sinkhorn+prior",
                                                        "knn_smooth+prior"])]},
}
BLOCKS["C"] = {**BLOCKS["B"], "groups": ["dec_open", "dec_api"]}   # same columns as B, one page each
GROUP_TXT = {"emb_open_test": "Open embedders, 2025", "emb_api": "API embedders",
             "emb_open_dev": "Open embedders, 2026", "dec_open": "Open decision models, up to 4B",
             "dec_api": "API decision models"}


def raw_rows(d, p26, key, cells):
    f = d[d["full_K"] & (d["technique"] == "raw")]
    if key == "emb_open_dev":
        raw = p26[p26["technique"] == "raw"]
    else:
        raw = f[f["model"].isin(cells["model"].unique())]
        if key == "emb_open_test":
            raw = raw[raw["split"] == "test"]
        if key == "dec_open":
            raw = raw[raw["split"] == "dev (full)"]
    raw = raw.drop_duplicates(["model", "dataset"])
    # same (model, dataset) pairs as the correction cells
    return raw.merge(cells[["model", "dataset"]].drop_duplicates(), on=["model", "dataset"])


def compute(variant):
    d = load_long_merged()
    p26 = load_prob_2026()
    names = d.drop_duplicates("model").set_index("model")["model_name"].to_dict()
    out = {}
    for b, spec in BLOCKS.items():
        techs = [t for _, ts in spec["spans"] for t in ts]
        rows = []
        for key in spec["groups"]:
            c = F.column_cells(d, key, p26)
            c = c[c["technique"].isin(techs)]
            if variant == "intent4":
                c = c[c["dataset"].isin(INTENT4)]
            raw = raw_rows(d, p26, key, c)
            for m, rm in raw.groupby("model"):
                r = {"group": key, "model": m, "name": names.get(m, m), "n_datasets": int(rm["dataset"].nunique()),
                     "datasets": sorted(rm["dataset"].unique()),
                     "raw": [100 * rm["acc"].mean(), 100 * rm["acc"].min(), 100 * rm["acc"].max()]}
                cm = c[c["model"] == m]
                for t in techs:
                    ct = cm[cm["technique"] == t]
                    if ct.empty:
                        r[t] = None
                        continue
                    if ct["dataset"].nunique() != r["n_datasets"]:
                        print(f"note: {m} {t} has {ct['dataset'].nunique()} of {r['n_datasets']} datasets")
                    g = ct.drop_duplicates("dataset")["gain_pts"]
                    r[t] = [float(g.mean()), float(g.min()), float(g.max())]
                means = {t: r[t][0] for t in techs if r[t] is not None}
                best = max(means, key=means.get)
                r["best"] = best if means[best] >= 0.05 else None
                rows.append(r)
        order = {k: i for i, k in enumerate(spec["groups"])}
        rows.sort(key=lambda r: (order[r["group"]], -r["raw"][0]))
        out[b] = {"techniques": techs, "rows": rows}
    return out


def num(x, plus=True):
    s = f"{x:+.1f}" if plus else f"{x:.1f}"
    if s in ("+0.0", "-0.0"):
        s = "0.0"
    return s.replace("-", "$-$")


def rng(x):
    """Range ends: one decimal under 10 in magnitude, whole numbers beyond (keeps the cells narrow)."""
    s = f"{x:.0f}" if abs(x) >= 9.95 else f"{x:.1f}"
    return "0.0" if s in ("-0.0", "0", "-0") else s.replace("-", "$-$")


def cell(v, bold):
    if v is None:
        return "--"
    m, lo, hi = v
    top = num(m)
    if bold:
        top = f"\\textbf{{{top}}}"
    shade = ""
    if abs(m) >= 0.05:
        a = MAXTINT * min(abs(m), SAT) / SAT
        shade = f"\\cellcolor[HTML]{{{tint(BLUE if m > 0 else LOSS, a)[1:].upper()}}}"
    return f"{shade}\\fmc{{{top}}}{{[{rng(lo)}, {rng(hi)}]}}"


def latex(block, data, variant):
    spec = BLOCKS[block]
    techs = data["techniques"]
    rows = data["rows"]
    n = len(techs)
    ds_txt = ("CLINC150, BANKING77, HWU64 and MASSIVE" if variant == "intent4"
              else "every dataset the model was scored on (the number is in the name column)")
    L = []
    if block == "A":
        L += ["%% generated by research_notes/figures_plan/scripts/tab_full_matrix.py -- do not edit",
              "%% needs \\usepackage[table]{xcolor} (or colortbl) and booktabs",
              "\\providecommand{\\fmc}[2]{\\begin{tabular}[c]{@{}c@{}}#1\\\\[-2.6pt]"
              "{\\fontsize{5.8}{6.4}\\selectfont\\color{black!62}#2}\\end{tabular}}",
              "\\providecommand{\\fmh}[1]{\\begin{tabular}[b]{@{}c@{}}#1\\end{tabular}}"]
    n_models = len(rows)
    legend = (f"Each cell: the mean gain in accuracy points over {ds_txt} at the full option set (top), and its "
              "[min, max] over those datasets (below; whole points beyond $\\pm$10). Raw: accuracy (\\%) and its "
              "[min, max]. Shading: blue for a gain, grey for a loss, darker up to 10 points. Bold: the model's best "
              "correction, chosen after the fact, so an upper bound (the cap in \\cref{fig:bars}).")
    if block == "A":
        cap = (f"\\textbf{{Every correction on every embedder corrected in embedding space ({n_models} models, test "
               f"split).}} {legend} Corrections that use the label prior were not run on these models; they are in "
               "\\cref{tab:full-emb26,tab:full-dec}.")
        label = "tab:full-emb"
    elif block == "B":
        cap = (f"\\textbf{{Every correction on every 2026 open embedder ({n_models} models, dev split, "
               "exploratory).} Same layout as \\cref{tab:full-emb}, but the corrections act on softmax-normalised "
               "scores (probability space), as for the decision models; the embedding-only corrections were not run "
               "here. ``+ prior'' corrections use the train-split label frequencies. "
               "$^*$EmbeddingGemma 2 is averaged without BANKING77 (likely train contamination). "
               "$^\\dagger$Harrier-OSS 27B was added after \\cref{fig:bars} was drawn.")
        label = "tab:full-emb26"
    else:
        cap = (f"\\textbf{{Every correction on every decision model ({n_models} models, dev split, exploratory).}} "
               "Same layout and corrections as \\cref{tab:full-emb26} (probability space; ``+ prior'' uses the "
               "train-split label frequencies). The embedding-only corrections need embeddings, which decision "
               "models do not expose.")
        label = "tab:full-dec"
    flt = "t" if block == "A" else "p"
    L += [f"\\begin{{table}}[{flt}]", "  \\centering\\scriptsize\\setlength{\\tabcolsep}{1.6pt}",
          "  \\renewcommand{\\arraystretch}{1.08}",
          f"  \\caption{{{cap}}}", f"  \\label{{{label}}}",
          f"  \\begin{{tabular}}{{@{{}}l c {'c' * n}@{{}}}}", "    \\toprule"]
    head1 = ["", ""]
    cmid = []
    col = 3
    for title, ts in spec["spans"]:
        head1.append(f"\\multicolumn{{{len(ts)}}}{{c}}{{{title}}}")
        cmid.append(f"\\cmidrule(l{{2pt}}r{{2pt}}){{{col}-{col + len(ts) - 1}}}")
        col += len(ts)
    L.append("    " + " & ".join(head1) + " \\\\")
    L.append("    " + "".join(cmid))
    L.append("    " + " & ".join(["Model", "\\fmh{Raw\\\\acc.\\ (\\%)}"] + [f"\\fmh{{{HEAD[t]}}}" for t in techs])
             + " \\\\")
    L.append("    \\midrule")
    prev = None
    for r in rows:
        if r["group"] != prev:
            gr = [x for x in rows if x["group"] == r["group"]]
            if prev is not None:
                L.append("    \\addlinespace[2pt]")
            split = "test split" if spec["split"] == "test" else "dev split"
            L.append(f"    \\multicolumn{{{n + 2}}}{{@{{}}l}}{{\\textit{{{GROUP_TXT[r['group']]}}} "
                     f"\\,({len(gr)} models, {split})}} \\\\[1pt]")
            prev = r["group"]
        name = r["name"]
        if variant == "intent4" and r["n_datasets"] < 4:
            name += "$^*$"
        if variant == "alldata":
            name += f" ({r['n_datasets']})"
        if r["model"] in ADDED_AFTER_FIG1:
            name += "$^\\dagger$"
        raw = r["raw"]
        rawc = f"\\fmc{{{num(raw[0], False)}}}{{[{rng(raw[1])}, {rng(raw[2])}]}}"
        L.append("    " + " & ".join([name, rawc] + [cell(r[t], t == r["best"]) for t in techs]) + " \\\\")
    L += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


PREVIEW = r"""\documentclass[10pt]{article}
\usepackage[letterpaper,margin=1in]{geometry}
\usepackage{times}
\usepackage[T1]{fontenc}
\usepackage{amsmath,booktabs}
\usepackage[table]{xcolor}
\usepackage{caption}
\usepackage{hyperref}
\usepackage{cleveref}
\begin{document}
\begin{figure}[h]\caption{(placeholder for the bars)}\label{fig:bars}\end{figure}
\clearpage
\input{%s}
\end{document}
"""


def preview(d, texname):
    src = d / "tab_full_matrix_preview.tex"
    src.write_text(PREVIEW % texname)
    for _ in range(2):
        p = subprocess.run(["pdflatex", "-interaction=nonstopmode", src.name], cwd=d, capture_output=True, text=True)
    log = (d / "tab_full_matrix_preview.log").read_text(errors="ignore")
    over = [l for l in log.splitlines() if l.startswith(("Overfull", "!")) or "Float too large" in l
            or "undefined" in l]
    print("overfull/float warnings:", over or "none")
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "150", "-f", "2", f"{src.stem}.pdf",
                        str(d / "tab_full_matrix_preview")], cwd=d)
    for ext in ("aux", "log", "out"):
        (d / f"tab_full_matrix_preview.{ext}").unlink(missing_ok=True)
    return over


def build(version):
    d = outdir(version)
    for variant in ("intent4", "alldata"):
        data = compute(variant)
        tex = "\n".join(latex(b, data[b], variant) for b in BLOCKS)
        (d / f"tab_full_matrix_{variant}.tex").write_text(tex, encoding="utf-8")
        vals = {"_note": __doc__.split("\n\n")[0], "_excluded_cells": EXCLUDED_NOTE, "variant": variant,
                "cell": "[mean, min, max] over datasets; gains in accuracy points, raw in %",
                **{b: data[b] for b in data}}
        (d / f"tab_full_matrix_{variant}_values.json").write_text(json.dumps(vals, indent=1, default=_np))
        print(f"wrote {d / f'tab_full_matrix_{variant}'}.tex ({' + '.join(str(len(data[b]['rows'])) for b in BLOCKS)} rows)")
    preview(d, "tab_full_matrix_intent4.tex")


if __name__ == "__main__":
    build(version_arg())
