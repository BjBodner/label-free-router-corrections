"""E4 (DESIGN.md): decompose the JobBERT->ESCO natural vs capped contrast into bank prior and test composition.
K = 1,554, name_def, 5 open encoders, the frozen bank (3,000, seed 0) and test embeddings of both variants (cached).

    python research_notes/credibility/e4_jobbert.py run <encoder>   -> results/credibility/e4/<encoder>.csv
    python research_notes/credibility/e4_jobbert.py score           -> results/credibility/e4_verdict.json
"""
import json
import sys

import numpy as np
import pandas as pd

from common import OPEN, OUT, ROOT, acc, cis_prior, is_prior, sinkhorn_prior
from hubharness import corrections as C, data as D, data_ext as DX
from hubharness.encoders import embed
from hubharness.options import option_texts
from hubharness.run import bank_indices

NORM = ["inverted_softmax", "centring_inverted_softmax", "sinkhorn"]


def run(enc):
    DX.install()
    nat, cap = D.load("jobbert_esco"), D.load("jobbert_esco_bal")
    K = len(nat.options)
    O = embed(enc, option_texts("jobbert_esco", nat.options, "name_def"), "option", "jobbert_esco_opt_name_def")
    banks = {n: embed(enc, [d.train_text[i] for i in bank_indices(len(d.train_text), 3000, 0)], "query", f"{n}_bank3000s0")
             for n, d in (("jobbert_esco", nat), ("jobbert_esco_bal", cap))}
    tests = {n: (embed(enc, d.test_in_text, "query", f"{n}_test_in"), np.asarray(d.test_in_label))
             for n, d in (("jobbert_esco", nat), ("jobbert_esco_bal", cap))}
    pi = np.bincount([l for l in nat.train_label if l >= 0], minlength=K) + 1.0
    pi /= pi.sum()
    rows = []
    for bn, bk in (("NB", "jobbert_esco"), ("CB", "jobbert_esco_bal")):
        for tn, tk in (("NT", "jobbert_esco"), ("CT", "jobbert_esco_bal")):
            q, g = tests[tk]
            B = banks[bk]
            methods = {c: (lambda c=c: C.CORRECTIONS[c](q, O, B)) for c in ["raw", "centring"] + NORM}
            if bn == "NB":
                methods.update({"inverted_softmax+prior": lambda: is_prior(q, O, B, pi),
                                "centring_inverted_softmax+prior": lambda: cis_prior(q, O, B, pi),
                                "sinkhorn+prior": lambda: sinkhorn_prior(q, O, B, pi)})
            for m, f in methods.items():
                rows.append(dict(encoder=enc, cell=f"{bn}/{tn}", method=m, accuracy=acc(f(), g)))
            print(f"[e4 {enc} {bn}/{tn}] done", flush=True)
    d = OUT / "e4"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / f"{enc}.csv", index=False)


def score():
    df = pd.concat([pd.read_csv(p) for p in sorted((OUT / "e4").glob("*.csv"))])
    a = df.pivot_table(index=["encoder", "cell"], columns="method", values="accuracy")
    gain = a.drop(columns="raw").sub(a["raw"], axis=0) * 100
    mean = gain.groupby(level="cell").mean()
    # reproduction check against the frozen extension run (NB/NT = jobbert_esco, CB/CT = jobbert_esco_bal)
    ext = pd.concat([pd.read_csv(p) for p in (ROOT / "results/ext_datasets/parts").glob("jobbert_esco*/*/rows.csv")])
    ext = ext[(ext.option_text == "name_def") & (ext.K == ext.K.max())]
    rep = []
    for cell, dsn in (("NB/NT", "jobbert_esco"), ("CB/CT", "jobbert_esco_bal")):
        for (enc, c), x in ext[ext.dataset == dsn].groupby(["encoder", "correction"]):
            if (enc, cell) in a.index and c in a.columns:
                rep.append(abs(float(x.accuracy.iloc[0]) - a.loc[(enc, cell), c]))
    v, parts = {}, {}
    for c in NORM:
        full = mean.loc["CB/CT", c] - mean.loc["NB/NT", c]
        bank_only = mean.loc["CB/NT", c] - mean.loc["NB/NT", c]
        test_only = mean.loc["NB/CT", c] - mean.loc["NB/NT", c]
        parts[c] = dict(full=round(full, 2), bank_only=round(bank_only, 2), test_only=round(test_only, 2),
                        interaction=round(full - bank_only - test_only, 2))
    v["E4a"] = "supported" if all(p["bank_only"] >= 0.5 * p["full"] for p in parts.values()) else "not supported"
    v["E4b"] = "supported" if all(p["test_only"] < 0.5 * p["full"] for p in parts.values()) else "not supported"
    pr = {c: int((gain.xs("NB/NT", level="cell")[f"{c}+prior"] >= 0).sum()) for c in NORM}
    v["E4c"] = "supported" if all(n >= 4 for n in pr.values()) else "not supported"
    v["decomposition_pts"] = parts
    v["prior_aware_at_or_above_raw_NB_NT"] = pr
    v["mean_gain_pts"] = {cell: {m: round(float(x), 2) for m, x in mean.loc[cell].dropna().items()} for cell in mean.index}
    v["raw_acc_mean"] = {cell: round(float(x) * 100, 2) for cell, x in a["raw"].groupby(level="cell").mean().items()}
    v["reproduction_max_abs_diff"] = float(max(rep)) if rep else None
    (OUT / "e4_verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else score()
