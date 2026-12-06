"""E1 (DESIGN.md): does raw over-picking beyond chance predict the gain beyond headroom? Free re-analysis.

    python research_notes/credibility/e1_excess.py   -> results/credibility/e1_rows.csv, e1_fits.csv, e1_verdict.json
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import OPEN, OUT, ROOT, SEED

CORRS = ["centring", "centring_inverted_softmax", "sinkhorn"]
DATASETS = ["clinc150", "banking77"]


def null_busiest(n_in, K, acc, rng, reps=200):
    """The paper's An2 chance model: balanced test set, accuracy acc, errors uniform over the other K-1 options."""
    per = n_in // K
    out = np.empty(reps)
    for i in range(reps):
        correct = rng.binomial(per, acc, size=K)
        true_of_err = np.repeat(np.arange(K), per - correct)
        picks = np.bincount((true_of_err + rng.integers(1, K, size=len(true_of_err))) % K, minlength=K) + correct
        out[i] = picks.max() / per
    return out.mean()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(ROOT / "results" / "phase1" / "rows.csv")
    df = df[(df.option_text == "name_def") & df.encoder.isin(OPEN) & df.dataset.isin(DATASETS)]
    df = df[df.K < df.groupby("dataset").K.transform("max")]
    key = ["dataset", "encoder", "K", "subset"]
    raw = df[df.correction == "raw"].set_index(key)
    w = df.pivot_table(index=key, columns="correction", values="accuracy")
    w["raw_err"] = (1 - raw.accuracy) * 100
    w["logK"] = np.log2(w.index.get_level_values("K"))
    w["busiest_ratio"] = raw.busiest_ratio
    rr = raw.reset_index()
    w["chance"] = pd.Series([null_busiest(int(r.n_in), int(r.K), float(r.accuracy), rng) for r in rr.itertuples()],
                            index=raw.index)
    w["excess"] = w.busiest_ratio / w.chance
    w = w.reset_index()
    w.to_csv(OUT / "e1_rows.csv", index=False)
    fits = []
    for c in CORRS:
        w["g"] = (w[c] - w["raw"]) * 100
        for ds, x in w.groupby("dataset"):
            m = smf.ols("g ~ raw_err + logK + excess + C(encoder)", x).fit()
            fits.append(dict(dataset=ds, correction=c, n=len(x), b_excess=m.params.excess, p_excess=m.pvalues.excess,
                             b_raw_err=m.params.raw_err, b_logK=m.params.logK, p_logK=m.pvalues.logK,
                             r2=m.rsquared, corr_excess_raw_err=float(x.excess.corr(x.raw_err))))
    f = pd.DataFrame(fits)
    f.to_csv(OUT / "e1_fits.csv", index=False)
    n_pos = int(((f.b_excess > 0) & (f.p_excess < 0.05)).sum())
    verdict = {"E1": "supported" if n_pos >= 4 else "not supported", "cells_positive_sig": n_pos, "cells": len(f)}
    (OUT / "e1_verdict.json").write_text(json.dumps(verdict, indent=1))
    print(f.round(4).to_string(index=False))
    print(verdict)


if __name__ == "__main__":
    main()
