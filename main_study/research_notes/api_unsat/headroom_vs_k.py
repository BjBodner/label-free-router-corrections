"""POST HOC (exploratory): does the gain grow with K beyond what raw error (headroom) explains?

Phase 1 test rows: name_def, 5 open encoders, every K below the full set, 30 random subsets per K.
Per dataset and correction, OLS: gain_pts ~ raw_err + log2 K + C(encoder). The subsets at one K differ in which options
they contain, so raw error varies within K as well as across it.

    python research_notes/api_unsat/headroom_vs_k.py   -> research_notes/api_unsat/headroom_vs_k.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
CORRS = ["centring", "centring_inverted_softmax", "sinkhorn"]


def main():
    df = pd.read_csv(ROOT / "results" / "phase1" / "rows.csv")
    df = df[(df.option_text == "name_def") & df.encoder.isin(OPEN)]
    w = df.pivot_table(index=["dataset", "encoder", "K", "subset"], columns="correction", values="accuracy").reset_index()
    w["raw_err"] = (1 - w["raw"]) * 100
    w["logK"] = np.log2(w.K)
    rows = []
    for c in CORRS:
        w["g"] = (w[c] - w["raw"]) * 100
        for ds, x in w.groupby("dataset"):
            x = x[x.K < x.K.max()]
            m0 = smf.ols("g ~ logK + C(encoder)", x).fit()
            m = smf.ols("g ~ raw_err + logK + C(encoder)", x).fit()
            rows.append(dict(correction=c, dataset=ds, n=len(x), slope_logK_alone=m0.params.logK,
                             slope_logK_given_err=m.params.logK, p_logK_given_err=m.pvalues.logK,
                             pts_per_pt_raw_err=m.params.raw_err, p_raw_err=m.pvalues.raw_err))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(Path(__file__).with_suffix(".csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
