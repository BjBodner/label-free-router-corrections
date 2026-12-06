"""Reference for Fig 4c (review round 2, reviewer A): share of CLINC150 *in-scope* test picks that land on the same
10 busiest options (chosen on validation picks, exactly as research_notes/review_v1/experiments.py run_h5 does).
A hub-free classifier would put about 10/150 of its in-scope picks there; the 10 busiest options take more by
construction, so OOS absorption should be compared with this in-scope share, not with 10/150.
Uses review_v1's cache-only loader (raises instead of embedding): no API or GPU calls.
Output: research_notes/figures_plan/data/h5_inscope_ref.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "review_v1"))
import experiments as X  # noqa: E402

rows = []
for enc in X.OPEN + X.API3:
    L = X.load(enc, "clinc150")
    K = len(L["ds"].options)
    vp = np.bincount((L["Qval"] @ L["O"].T).argmax(1), minlength=K)
    top = np.argsort(-vp, kind="stable")[:10]
    ip = (L["Qin"] @ L["O"].T).argmax(1)
    op = (L["Qoos"] @ L["O"].T).argmax(1)
    k_in = int(np.isin(ip, top).sum())
    lo, hi = X.wilson(k_in, len(ip))
    rows.append(dict(encoder=enc, n_in=len(ip), inscope_share=k_in / len(ip), in_lo=lo, in_hi=hi,
                     oos_absorbed=float(np.isin(op, top).mean()), gold_share=float(np.isin(L["gold"], top).mean())))
    print(rows[-1], flush=True)
out = HERE.parent / "data" / "h5_inscope_ref.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("wrote", out)
