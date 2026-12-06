"""Print the progress-style summary of a finished results folder (raw vs best per K, best so far).

    python scripts/summarize.py results/pilot/<sha12>
"""
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
df = pd.read_csv(d / "cells.csv")
df = df[df.get("bank_size").isna()] if "bank_size" in df else df
for (enc, ds, var), g in df.groupby(["encoder", "dataset", "option_text"], sort=False):
    parts = []
    for K, h in g.groupby("K"):
        raw = h[h.correction == "raw"].acc.iloc[0]
        b = h.loc[h.acc.idxmax()]
        parts.append(f"K={K}: raw {raw:.1%} -> {b.correction} {b.acc:.1%} ({(b.acc - raw) * 100:+.1f})")
    print(f"{enc} | {ds} | {var}: " + "; ".join(parts))
mx = df[df.K == df.groupby(["encoder", "dataset"]).K.transform("max")]
cols = ["encoder", "correction", "acc", "busiest_picks", "top_err_share", "oos_absorbed", "oos_auroc"]
print("\nAt max K:\n" + mx[[c for c in cols if c in mx]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
