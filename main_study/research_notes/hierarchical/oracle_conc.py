"""EXPLORATORY: busiest_ratio floor on half B if predictions were perfect (gold counts only)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hubharness import data as D
from hubharness.splits import REHEARSAL_SEED, val_in
rows = []
for ds_name in ["clinc150", "banking77"]:
    ds = D.load(ds_name)
    _, vl = val_in(ds)
    perm = np.random.default_rng(REHEARSAL_SEED).permutation(len(vl))
    yB = vl[np.sort(perm[len(perm) // 2:])]
    K = len(ds.options); c = np.bincount(yB, minlength=K)
    rows.append(dict(dataset=ds_name, n_eval=len(yB), K=K, max_true=int(c.max()), min_true=int(c.min()),
                     oracle_busiest_ratio=c.max() / (len(yB) / K)))
df = pd.DataFrame(rows); df.to_csv(Path(__file__).parent / "out" / "oracle_concentration.csv", index=False); print(df)
