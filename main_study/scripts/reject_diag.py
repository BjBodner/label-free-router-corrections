"""EXPLORATORY D5 diagnostic (validation only): decompose the M3 kNN pool score into its two terms.

M3 = top-10 cos to the OOS pool - top-10 cos to the unlabelled bank. On held-out intents the OOS intents' own
traffic sits in the bank, so the bank term may cancel the pool term. This reports AUROC of each term alone.
    python scripts/reject_diag.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hubharness import data as D, reject_ext as R                       # noqa: E402
from hubharness.encoders import embed                                    # noqa: E402
from hubharness.run import bank_indices                                  # noqa: E402
from hubharness.splits import query_sets                                 # noqa: E402
sys.path.insert(0, str(ROOT / "scripts")); import reject_run as RR       # noqa: E402

rows = []
for variant in RR.VARIANTS:
    ds_name = "clinc150" if variant == "clinc_real" else variant[: -len("_holdout")]
    ds = D.load(ds_name)
    for enc in RR.OPEN:
        B = embed(enc, [ds.train_text[i] for i in bank_indices(len(ds.train_text), 5000, 0)], "query", f"{ds_name}_bank5000s0")
        qs = query_sets(enc, ds_name, ds, "rehearsal"); (Qe, ye) = qs["eval"]
        if variant == "clinc_real":
            Qin, Qoos = Qe, qs["oos"]
        else:
            ho = json.loads((RR.RO / "holdout.json").read_text())[ds_name]
            keep = np.array([ds.options.index(o) for o in ho["retained"]]); m = np.isin(ye, keep)
            Qin, Qoos = Qe[m], Qe[~m]
        Q = np.vstack([Qin, Qoos]); y = np.r_[np.ones(len(Qin)), np.zeros(len(Qoos))]
        tag = f"rejpool_{'clinc150_full' if variant == 'clinc_real' else variant}_gen100"
        P = embed(enc, RR._pool_texts(variant, "gen", 100), "query", tag)
        sp = R._topk_mean(Q @ P.T, 10); sb = R._topk_mean(Q @ B.T, 10)
        rows.append(dict(variant=variant, encoder=enc, pool_only=roc_auc_score(y, -sp), bank_only=roc_auc_score(y, sb),
                         m3=roc_auc_score(y, -(sp - sb))))
df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / "reject_rehearsal" / "diag_terms.csv", index=False)
print(df.groupby("variant")[["pool_only", "bank_only", "m3"]].mean().round(3).to_string())
