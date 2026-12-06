"""review_v8 PREFLIGHT (before the freeze): data availability and shapes only. No accuracy, gain or estimate is computed.

    python research_notes/review_v8/preflight.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("review_v1_experiments", ROOT / "research_notes/review_v1/experiments.py")
V1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V1)
D, RUN, SPL = V1.D, V1.RUN, V1.SPL
from hubharness.options import option_texts       # noqa: E402
from hubharness.subsets import load_subsets       # noqa: E402

print("== D9: phase1 rows.csv")
rows = pd.read_csv(ROOT / "results/phase1/rows.csv", usecols=["K", "n_in", "encoder", "dataset", "option_text", "subset", "correction"])
r = rows[(rows.option_text == "name_def") & rows.encoder.isin(V1.OPEN)]
print("columns:", list(pd.read_csv(ROOT / "results/phase1/rows.csv", nrows=1).columns))
for name in V1.DATASETS:
    x = r[r.dataset == name]
    ks = sorted(x.K.unique())
    print(name, "K:", ks, "subsets per K:", {int(k): int(x[x.K == k].subset.nunique()) for k in ks},
          "corrections:", sorted(x.correction.unique())[:12])
    xb = x[(x.K < max(ks)) & (x.correction == "raw")]
    print("   n_in (scored queries per subset, K<Kmax) min/median/max:", int(xb.n_in.min()), int(xb.n_in.median()), int(xb.n_in.max()))
    sub = load_subsets(name)
    print("   load_subsets K:", sorted(sub), "counts:", {k: len(v) for k, v in sub.items()})
    ds = D.load(name)
    print("   test_in:", len(ds.test_in_text), "test_oos:", len(ds.test_oos_text or []), "options:", len(ds.options))
    for enc in V1.OPEN:
        L = V1.load(enc, name)
        print(f"   {enc}: Qin {L['Qin'].shape} B {L['B'].shape} O {L['O'].shape} Qoos {None if L['Qoos'] is None else L['Qoos'].shape}")

print("== S6: E3 datasets")
for name in ["clinc150", "banking77"]:
    ds = D.load(name)
    vt, vl = SPL.val_in(ds)
    cnt = np.bincount(vl, minlength=len(ds.options))
    print(name, "val_in:", len(vl), "per-class count min/max:", int(cnt.min()), int(cnt.max()), "classes with 0:", int((cnt == 0).sum()),
          "train:", len(ds.train_text), "test_in:", len(ds.test_in_text))
    for enc in V1.OPEN:
        P = RUN.train_pool(enc, name, ds)
        Qval = V1.cached_embed(enc, vt, "query", f"{name}_val_in")
        print(f"   {enc}: pool {P.shape} Qval {Qval.shape}")
for f in ["results/credibility/e3/clinc150.csv", "results/credibility/e3/banking77.csv", "results/review_v2/prior/prior.csv"]:
    t = pd.read_csv(ROOT / f)
    print(f, len(t), "columns:", list(t.columns), "methods:", sorted(t.method.unique()))
