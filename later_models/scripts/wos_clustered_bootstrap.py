"""POST HOC sensitivity (requested by the paper review, round 3; written after the results were seen):
query-clustered bootstrap for the WoS contrasts C1/C2 (test, 3 APIs) and G1/G2 (dev 0-1199, 4 new models).

The pre-registered intervals resample query-API pairs as if independent. Here each resample draws distinct queries
with replacement and carries all of that query's API rows together (cluster = query). Same point estimates; only the
interval changes. Refused rows are dropped as in the primary analysis. 1,000 resamples, seed 0.
The pre-registered intervals stay the confirmatory result.

    python scripts/wos_clustered_bootstrap.py -> results/wos_test/clustered_bootstrap.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("wtc", ROOT / "scripts" / "wos_test_confirm.py")
WTC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WTC)

SETS = {"C": ("test", 0, 1000, ["jev-1.14", "openai-decisions", "gemini-decision-1"]),
        "G": ("dev", 0, 1200, ["or-ms-decision-1", "or-d1-ultra", "or-drex-v2", "or-clef-flash"])}


def rows(part, start, stop, models):
    """Long table: query id, model, correctness per method (same filtering as wos_test_confirm.correctness)."""
    AD, IMB = WTC._load("analyze_decision"), WTC._load("arm_b_imbalance")
    ds = WTC.data.load("wos")
    pi = IMB.train_prior("wos", ds)
    want = WTC.query_ids(part, len(ds.parts[part].texts), start, stop)
    out = []
    for m in models:
        L = {p: AD.load_part(m, p, "wos") for p in (part, "bank")}
        sel = np.isin(L[part]["idx"], want)
        idx, z = L[part]["idx"][sel], L[part]["z"][sel]
        gold = ds.parts[part].labels[idx].astype(int)
        ok = np.isfinite(z).all(1) & (gold >= 0)
        T = float(L[part]["T"])
        Pq = softmax(z[ok] / T, axis=1)
        Pb = softmax(L["bank"]["z"][np.isfinite(L["bank"]["z"]).all(1)] / T, axis=1)
        d = pd.DataFrame({"query": idx[ok], "model": m})
        for c in ("raw", "raw+prior", "csls", "knn_smooth+prior"):
            S = WTC.METHODS[c](Pq, Pb, pi=pi) if c in WTC.X.NEEDS_PRIOR else WTC.METHODS[c](Pq, Pb)
            d[c] = (np.asarray(S).argmax(1) == gold[ok]).astype(float)
        out.append(d)
    return pd.concat(out, ignore_index=True)


def clustered(df, base, meth, n=1000, seed=0):
    g = df.assign(d=df[meth] - df[base]).groupby("query").d.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.empty(n)
    for i in range(n):
        j = rng.integers(0, len(s), len(s))
        boots[i] = s[j].sum() / c[j].sum()
    return s.sum() / c.sum(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(s)


def main():
    res = []
    for prefix, (part, a, b, models) in SETS.items():
        df = rows(part, a, b, models)
        for k, (_, base, meth) in enumerate(WTC.CONTRASTS, start=1):
            d, lo, hi, nq = clustered(df, base, meth)
            res.append({"id": f"{prefix}{k}", "part": part, "baseline": base, "method": meth, "n_pairs": len(df),
                        "n_queries": nq, "diff": d, "clu_lo": lo, "clu_hi": hi})
    out = pd.DataFrame(res)
    prim = pd.concat([pd.read_csv(ROOT / "results/wos_test/confirm_test.csv")[["id", "diff", "lo", "hi"]],
                      pd.read_csv(ROOT / "results/wos_more_models/pooled.csv").assign(
                          id=lambda x: x.id.str.replace("C", "G"))[["id", "diff", "lo", "hi"]]])
    out = out.merge(prim.rename(columns={"diff": "prereg_diff", "lo": "prereg_lo", "hi": "prereg_hi"}), on="id")
    assert (out["diff"] - out["prereg_diff"]).abs().max() < 1e-12, "point estimates must match the primary analysis"
    f = ROOT / "results" / "wos_test" / "clustered_bootstrap.csv"
    out.to_csv(f, index=False)
    for r in out.itertuples():
        print(f"{r.id}: {100 * r.diff:+.2f}  prereg [{100 * r.prereg_lo:+.2f}, {100 * r.prereg_hi:+.2f}]  "
              f"clustered [{100 * r.clu_lo:+.2f}, {100 * r.clu_hi:+.2f}]  ({r.n_queries} queries, {r.n_pairs} pairs)")
    print("->", f)


if __name__ == "__main__":
    main()
