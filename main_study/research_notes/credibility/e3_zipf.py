"""E3 (DESIGN.md): controlled Zipf traffic skew on balanced datasets, with prior-aware corrections. Cached embeddings only.

    python research_notes/credibility/e3_zipf.py run <dataset>   -> results/credibility/e3/<dataset>.csv
    python research_notes/credibility/e3_zipf.py score           -> results/credibility/e3_verdict.json
"""
import json
import sys

import numpy as np
import pandas as pd

from common import OPEN, OUT, SEED, acc, cis_prior, is_prior, sinkhorn_prior
from hubharness import corrections as C, corrections_ext as X, data as D
from hubharness.encoders import embed
from hubharness.options import option_texts
from hubharness.run import train_pool

S_GRID = [0.0, 0.5, 1.0, 1.5]
SEEDS = [0, 1, 2]
NB = 2000
DATASETS = ["clinc150", "banking77"]


def run(name):
    ds = D.load(name)
    K = len(ds.options)
    tl = np.asarray(ds.train_label)
    pools = [np.flatnonzero(tl == j) for j in range(K)]
    gold_all = np.asarray(ds.test_in_label)
    tests = [np.flatnonzero(gold_all == j) for j in range(K)]
    rows = []
    for enc in OPEN:
        P = train_pool(enc, name, ds)
        Qin = embed(enc, ds.test_in_text, "query", f"{name}_test_in")
        O = embed(enc, option_texts(name, ds.options, "name_def"), "option", f"{name}_opt_name_def")
        for s in S_GRID:
            for seed in SEEDS:
                rng = np.random.default_rng([SEED, DATASETS.index(name), int(s * 10), seed])
                pi = np.empty(K)
                pi[rng.permutation(K)] = np.arange(1, K + 1, dtype=float) ** (-s)
                pi /= pi.sum()
                bl = rng.choice(K, NB, p=pi)
                B = P[[rng.choice(pools[j]) for j in bl]]
                el = rng.choice(K, len(gold_all), p=pi)
                qi = np.array([rng.choice(tests[j]) for j in el])
                q, g = Qin[qi], gold_all[qi]
                est = np.bincount(C.centring(B, O, B).argmax(1), minlength=K) + 1.0
                est /= est.sum()
                methods = {
                    "raw": lambda: C.raw(q, O, B), "centring": lambda: C.centring(q, O, B),
                    "inverted_softmax": lambda: C.inverted_softmax(q, O, B),
                    "centring_inverted_softmax": lambda: C.centring_inverted_softmax(q, O, B),
                    "sinkhorn": lambda: C.sinkhorn(q, O, B),
                    "x_knn_smooth": lambda: X.knn_smooth(q, O, B, alpha=0.5),
                }
                for tag, p in (("oracle", pi), ("est", est)):
                    methods[f"inverted_softmax+{tag}"] = lambda p=p: is_prior(q, O, B, p)
                    methods[f"centring_inverted_softmax+{tag}"] = lambda p=p: cis_prior(q, O, B, p)
                    methods[f"sinkhorn+{tag}"] = lambda p=p: sinkhorn_prior(q, O, B, p)
                for m, f in methods.items():
                    rows.append(dict(dataset=name, encoder=enc, s=s, seed=seed, method=m, accuracy=acc(f(), g),
                                     top_share=float(pi.max()), top_over_mean=float(pi.max() * K)))
            print(f"[e3 {name} {enc} s={s}] done", flush=True)
    d = OUT / "e3"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / f"{name}.csv", index=False)


def score():
    df = pd.concat([pd.read_csv(p) for p in sorted((OUT / "e3").glob("*.csv"))])
    a = df.groupby(["dataset", "encoder", "s", "method"]).accuracy.mean().unstack("method")
    gain = a.drop(columns="raw").sub(a["raw"], axis=0) * 100          # (dataset, encoder, s) x method
    mean = gain.groupby(level=["dataset", "s"]).mean()
    v, ok = {}, {}
    norm = ["sinkhorn", "inverted_softmax", "centring_inverted_softmax"]
    ok["E3a"] = all(mean.loc[(d, 0.0), c] > 0 for d in DATASETS for c in norm)
    ok["E3b"] = all(all(np.diff([mean.loc[(d, s), "sinkhorn"] for s in S_GRID]) < 0) and mean.loc[(d, 1.0), "sinkhorn"] < 0
                    and int((gain.loc[(d, slice(None), 1.0), "sinkhorn"] < 0).sum()) >= 4 for d in DATASETS)
    ok["E3c"] = all(mean.loc[(d, s), "centring"] >= 0 for d in DATASETS for s in S_GRID)
    ok["E3d"] = all(mean.loc[(d, s), f"{c}+oracle"] >= 0 for d in DATASETS for s in S_GRID for c in norm) and \
        all(mean.loc[(d, s), f"{c}+oracle"] >= mean.loc[(d, s), c] for d in DATASETS for s in S_GRID if s > 0 for c in norm)
    rec = {(d, c): (mean.loc[(d, 1.0), f"{c}+est"] - mean.loc[(d, 1.0), c]) /
           max(mean.loc[(d, 1.0), f"{c}+oracle"] - mean.loc[(d, 1.0), c], 1e-9) for d in DATASETS for c in norm}
    ok["E3e"] = all(r >= 0.5 for r in rec.values())
    ok["E3f"] = all(mean.loc[(d, 1.0), "x_knn_smooth"] > 0 for d in DATASETS)
    v = {k: ("supported" if x else "not supported") for k, x in ok.items()}
    v["est_recovery_share_s1"] = {f"{d}:{c}": round(float(r), 3) for (d, c), r in rec.items()}
    v["mean_gain_pts"] = {f"{d}|s={s}": {m: round(float(x), 2) for m, x in mean.loc[(d, s)].items()}
                          for d in DATASETS for s in S_GRID}
    v["sinkhorn_below_raw_encoders_s1"] = {d: int((gain.loc[(d, slice(None), 1.0), "sinkhorn"] < 0).sum()) for d in DATASETS}
    v["raw_acc_mean"] = {f"{d}|s={s}": round(float(a["raw"].groupby(level=["dataset", "s"]).mean().loc[(d, s)]) * 100, 2)
                         for d in DATASETS for s in S_GRID}
    v["top_over_mean"] = {f"{d}|s={s}": round(float(x), 2)
                          for (d, s), x in df.groupby(["dataset", "s"]).top_over_mean.mean().items()}
    (OUT / "e3_verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else score()
