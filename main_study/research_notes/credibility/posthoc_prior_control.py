"""POST HOC control for E3/E4 (added after their results were seen): how much of the prior-aware gain is the label
prior alone, with no bank correction? raw + prior = argmax(beta * cos + log pi), with beta the scale-free inverted-softmax
temperature (c = IS_C over the bank's raw scores). Reuses the exact E3 draws (same RNG sequence; raw accuracy is
asserted equal to the E3 rows) and the E4 cells.

    python research_notes/credibility/posthoc_prior_control.py   -> results/credibility/posthoc_prior_control.json
"""
import json

import numpy as np
import pandas as pd

from common import OPEN, OUT, SEED, acc
from e3_zipf import DATASETS, NB, S_GRID, SEEDS
from hubharness import corrections as C, data as D, data_ext as DX
from hubharness.encoders import embed
from hubharness.options import option_texts
from hubharness.run import bank_indices, train_pool


def raw_prior(q, O, B, pi):
    return C.scale_free_beta(B @ O.T, C.IS_C) * (q @ O.T) + np.log(pi)[None, :]


def e3():
    e3rows = pd.concat([pd.read_csv(p) for p in sorted((OUT / "e3").glob("*.csv"))])
    rows = []
    for name in DATASETS:
        ds = D.load(name)
        K = len(ds.options)
        tl = np.asarray(ds.train_label)
        pools = [np.flatnonzero(tl == j) for j in range(K)]
        gold_all = np.asarray(ds.test_in_label)
        tests = [np.flatnonzero(gold_all == j) for j in range(K)]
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
                    r = acc(C.raw(q, O, B), g)
                    ref = e3rows.query("dataset == @name and encoder == @enc and s == @s and seed == @seed and method == 'raw'")
                    assert abs(ref.accuracy.iloc[0] - r) < 1e-12, "draws differ from E3"
                    rows.append(dict(dataset=name, encoder=enc, s=s, seed=seed, raw=r,
                                     raw_prior_oracle=acc(raw_prior(q, O, B, pi), g),
                                     raw_prior_est=acc(raw_prior(q, O, B, est), g)))
            print(f"[posthoc e3 {name} {enc}] done", flush=True)
    df = pd.DataFrame(rows).groupby(["dataset", "encoder", "s"]).mean(numeric_only=True)
    g = df[["raw_prior_oracle", "raw_prior_est"]].sub(df.raw, axis=0) * 100
    m = g.groupby(level=["dataset", "s"]).mean()
    return {f"{d}|s={s}": {k: round(float(v), 2) for k, v in m.loc[(d, s)].items()} for d, s in m.index}


def e4():
    DX.install()
    nat, cap = D.load("jobbert_esco"), D.load("jobbert_esco_bal")
    K = len(nat.options)
    pi = np.bincount([l for l in nat.train_label if l >= 0], minlength=K) + 1.0
    pi /= pi.sum()
    out = {}
    for enc in OPEN:
        O = embed(enc, option_texts("jobbert_esco", nat.options, "name_def"), "option", "jobbert_esco_opt_name_def")
        B = embed(enc, [nat.train_text[i] for i in bank_indices(len(nat.train_text), 3000, 0)], "query", "jobbert_esco_bank3000s0")
        for tn, tk, d in (("NT", "jobbert_esco", nat), ("CT", "jobbert_esco_bal", cap)):
            q, gl = embed(enc, d.test_in_text, "query", f"{tk}_test_in"), np.asarray(d.test_in_label)
            out.setdefault(f"NB/{tn}", []).append((acc(raw_prior(q, O, B, pi), gl) - acc(C.raw(q, O, B), gl)) * 100)
        print(f"[posthoc e4 {enc}] done", flush=True)
    return {cell: round(float(np.mean(v)), 2) for cell, v in out.items()}


if __name__ == "__main__":
    res = {"note": "post hoc control, added after E3/E4 results were seen", "e3_raw_plus_prior_gain_pts": e3(),
           "e4_raw_plus_prior_gain_pts": e4()}
    (OUT / "posthoc_prior_control.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
