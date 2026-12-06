"""E2 (DESIGN.md): the K grid with a subset-matched bank versus a same-size unmatched bank. Cached embeddings only.

    python research_notes/credibility/e2_matched_bank.py run <dataset>     -> results/credibility/e2/<dataset>.csv
    python research_notes/credibility/e2_matched_bank.py score             -> results/credibility/e2_verdict.json
"""
import json
import sys

import numpy as np
import pandas as pd

from common import FROZEN7, OPEN, OUT, SEED, acc
from hubharness import corrections as C, data as D
from hubharness.encoders import embed
from hubharness.options import option_texts
from hubharness.run import train_pool
from hubharness.subsets import load_subsets

NB = 500
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
DS_ID = {d: i for i, d in enumerate(DATASETS)}


def run(name):
    ds = D.load(name)
    subsets = load_subsets(name)
    Kmax = len(ds.options)
    n2i = {n: i for i, n in enumerate(ds.options)}
    tl = np.asarray(ds.train_label)
    gold_all = np.asarray(ds.test_in_label)
    rows = []
    for enc in OPEN:
        P = train_pool(enc, name, ds)
        Qin = embed(enc, ds.test_in_text, "query", f"{name}_test_in")
        Oall = embed(enc, option_texts(name, ds.options, "name_def"), "option", f"{name}_opt_name_def")
        for K, sets in sorted(subsets.items()):
            for si, names in enumerate(sets):
                idx = np.array([n2i[n] for n in names])
                rng = np.random.default_rng([SEED, DS_ID[name], K, si])
                in_pool = np.flatnonzero(np.isin(tl, idx))
                nb = min(NB, len(in_pool))
                matched = rng.choice(in_pool, nb, replace=False)
                unmatched = matched if K == Kmax else rng.choice(len(P), nb, replace=False)
                remap = -np.ones(Kmax, int)
                remap[idx] = np.arange(len(idx))
                keep = remap[gold_all] >= 0
                q, g, O = Qin[keep], remap[gold_all[keep]], Oall[idx]
                for variant, b in (("matched", matched), ("unmatched", unmatched)):
                    B = P[b]
                    for c in ["raw"] + FROZEN7:
                        rows.append(dict(dataset=name, encoder=enc, K=K, subset=si, variant=variant, correction=c,
                                         n_bank=nb, accuracy=acc(C.CORRECTIONS[c](q, O, B), g)))
        print(f"[e2 {name} {enc}] done", flush=True)
    d = OUT / "e2"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / f"{name}.csv", index=False)


def h1_pass(gain_by_K):
    Ks = sorted(gain_by_K)
    v = [gain_by_K[k] for k in Ks]
    return all(b - a >= -0.3 for a, b in zip(v, v[1:])) and v[-1] > v[0]


def score():
    import statsmodels.formula.api as smf
    df = pd.concat([pd.read_csv(p) for p in sorted((OUT / "e2").glob("*.csv"))])
    a = df.pivot_table(index=["dataset", "encoder", "variant", "K", "subset"], columns="correction", values="accuracy")
    gains = a[FROZEN7].sub(a["raw"], axis=0) * 100
    res, fits = {}, []
    for (ds, variant), g in gains.groupby(level=["dataset", "variant"]):
        Kmax = g.index.get_level_values("K").max()
        per_enc_pass, k8 = {}, {}
        for enc, ge in g.groupby(level="encoder"):
            mean_by_K = ge.groupby(level="K").mean()
            best = mean_by_K.loc[Kmax].idxmax()              # best of 7 chosen at K_max, as in H1
            per_enc_pass[enc] = h1_pass(mean_by_K[best].to_dict())
            k8[enc] = float(mean_by_K[best].loc[8])
            sub = ge[best].reset_index()
            sub = sub[sub.K < Kmax]
            sub["raw_err"] = (1 - a.loc[(ds, enc, variant)].reset_index().query("K < @Kmax").raw.values) * 100
            fits.append(dict(dataset=ds, variant=variant, encoder=enc, best=best,
                             **{f"best_gain_K{k}": float(v) for k, v in mean_by_K[best].items()}))
        res[(ds, variant)] = dict(h1_pass=per_enc_pass, k8_best_gain_mean=float(np.mean(list(k8.values()))))
    # headroom regression on the best-of-7 gain per subset (best chosen per encoder at K_max)
    F = pd.DataFrame(fits)
    reg = {}
    for (ds, variant), f in F.groupby(["dataset", "variant"]):
        parts = []
        for r in f.itertuples():
            x = (a.loc[(ds, r.encoder, variant)][r.best] - a.loc[(ds, r.encoder, variant)]["raw"]).reset_index()
            x.columns = ["K", "subset", "gain"]
            x["gain"] *= 100
            x["raw_err"] = (1 - a.loc[(ds, r.encoder, variant)]["raw"].values) * 100
            x["encoder"] = r.encoder
            parts.append(x[x.K < x.K.max()])
        x = pd.concat(parts)
        x["logK"] = np.log2(x.K)
        m = smf.ols("gain ~ raw_err + logK + encoder", x).fit()
        reg[(ds, variant)] = float(m.params.logK)
    out, flags = {}, {"a": 0, "b": 0, "c": 0}
    for ds in sorted({k[0] for k in res}):
        m, u = res[(ds, "matched")], res[(ds, "unmatched")]
        pm, pu = sum(m["h1_pass"].values()), sum(u["h1_pass"].values())
        out[ds] = dict(k8_best_gain_matched=round(m["k8_best_gain_mean"], 2), k8_best_gain_unmatched=round(u["k8_best_gain_mean"], 2),
                       h1_encoders_pass_matched=pm, h1_encoders_pass_unmatched=pu,
                       logK_coef_matched=round(reg[(ds, "matched")], 3), logK_coef_unmatched=round(reg[(ds, "unmatched")], 3))
        flags["a"] += m["k8_best_gain_mean"] > u["k8_best_gain_mean"]
        flags["c"] += reg[(ds, "matched")] < reg[(ds, "unmatched")]
    # H1 rule needs >= 3/4 datasets per encoder
    enc_pass = {v: sum(sum(res[(ds, v)]["h1_pass"][e] for ds in out) >= 3 for e in OPEN) for v in ("matched", "unmatched")}
    verdict = dict(E2_1="supported" if flags["a"] >= 3 else "not supported",
                   E2_2="supported" if enc_pass["matched"] < enc_pass["unmatched"] else "not supported",
                   E2_3="supported" if flags["c"] >= 3 else "not supported",
                   H1_encoders_pass=enc_pass, per_dataset=out)
    F.to_csv(OUT / "e2_best_by_K.csv", index=False)
    (OUT / "e2_verdict.json").write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else score()
