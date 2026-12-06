"""EXPLORATORY X5-ext (research_notes/x5_baselines/DESIGN_EXT.md): T3A on the API encoders (test) and under the E3
controlled skew (same samples as research_notes/credibility/e3_zipf.py). Cached embeddings only.

    python scripts/x5_skew.py api     -> results/x5/api_rows.csv, api_correct/*.npy
    python scripts/x5_skew.py skew    -> results/x5/skew.csv
    python scripts/x5_skew.py score   -> results/x5/ext_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubharness import corrections as C, corrections_ext as X, corrections_x5 as X5, data as D   # noqa: E402
from hubharness.encoders import embed                                                            # noqa: E402
from hubharness.options import option_texts                                                      # noqa: E402
from hubharness.run import bank_indices, evaluate_subset, train_pool                             # noqa: E402
from hubharness.splits import query_sets                                                         # noqa: E402
from hubharness.stats import holm                                                                # noqa: E402

OUT = ROOT / "results" / "x5"
API = ["openai-large", "openai-small", "gemini"]
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
E3_SEED, S_GRID, SEEDS, NB, E3_DATASETS = 20261203, [0.0, 0.5, 1.0, 1.5], [0, 1, 2], 2000, ["clinc150", "banking77"]


def _register():
    sel = json.loads((OUT / "selection.json").read_text())["chosen"]
    X.register({"knn_smooth": 0.5})
    X5.register(sel)
    return sel


def api():
    _register()
    cfg = yaml.safe_load((ROOT / "configs" / "phase1.yaml").read_text())
    corrs = ["raw", "x_knn_smooth", "x5_t3a", "x5_t3a_rawbase"]
    (OUT / "api_correct").mkdir(parents=True, exist_ok=True)
    rows = []
    for ds_name in cfg["datasets"]:
        ds = D.load(ds_name)
        bt = [ds.train_text[i] for i in bank_indices(len(ds.train_text), cfg["bank_size"], cfg["bank_seed"])]
        idx = np.arange(len(ds.options))
        for enc in API:
            qs = query_sets(enc, ds_name, ds, "test")
            (Qin, gold), Qoos = qs["eval"], qs["oos"]
            O = embed(enc, option_texts(ds_name, ds.options, "name_def"), "option", f"{ds_name}_opt_name_def")
            B = embed(enc, bt, "query", f"{ds_name}_bank{cfg['bank_size']}s{cfg['bank_seed']}")
            for c in corrs:
                r, _, correct = evaluate_subset(Qin, gold, Qoos, O, B, idx, C.CORRECTIONS[c])
                rows.append(dict(dataset=ds_name, encoder=enc, correction=c, accuracy=r["accuracy"],
                                 oos_auroc=r.get("oos_auroc")))
                np.save(OUT / "api_correct" / f"correct__{enc}__{ds_name}__name_def__{c}.npy", correct)
            print(f"[api {ds_name} {enc}] done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "api_rows.csv", index=False)


def skew():
    sel = _register()
    rows = []
    for name in E3_DATASETS:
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
                for seed in SEEDS:   # identical generator calls to e3_zipf.run
                    rng = np.random.default_rng([E3_SEED, E3_DATASETS.index(name), int(s * 10), seed])
                    pi = np.empty(K)
                    pi[rng.permutation(K)] = np.arange(1, K + 1, dtype=float) ** (-s)
                    pi /= pi.sum()
                    bl = rng.choice(K, NB, p=pi)
                    B = P[[rng.choice(pools[j]) for j in bl]]
                    el = rng.choice(K, len(gold_all), p=pi)
                    qi = np.array([rng.choice(tests[j]) for j in el])
                    q, g = Qin[qi], gold_all[qi]
                    methods = {"raw": lambda: C.raw(q, O, B),
                               "x_knn_smooth": lambda: X.knn_smooth(q, O, B, alpha=0.5),
                               "x5_t3a": lambda: X5.t3a(q, O, B, M=sel["cis"]["t3a"], base="cis"),
                               "x5_t3a_rawbase": lambda: X5.t3a(q, O, B, M=sel["raw"]["t3a"], base="raw")}
                    for m, f in methods.items():
                        rows.append(dict(dataset=name, encoder=enc, s=s, seed=seed, method=m,
                                         accuracy=float((np.asarray(f()).argmax(1) == g).mean()),
                                         top_over_mean=float(pi.max() * K)))
                print(f"[skew {name} {enc} s={s}] done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "skew.csv", index=False)


def score():
    res = {}
    # API
    a = pd.read_csv(OUT / "api_rows.csv")
    p1 = pd.read_csv(ROOT / "results" / "phase1" / "rows.csv")
    p1 = p1[(p1.option_text == "name_def") & (p1.K == p1.groupby("dataset").K.transform("max"))]
    et = pd.read_csv(ROOT / "results" / "ext_test" / "rows_merged.csv")
    et = et[(et.option_text == "name_def") & (et.K == et.groupby("dataset").K.transform("max"))]
    chk = {}
    for c, ref in [("raw", p1), ("x_knn_smooth", et)]:
        m = a[a.correction == c].merge(ref[ref.correction == c], on=["dataset", "encoder"], suffixes=("", "_ref"))
        assert len(m) == 12, (c, len(m))
        chk[c] = float((m.accuracy - m.accuracy_ref).abs().max())
        assert chk[c] < 1e-12, f"API {c} differs from the frozen run by {chk[c]}"
    acc = a.pivot_table(index=["dataset", "encoder"], columns="correction", values="accuracy")
    api = {"validity_max_abs_diff": chk}
    for c in ["x_knn_smooth", "x5_t3a", "x5_t3a_rawbase"]:
        d = acc[c] - acc["raw"]
        r = {"mean_gain_vs_raw_pts": round(float(d.mean()) * 100, 2), "pairs_below_raw": int((d < 0).sum()),
             "per_encoder_gain_vs_raw_pts": {k: round(float(v) * 100, 2) for k, v in d.groupby(level=1).mean().items()}}
        if c != "x_knn_smooth":
            ps, sg = {}, {}
            for (ds, enc) in acc.index:
                x = np.load(OUT / "api_correct" / f"correct__{enc}__{ds}__name_def__{c}.npy")
                y = np.load(OUT / "api_correct" / f"correct__{enc}__{ds}__name_def__x_knn_smooth.npy")
                n01, n10 = int((~x & y).sum()), int((x & ~y).sum())
                ps[(ds, enc)] = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                sg[(ds, enc)] = np.sign(n10 - n01)
            ph = holm(ps)
            r["vs_knn_sig_better"] = int(sum(ph[k] < 0.05 and sg[k] > 0 for k in ps))
            r["vs_knn_sig_worse"] = int(sum(ph[k] < 0.05 and sg[k] < 0 for k in ps))
            r["mean_diff_vs_knn_pts"] = round(float((acc[c] - acc["x_knn_smooth"]).mean()) * 100, 2)
        api[c] = r
    res["api"] = api
    # skew
    sk = pd.read_csv(OUT / "skew.csv")
    e3 = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "results" / "credibility" / "e3").glob("*.csv"))])
    for m in ["raw", "x_knn_smooth"]:
        mm = sk[sk.method == m].merge(e3[e3.method == m], on=["dataset", "encoder", "s", "seed"], suffixes=("", "_e3"))
        assert len(mm) == 2 * 5 * 4 * 3, (m, len(mm))
        d = float((mm.accuracy - mm.accuracy_e3).abs().max())
        assert d < 1e-12, f"skew {m} differs from E3 by {d}"
    g = sk.groupby(["dataset", "encoder", "s", "method"]).accuracy.mean().unstack("method")
    gain = g.drop(columns="raw").sub(g["raw"], axis=0) * 100
    mean = gain.groupby(level=["dataset", "s"]).mean()
    res["skew_mean_gain_vs_raw_pts"] = {f"{d}|{s}": {c: round(float(mean.loc[(d, s), c]), 2) for c in mean.columns}
                                       for d, s in mean.index}
    res["skew_top_over_mean"] = {f"{d}|{s}": round(float(v), 1) for (d, s), v in
                                 sk.groupby(["dataset", "s"]).top_over_mean.mean().items()}
    M = lambda d, s, c: float(mean.loc[(d, s), c])  # noqa: E731
    res["predictions"] = {
        "XA1_t3a_beats_knn_api": bool(api["x5_t3a"]["mean_gain_vs_raw_pts"] > api["x_knn_smooth"]["mean_gain_vs_raw_pts"]),
        "XA2_t3a_never_sig_worse_api": bool(api["x5_t3a"]["vs_knn_sig_worse"] == 0),
        "XS1_t3a_gains_at_s0_more_than_knn": bool(all(M(d, 0.0, "x5_t3a") > 0 and M(d, 0.0, "x5_t3a") > M(d, 0.0, "x_knn_smooth")
                                                      for d in E3_DATASETS)),
        "XS2_t3a_below_raw_at_s15": bool(all(M(d, 1.5, "x5_t3a") < 0 for d in E3_DATASETS)),
        "XS3_rawbase_loses_less_at_s15": bool(all(M(d, 1.5, "x5_t3a_rawbase") > M(d, 1.5, "x5_t3a") for d in E3_DATASETS)),
    }
    (OUT / "ext_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"api": api, "skew": skew, "score": score}[sys.argv[1]]()
