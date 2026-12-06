"""EXPLORATORY: T3A in probability space on the decision models (docs/t3a_decision_prereg.md). Dev only, cached outputs,
no API calls. Two samples, exactly as the scripts whose rows it must reproduce:
  open   : the 4 open-weight models, full dev of 6 datasets, 1,000-row bank   (scripts/score_full_dev.py)
  hosted : every cached model with the 600-dev / 300-bank sample of the 4 intent datasets (scripts/arm_b_all_methods.py)
raw, knn_smooth, knn_smooth_raw and knn_smooth+prior must equal the existing rows exactly, or the run is invalid.

    python scripts/t3a_decision.py   -> results/decision/t3a_decision.csv, t3a_decision_summary.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections as C, corrections_ext as X, corrections_t3a as T, data, stats  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AD, IMB = _load("analyze_decision"), _load("arm_b_imbalance")
OUT = ROOT / "results" / "decision"
OPEN_MODELS = ["kev-0.8b", "openjev-1.7b", "kev-4b", "jeva-4b"]
OPEN_DATASETS = ["clinc150", "banking77", "hwu64", "massive_en", "wos", "ledgar"]
HOSTED_DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
SKIP = {"or-jev-1.14"}
REF = {"raw": C.PROBS_REGISTRY["raw"], "knn_smooth": X.EXT_REGISTRY["knn_smooth"],
       "knn_smooth_raw": X.EXT_REGISTRY["knn_smooth_raw"], "knn_smooth+prior": X.PRIOR_REGISTRY["knn_smooth+prior"]}
METHODS = {**REF, **T.T3A_REGISTRY, **T.T3A_PRIOR_REGISTRY}
NEEDS_PRIOR = set(X.PRIOR_REGISTRY) | set(T.T3A_PRIOR_REGISTRY)
PAIRS = [("t3a", "knn_smooth"), ("t3a_raw", "knn_smooth_raw"), ("t3a+prior", "knn_smooth+prior")]


def score_pair(sample, name, m, P, gold, pi, rows, correct_store):
    correct = {}
    for c, fn in METHODS.items():
        S = fn(P["dev"], P["bank"], pi=pi) if c in NEEDS_PRIOR else fn(P["dev"], P["bank"])
        correct[c] = np.asarray(S).argmax(1) == gold
        rows.append({"sample": sample, "dataset": name, "model": m, "method": c, "n_dev": int(len(gold)),
                     "n_bank": int(len(P["bank"])), "acc": float(correct[c].mean())})
    correct_store[(sample, name, m)] = correct


def main():
    rows, store = [], {}
    # open-weight models, full dev (as score_full_dev.py)
    for name in OPEN_DATASETS:
        ds = data.load(name)
        pi = IMB.train_prior(name, ds)
        n_dev = len(ds.parts["dev"].texts)
        bank_idx = np.sort(np.random.default_rng(20261119).permutation(len(ds.parts["bank"].texts))[:1000])
        for m in OPEN_MODELS:
            L = {p: AD.load_part(m, p, name) for p in ("dev", "bank")}
            if len(L["dev"]["idx"]) < n_dev or not np.isin(bank_idx, L["bank"]["idx"]).all():
                continue
            keep = np.isin(L["bank"]["idx"], bank_idx)
            L["bank"] = {"idx": L["bank"]["idx"][keep], "z": L["bank"]["z"][keep], "T": L["bank"]["T"]}
            T_ = float(L["dev"]["T"])
            ok = {p: np.isfinite(L[p]["z"]).all(1) for p in L}
            ok["dev"] &= ds.parts["dev"].labels[L["dev"]["idx"]].astype(int) >= 0
            P = {p: softmax(L[p]["z"][ok[p]] / T_, axis=1) for p in L}
            gold = ds.parts["dev"].labels[L["dev"]["idx"][ok["dev"]]].astype(int)
            score_pair("open", name, m, P, gold, pi, rows, store)
            print(f"open {name} {m} done", flush=True)
    # every cached model, 600 dev / 300 bank (as arm_b_all_methods.py), restricted to the (dataset, model) pairs of
    # arm_b_all_methods.csv: the cache has since gained open models with the same sample (W4), which that table lacks
    ref_pairs = set(map(tuple, pd.read_csv(OUT / "arm_b_all_methods.csv")[["dataset", "model"]].drop_duplicates().values))
    for name in HOSTED_DATASETS:
        ds = data.load(name)
        pi = IMB.train_prior(name, ds)
        for m in sorted(p.name for p in AD.CACHE.iterdir() if p.is_dir()):
            if m in SKIP or (name, m) not in ref_pairs:
                continue
            L = {p: AD.load_part(m, p, name) for p in ("dev", "bank")}
            if len(L["dev"]["idx"]) != 600 or len(L["bank"]["idx"]) != 300:
                continue
            T_ = float(L["dev"]["T"])
            ok = {p: np.isfinite(L[p]["z"]).all(1) for p in L}
            P = {p: softmax(L[p]["z"][ok[p]] / T_, axis=1) for p in L}
            gold = ds.parts["dev"].labels[L["dev"]["idx"][ok["dev"]]].astype(int)
            score_pair("hosted", name, m, P, gold, pi, rows, store)
            print(f"hosted {name} {m} done", flush=True)
    df = pd.DataFrame(rows)
    # validity: reproduce the existing rows exactly
    chk = {}
    for sample, f in [("open", "full_dev_all_methods.csv"), ("hosted", "arm_b_all_methods.csv")]:
        ref = pd.read_csv(OUT / f)
        mm = df[(df["sample"] == sample) & df.method.isin(REF)].merge(ref, on=["dataset", "model", "method"],
                                                                         suffixes=("", "_ref"))
        assert len(mm) == len(df[(df["sample"] == sample) & df.method.isin(REF)]), (sample, "unmatched rows")
        chk[sample] = float((mm.acc - mm.acc_ref).abs().max())
        assert chk[sample] < 1e-12, f"{sample}: differs from {f} by {chk[sample]}"
    df.to_csv(OUT / "t3a_decision.csv", index=False)
    # summary: mean gain over raw, and paired McNemar (Holm within sample x comparison) against the kNN partner
    res = {"validity_max_abs_diff": chk}
    for sample in ["open", "hosted"]:
        d = df[df["sample"] == sample]
        a = d.pivot_table(index=["dataset", "model"], columns="method", values="acc")
        hosted_mask = ~a.index.get_level_values(1).isin(OPEN_MODELS) if sample == "hosted" else np.ones(len(a), bool)
        a = a[hosted_mask]
        r = {"n_pairs": int(len(a)), "models": sorted(a.index.get_level_values(1).unique()),
             "mean_gain_vs_raw_pts": {c: round(float((a[c] - a["raw"]).mean()) * 100, 2) for c in METHODS if c != "raw"},
             "pairs_below_raw": {c: int(((a[c] - a["raw"]) < 0).sum()) for c in METHODS if c != "raw"},
             "per_model_gain_vs_raw_pts": {c: {k: round(float(v) * 100, 2) for k, v in
                                               (a[c] - a["raw"]).groupby(level=1).mean().items()}
                                           for c in ["knn_smooth", "t3a", "t3a_raw", "knn_smooth+prior", "t3a+prior"]}}
        for t, k in PAIRS:
            ps, sg = {}, {}
            for (ds_, m) in a.index:
                x, y = store[(sample, ds_, m)][t], store[(sample, ds_, m)][k]
                n01, n10 = int((~x & y).sum()), int((x & ~y).sum())
                ps[(ds_, m)] = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                sg[(ds_, m)] = np.sign(n10 - n01)
            ph = stats.holm(ps)
            r[f"{t}_vs_{k}"] = {"mean_diff_pts": round(float((a[t] - a[k]).mean()) * 100, 2),
                                "sig_better": int(sum(ph[q] < 0.05 and sg[q] > 0 for q in ps)),
                                "sig_worse": int(sum(ph[q] < 0.05 and sg[q] < 0 for q in ps))}
        res[sample] = r
    g = lambda s, c: res[s]["mean_gain_vs_raw_pts"][c]  # noqa: E731
    res["predictions"] = {
        "D1_open_t3a_beats_knn": bool(g("open", "t3a") > g("open", "knn_smooth")),
        "D2_open_t3a_prior_ge_knn_prior": bool(g("open", "t3a+prior") >= g("open", "knn_smooth+prior")),
        "D3_hosted_t3a_raw_within_1_of_raw": bool(abs(g("hosted", "t3a_raw")) <= 1.0),
        "D4_hosted_t3a_is_below_raw": bool(g("hosted", "t3a") < 0),
    }
    (OUT / "t3a_decision_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
