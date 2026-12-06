"""Arm B, every correction on every cached decision model and dataset (dev only, EXPLORATORY, no API calls).

Methods: the 5 corrections of hubopt.corrections.PROBS_REGISTRY plus the probability-only versions of the extension
corrections (hubopt.corrections_ext; fixed values selected once by the extension on CLINC150 validation with BGE
encoders, not tuned here). Per (model, dataset): accuracy, paired bootstrap CI vs raw (1,000 resamples), exact McNemar
vs raw, Holm across all methods of that pair. Refused queries (NaN rows) are left out of the bank and of scoring.

    python scripts/arm_b_all_methods.py  -> results/decision/arm_b_all_methods.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections as C, corrections_ext as X, data, metrics as M, stats  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AD, IMB = _load("analyze_decision"), _load("arm_b_imbalance")
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
SKIP = {"or-jev-1.14"}
METHODS = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY, **X.PRIOR_REGISTRY}


def main():
    rows = []
    for name in DATASETS:
        ds = data.load(name)
        pi = IMB.train_prior(name, ds)
        for m in sorted(p.name for p in AD.CACHE.iterdir() if p.is_dir()):
            if m in SKIP:
                continue
            L = {p: AD.load_part(m, p, name) for p in ("dev", "bank")}
            if len(L["dev"]["idx"]) != 600 or len(L["bank"]["idx"]) != 300:
                continue
            T = float(L["dev"]["T"])
            ok = {p: np.isfinite(L[p]["z"]).all(1) for p in L}
            P = {p: softmax(L[p]["z"][ok[p]] / T, axis=1) for p in L}
            gold = ds.parts["dev"].labels[L["dev"]["idx"][ok["dev"]]].astype(int)
            correct, start = {}, len(rows)
            for c, fn in METHODS.items():
                S = fn(P["dev"], P["bank"], pi=pi) if c in X.NEEDS_PRIOR else fn(P["dev"], P["bank"])
                pred = np.asarray(S).argmax(1)
                correct[c] = pred == gold
                hm = M.hub_metrics(pred, gold, S.shape[1])
                rows.append({"dataset": name, "model": m, "method": c,
                             "family": ("prior-aware" if c in X.PRIOR_REGISTRY else
                                        "extension" if c in X.EXT_REGISTRY else "original"),
                             "n_dev": int(len(gold)), "acc": float(correct[c].mean()),
                             "busiest_ratio": hm.get("busiest_ratio"), "max_pick_over_true": hm.get("max_pick_over_true")})
            pv = {}
            for r in rows[start:]:
                c = r["method"]
                if c == "raw":
                    continue
                mc = stats.mcnemar(correct["raw"], correct[c])
                bs = stats.paired_bootstrap(lambda x: x.mean(), correct["raw"].astype(float), correct[c].astype(float))
                r.update(gain=bs["diff"], gain_lo=bs["lo"], gain_hi=bs["hi"], fixes=mc["b_only"], breaks=mc["a_only"],
                         p=mc["p"])
                pv[c] = mc["p"]
            # each prior-aware method against its own uniform partner (does the prior help THAT method?)
            for r in rows[start:]:
                c = r["method"]
                if c in X.PRIOR_REGISTRY:
                    u = X.UNIFORM_OF[c]
                    bs = stats.paired_bootstrap(lambda x: x.mean(), correct[u].astype(float), correct[c].astype(float))
                    r.update(vs_uniform=bs["diff"], vs_uniform_lo=bs["lo"], vs_uniform_hi=bs["hi"], uniform=u)
            adj = stats.holm(pv)
            for r in rows[start:]:
                r["p_holm"] = adj.get(r["method"], np.nan)
            print(f"{name} {m}: raw {100 * correct['raw'].mean():.1f}", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "decision" / "arm_b_all_methods.csv"
    df.to_csv(out, index=False)
    g = df[df.method != "raw"]
    summ = g.groupby("method").agg(mean_gain=("gain", "mean"), helps=("gain_lo", lambda s: int((s > 0).sum())),
                                   hurts=("gain_hi", lambda s: int((s < 0).sum())), pairs=("gain", "size"),
                                   holm_up=("p_holm", "size"))
    summ["holm_up"] = g.assign(up=(g.gain > 0) & (g.p_holm < 0.05)).groupby("method").up.sum()
    summ["mean_gain"] = (100 * summ.mean_gain).round(2)
    print(summ.sort_values("mean_gain", ascending=False).to_string())
    pr = df[df.method.isin(X.PRIOR_REGISTRY)]
    print("\nprior-aware vs its uniform partner, by dataset: mean change (points) | CI above 0 / below 0")
    t = pr.groupby(["method", "dataset"]).apply(lambda g: f"{100 * g.vs_uniform.mean():+.1f} | "
                                                    f"{int((g.vs_uniform_lo > 0).sum())}/{int((g.vs_uniform_hi < 0).sum())}")
    print(t.unstack()[DATASETS].to_string())


if __name__ == "__main__":
    main()
