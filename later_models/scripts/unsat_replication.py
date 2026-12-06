"""Test the pre-registered replication R1-R5 (docs/unsat_replication_prereg.md) on dev queries 600-1199 of the seeded
permutation, which the exploratory pilot never saw. No API calls; reads the cached scores.

    python scripts/unsat_replication.py -> results/unsat_pilot/replication.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections as C, corrections_ext as X, data, stats  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AD, IMB, SCR = _load("analyze_decision"), _load("arm_b_imbalance"), _load("unsat_pilot_screen")
MODELS = ["jev-1.14", "openai-decisions", "gemini-decision-1"]
METHODS = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY, **X.PRIOR_REGISTRY}
PRED = [  # id, dataset, baseline, method, kind
    ("R1", "wos", "raw+prior", "knn_smooth+prior", "greater"),
    ("R2", "wos", "raw", "csls", "greater"),
    ("R3", "massive_sw", "raw+prior", "knn_smooth+prior", "greater"),
    ("R4", "mtop_en", "raw", "raw+prior", "greater"),
    ("R5", "mtop_en", "raw+prior", "knn_smooth+prior", "within2"),
]


def correctness(name, start=600, stop=1200):
    """{model: {method: bool array}} on dev queries start..stop-1 of the seeded permutation (answered, labelled).
    600-1199 = the replication set; 0-599 = the exploratory set."""
    ds = data.load(name)
    pi = IMB.train_prior(name, ds)
    n_dev = len(ds.parts["dev"].texts)
    rep = SCR.dev_order(n_dev)[start:stop]
    out = {}
    for m in MODELS:
        L = {p: AD.load_part(m, p, name) for p in ("dev", "bank")}
        sel = np.isin(L["dev"]["idx"], rep)
        idx, z = L["dev"]["idx"][sel], L["dev"]["z"][sel]
        if len(idx) < stop - start:
            print(f"{name} {m}: only {len(idx)} of {stop - start} queries cached")
        gold = ds.parts["dev"].labels[idx].astype(int)
        ok = np.isfinite(z).all(1) & (gold >= 0)
        T = float(L["dev"]["T"])
        Pq = softmax(z[ok] / T, axis=1)
        okb = np.isfinite(L["bank"]["z"]).all(1)
        Pb = softmax(L["bank"]["z"][okb] / T, axis=1)
        out[m] = {"n": int(ok.sum()), "refused": int((~np.isfinite(z).all(1)).sum())}
        for c in {"raw", "raw+prior", "csls", "knn_smooth+prior"}:
            fn = METHODS[c]
            S = fn(Pq, Pb, pi=pi) if c in X.NEEDS_PRIOR else fn(Pq, Pb)
            out[m][c] = np.asarray(S).argmax(1) == gold[ok]
    return out


def main():
    cache, rows, pv = {}, [], {}
    for pid, name, base, meth, kind in PRED:
        if name not in cache:
            cache[name] = correctness(name)
        R = cache[name]
        a = np.concatenate([R[m][base] for m in MODELS]).astype(float)
        b = np.concatenate([R[m][meth] for m in MODELS]).astype(float)
        bs = stats.paired_bootstrap(lambda x: x.mean(), a, b)
        mc = stats.mcnemar(a.astype(bool), b.astype(bool))
        row = {"id": pid, "dataset": name, "baseline": base, "method": meth, "prediction": kind, "n_pairs": len(a),
               "acc_base": a.mean(), "acc_method": b.mean(), "diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"],
               "p_mcnemar": mc["p"]}
        for m in MODELS:
            d = stats.paired_bootstrap(lambda x: x.mean(), R[m][base].astype(float), R[m][meth].astype(float))
            row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = d["diff"], d["lo"], d["hi"]
            row[f"{m}_refused"] = R[m]["refused"]
        rows.append(row)
        if kind == "greater":
            pv[pid] = mc["p"]
    adj = stats.holm(pv)
    for r in rows:
        if r["prediction"] == "greater":
            r["p_holm"] = adj[r["id"]]
            r["supported"] = bool(r["lo"] > 0 and r["p_holm"] < 0.05)
        else:  # equivalence: judged by the CI alone
            r["p_holm"] = np.nan
            r["supported"] = bool(r["lo"] > -0.02 and r["hi"] < 0.02)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "unsat_pilot" / "replication.csv"
    df.to_csv(out, index=False)
    for r in rows:
        per = "  ".join(f"{m.split('-')[0]} {100 * r[f'{m}_diff']:+.1f} [{100 * r[f'{m}_lo']:+.1f}, "
                        f"{100 * r[f'{m}_hi']:+.1f}]" for m in MODELS)
        print(f"{r['id']} {r['dataset']:<10} {r['method']} vs {r['baseline']}: {100 * r['diff']:+.2f} "
              f"[{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] n={r['n_pairs']} p_holm={r['p_holm']:.2g} "
              f"-> {'SUPPORTED' if r['supported'] else 'not supported'}\n      {per}")


if __name__ == "__main__":
    main()
