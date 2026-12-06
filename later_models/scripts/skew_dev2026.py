"""E3-style controlled Zipf skew on the DEV split for the 2026 encoders <= 4B and the open decision models <= 4B
(EXPLORATORY; never test). It checks whether the prior-aware techniques recommended for these models still help
when option traffic is skewed, which the frozen E3 run (research_notes/credibility/e3_zipf.py, 2025 encoders, test
split) never tested.

Design follows E3: S_GRID x SEEDS, a random option ranking per (s, seed) with pi_j ~ rank^-s; the bank (NB rows) and
the query set (same size as the labelled dev set) are resampled per option from that pi, with replacement. Everything
runs in probability space (as score_full_dev.py / score_embed_all_methods.py): encoders use softmax(cos / T) with T
fitted on the bank rows' train labels; decision models use their own logits and T. The prior-aware methods get
either the oracle pi or a label-free estimate (raw arg-max counts on the resampled bank + 1, as E3's estimate).

    python scripts/skew_dev2026.py  -> results/skew_dev/skew_dev.csv (per run), skew_dev_summary.csv (mean gain)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections as C, corrections_ext as X, data, metrics as M  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EA, AD = _load("score_embed_all_methods"), _load("analyze_decision")
S_GRID, SEEDS, NB, SEED = [0.0, 0.5, 1.0, 1.5], [0, 1, 2], 2000, 20261204
DATASETS = ["clinc150", "banking77"]
ENCODERS = [e for e in EA.ENCODERS if not e.endswith(("8b", "14b", "27b"))]
DECISION = ["kev-0.8b", "openjev-1.7b", "kev-4b", "jeva-4b"]
BALANCED = ["raw", "csls", "inverted_softmax", "sinkhorn", "knn_smooth", "ot_unbalanced", "em_prior"]
PRIOR = ["raw+prior", "inverted_softmax+prior", "sinkhorn+prior", "knn_smooth+prior", "ot_unbalanced+prior"]
ALL = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY, **X.PRIOR_REGISTRY}


def probs(name, ds, model, bank_lab):
    """(P_dev, gold_dev, P_bank, bank_gold) for one model on one dataset, or None if not cached."""
    gold_all = ds.parts["dev"].labels.astype(int)
    if model in DECISION:
        L = {p: AD.load_part(model, p, name) for p in ("dev", "bank")}
        if len(L["dev"]["idx"]) < len(gold_all) or len(L["bank"]["idx"]) < 1000:
            return None
        T = float(L["dev"]["T"])
        ok_d = np.isfinite(L["dev"]["z"]).all(1) & (gold_all[L["dev"]["idx"]] >= 0)
        ok_b = np.isfinite(L["bank"]["z"]).all(1)
        bidx = L["bank"]["idx"][ok_b]
        return (softmax(L["dev"]["z"][ok_d] / T, axis=1), gold_all[L["dev"]["idx"][ok_d]],
                softmax(L["bank"]["z"][ok_b] / T, axis=1), bank_lab[bidx])
    E = {p: EA.cached(model, ds.parts[p].texts, f"{name}__{p}", "query") for p in ("dev", "bank")}
    O = EA.cached(model, data.option_texts(ds, "name"), f"{name}__options_name", "option")
    if O is None or any(v is None for v in E.values()):
        return None
    keep = gold_all >= 0
    S_dev, S_bank = E["dev"][keep] @ O.T, E["bank"] @ O.T
    T = M.fit_temperature(S_bank[bank_lab >= 0], bank_lab[bank_lab >= 0])
    return softmax(S_dev / T, axis=1), gold_all[keep], softmax(S_bank / T, axis=1), bank_lab


def main():
    out = ROOT / "results" / "skew_dev"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in DATASETS:
        ds = data.load(name)
        K = len(ds.option_names)
        bank_lab = EA.bank_labels(name, ds)
        for model in ENCODERS + DECISION:
            got = probs(name, ds, model, bank_lab)
            if got is None:
                print(f"{name} {model}: not cached, skipped", flush=True)
                continue
            Pd, gd, Pb, gb = got
            dev_pool = [np.flatnonzero(gd == j) for j in range(K)]
            bank_pool = [np.flatnonzero(gb == j) for j in range(K)]
            if any(len(p) == 0 for p in dev_pool) or any(len(p) == 0 for p in bank_pool):
                have = [j for j in range(K) if len(dev_pool[j]) and len(bank_pool[j])]
            else:
                have = list(range(K))
            for s in S_GRID:
                for seed in SEEDS:
                    rng = np.random.default_rng([SEED, DATASETS.index(name), int(s * 10), seed])
                    pi = np.zeros(K)
                    pi[np.array(have)[rng.permutation(len(have))]] = np.arange(1, len(have) + 1, dtype=float) ** (-s)
                    pi /= pi.sum()
                    bl = rng.choice(K, NB, p=pi)
                    B = Pb[[rng.choice(bank_pool[j]) for j in bl]]
                    el = rng.choice(K, len(gd), p=pi)
                    qi = np.array([rng.choice(dev_pool[j]) for j in el])
                    Q, g = Pd[qi], gd[qi]
                    est = np.bincount(B.argmax(1), minlength=K) + 1.0
                    est /= est.sum()
                    res = {m: ALL[m](Q, B) for m in BALANCED}
                    for tag, p in (("oracle", pi), ("est", est)):
                        for m in PRIOR:
                            res[f"{m}:{tag}"] = ALL[m](Q, B, pi=p)
                    for m, S in res.items():
                        rows.append(dict(dataset=name, model=model, kind="decision" if model in DECISION else "embedding",
                                         s=s, seed=seed, method=m, acc=float((np.asarray(S).argmax(1) == g).mean()),
                                         top_over_mean=float(pi.max() * K)))
            r = pd.DataFrame([x for x in rows if x["dataset"] == name and x["model"] == model])
            a = r.groupby(["s", "method"]).acc.mean().unstack()
            print(f"{name} {model}: raw " + " ".join(f"s{s}:{100 * a.loc[s, 'raw']:.1f}" for s in S_GRID)
                  + " | knn+prior:oracle gain " + " ".join(f"{100 * (a.loc[s, 'knn_smooth+prior:oracle'] - a.loc[s, 'raw']):+.1f}" for s in S_GRID)
                  + " | :est " + " ".join(f"{100 * (a.loc[s, 'knn_smooth+prior:est'] - a.loc[s, 'raw']):+.1f}" for s in S_GRID), flush=True)
            pd.DataFrame(rows).to_csv(out / "skew_dev.csv", index=False)
    df = pd.DataFrame(rows)
    a = df.groupby(["dataset", "kind", "model", "s", "method"]).acc.mean().unstack("method")
    gain = (a.drop(columns="raw").sub(a["raw"], axis=0) * 100).stack().rename("gain_pts").reset_index()
    summ = gain.groupby(["dataset", "kind", "s", "method"]).gain_pts.agg(["mean", "min", "max", "count"]).reset_index()
    summ.to_csv(out / "skew_dev_summary.csv", index=False)
    print("->", out)


if __name__ == "__main__":
    main()
