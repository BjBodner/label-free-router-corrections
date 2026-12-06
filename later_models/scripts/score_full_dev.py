"""Every correction on the FULL dev split of each open decision model run on Modal W7/W8 (EXPLORATORY, dev only).

Same methods, prior and statistics as scripts/arm_b_all_methods.py (which only takes the 600-dev / 300-bank samples),
on all six datasets. A (model, dataset) pair is scored only when every dev row and the first 1,000 bank rows of the
seeded permutation (run_decision.py's bank sample) are cached, so every model sees the same bank: Jeva-4B's extra bank
rows (W7 scored all 5,000) are left out here. Refused/NaN rows are dropped as in arm_b_all_methods.py. Never test.

    python scripts/score_full_dev.py  -> results/decision/full_dev_all_methods.csv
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
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en", "wos", "ledgar"]
MODELS = ["kev-0.8b", "openjev-1.7b", "kev-4b", "jeva-4b"]
METHODS = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY, **X.PRIOR_REGISTRY}
BANK_N = 1000


def main():
    rows = []
    for name in DATASETS:
        ds = data.load(name)
        pi = IMB.train_prior(name, ds)
        n_dev = len(ds.parts["dev"].texts)
        bank_idx = np.sort(np.random.default_rng(20261119).permutation(len(ds.parts["bank"].texts))[:BANK_N])
        for m in MODELS:
            L = {p: AD.load_part(m, p, name) for p in ("dev", "bank")}
            if len(L["dev"]["idx"]) < n_dev or not np.isin(bank_idx, L["bank"]["idx"]).all():
                print(f"{name} {m}: incomplete (dev {len(L['dev']['idx'])}/{n_dev}), skipped", flush=True)
                continue
            keep = np.isin(L["bank"]["idx"], bank_idx)
            L["bank"] = {"idx": L["bank"]["idx"][keep], "z": L["bank"]["z"][keep], "T": L["bank"]["T"]}
            T = float(L["dev"]["T"])
            ok = {p: np.isfinite(L[p]["z"]).all(1) for p in L}
            ok["dev"] &= ds.parts["dev"].labels[L["dev"]["idx"]].astype(int) >= 0   # 1 unlabelled WoS dev row, as in unsat_pilot_screen.py
            P = {p: softmax(L[p]["z"][ok[p]] / T, axis=1) for p in L}
            gold = ds.parts["dev"].labels[L["dev"]["idx"][ok["dev"]]].astype(int)
            correct, start = {}, len(rows)
            for c, fn in METHODS.items():
                S = fn(P["dev"], P["bank"], pi=pi) if c in X.NEEDS_PRIOR else fn(P["dev"], P["bank"])
                pred = np.asarray(S).argmax(1)
                correct[c] = pred == gold
                hm = M.hub_metrics(pred, gold, S.shape[1])
                rows.append({"dataset": name, "model": m, "method": c, "K": int(S.shape[1]),
                             "family": ("prior-aware" if c in X.PRIOR_REGISTRY else
                                        "extension" if c in X.EXT_REGISTRY else "original"),
                             "n_dev": int(len(gold)), "n_bank": int(ok["bank"].sum()), "acc": float(correct[c].mean()),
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
            adj = stats.holm(pv)
            for r in rows[start:]:
                r["p_holm"] = adj.get(r["method"], np.nan)
            print(f"{name} {m}: raw {100 * correct['raw'].mean():.1f} (n = {len(gold)})", flush=True)
    out = ROOT / "results" / "decision" / "full_dev_all_methods.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
