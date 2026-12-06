"""Arm B on open decision models: hub metrics from per-option probabilities (no vectors), K = max.

    python scripts/analyze_decision.py [--dataset D] [models...]
        -> results/decision/arm_b_dev.csv (clinc150) or results/decision/arm_b_dev_<D>.csv

Uses cache/decision/<model>/<D>__{dev,dev_oos,bank}__name.npz; dev_oos exists only for CLINC150 (OOS metrics are
left empty elsewhere). Probabilities = softmax(z / T) with the
model's shipped temperature; corrections that need only scores (option prior, CSLS, inverted softmax, Sinkhorn,
EM prior) use the scored bank queries.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections as C, data, metrics as M, stats  # noqa: E402

CACHE = ROOT / "cache" / "decision"


def load_part(m: str, p: str, dataset: str = "clinc150") -> dict:
    """Unsharded file plus any CPU-worker shards (<...>__s<i>of<n>.npz), de-duplicated by query index."""
    fs = sorted((CACHE / m).glob(f"{dataset}__{p}__name.npz")) + sorted((CACHE / m).glob(f"{dataset}__{p}__name__s*of*.npz"))
    if not fs:
        return {"idx": np.array([], int)}
    parts = [dict(np.load(f)) for f in fs]
    idx = np.concatenate([d["idx"] for d in parts])
    z = np.concatenate([d["z"] for d in parts])
    idx, first = np.unique(idx, return_index=True)
    return {"idx": idx, "z": z[first], "T": parts[0]["T"]}


def main(models, dataset="clinc150"):
    ds = data.load(dataset)
    has_oos = "dev_oos" in ds.parts
    rows = []
    for m in models:
        L = {p: load_part(m, p, dataset) for p in (("dev", "dev_oos", "bank") if has_oos else ("dev", "bank"))}
        if any(len(L[p]["idx"]) == 0 for p in L):
            continue
        T = float(L["dev"]["T"])
        # API refusals are NaN rows (hubopt.decision_api.Refusal): out of the bank; on the query side they are left
        # out of every correction's scoring and counted wrong in acc_all, so paired gains between corrections are
        # computed on the same answered queries.
        ok = {p: np.isfinite(L[p]["z"]).all(1) for p in L}
        refused = {p: int((~ok[p]).sum()) for p in L}
        refused.setdefault("dev_oos", 0)
        P = {p: softmax(L[p]["z"][ok[p]] / T, axis=1) for p in L}
        gold = ds.parts["dev"].labels[L["dev"]["idx"][ok["dev"]]]
        n_all = len(L["dev"]["idx"])
        correct, start = {}, len(rows)
        for c, fn in C.PROBS_REGISTRY.items():
            S = fn(P["dev"], P["bank"])
            So = fn(P["dev_oos"], P["bank"]) if has_oos else None
            pred = S.argmax(1)
            correct[c] = pred == gold
            hm = M.hub_metrics(pred, gold, S.shape[1])
            rows.append({"dataset": dataset, "model": m, "correction": c, "n_dev": len(gold), "n_bank": len(P["bank"]),
                         "refused_dev": refused["dev"], "refused_oos": refused["dev_oos"], "refused_bank": refused["bank"],
                         "acc": M.accuracy(pred, gold), "acc_all": float((pred == gold).sum() / n_all), **{k: v for k, v in hm.items() if k != "hubs"},
                         **(M.oos_metrics(S, So, hm["hubs"]) if has_oos else {}),
                         **M.hub_error_confidence(softmax(S, axis=1) if c != "raw" else P["dev"], gold, hm["hubs"])})
        # same paired tests as the embedding grid: McNemar and bootstrap CI vs raw, Holm across the corrections
        pv = {}
        for r in rows[start:]:
            if r["correction"] == "raw":
                continue
            c = r["correction"]
            mc = stats.mcnemar(correct["raw"], correct[c])
            bs = stats.paired_bootstrap(lambda x: x.mean(), correct["raw"].astype(float), correct[c].astype(float))
            r.update(gain=bs["diff"], gain_lo=bs["lo"], gain_hi=bs["hi"], fixes=mc["b_only"], breaks=mc["a_only"], p=mc["p"])
            pv[c] = mc["p"]
        adj = stats.holm(pv)
        for r in rows[start:]:
            r["p_holm"] = adj.get(r["correction"], np.nan)
    out = ROOT / "results" / "decision"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / ("arm_b_dev.csv" if dataset == "clinc150" else f"arm_b_dev_{dataset}.csv"), index=False)
    print(df[[c for c in ["model", "correction", "acc", "gain", "gain_lo", "gain_hi", "p_holm", "busiest_ratio",
                          "top_err_share", "oos_auroc"] if c in df]].round(4).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    ds_name = "clinc150"
    if args[:1] == ["--dataset"]:
        ds_name, args = args[1], args[2:]
    main(args or sorted(p.name for p in CACHE.iterdir() if p.is_dir()), ds_name)
