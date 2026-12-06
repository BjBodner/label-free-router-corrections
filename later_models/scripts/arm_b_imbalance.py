"""Exploratory diagnostic (dev only, cached Arm B scores, no API calls): is the Sinkhorn / inverted-softmax damage on
MASSIVE caused by class imbalance?

Both corrections assume every option deserves an equal share of the bank (column mass 1/K). Here the same corrections
are re-run with each option's share set to its frequency in the labelled TRAIN split ("prior-aware"), which a
deployment would know; no dev or test label enters the correction. Prediction under the hypothesis: on MASSIVE (the
only imbalanced dataset) the prior-aware versions recover most of the loss; on the balanced datasets they change little.

    python scripts/arm_b_imbalance.py  -> results/decision/arm_b_imbalance.csv
"""
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections as C, data, stats  # noqa: E402

_spec = importlib.util.spec_from_file_location("ad", ROOT / "scripts" / "analyze_decision.py")
AD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AD)

DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
SKIP = {"or-jev-1.14"}          # same model as jev-1.14 through another host


def train_prior(name: str, ds) -> np.ndarray:
    """Train-split label frequency in option order (add-one smoothing so absent intents keep a little mass)."""
    src = data.SOURCES[name]
    hf = data._hf_load(src)
    train = data._named_labels(hf, src["train"], src)
    raw_order = data._option_order(hf, src, train)
    assert len(raw_order) == len(ds.option_names)
    # where the dev set was carved from train (BANKING77), leave those rows out so no dev label enters the prior
    split = data.SPLITS / f"{name}.json"
    dev_rows = set(__import__("json").loads(split.read_text()).get("dev_train_idx", [])) if split.exists() else set()
    c = Counter(y for i, y in enumerate(train) if i not in dev_rows and y != src["oos_name"])
    p = np.array([c.get(n, 0) + 1.0 for n in raw_order])
    return p / p.sum()


def variants(P_q, P_b, pi):
    lq, lb = C._logp(P_q), C._logp(P_b)
    K = P_q.shape[1]
    return {
        "raw": lq,
        "sinkhorn": lq + C._sinkhorn_target_potential(lb, 1.0, 50)[None, :],
        "sinkhorn_prior": lq + C._sinkhorn_target_potential(lb, 1.0, 50, col_mass=pi)[None, :],
        # inverted softmax equalises each option's total bank mass; the prior-aware version targets mass pi instead
        "inverted_softmax": lq - logsumexp(lb, axis=0)[None, :],
        "inverted_softmax_prior": lq - logsumexp(lb, axis=0)[None, :] + np.log(pi * K)[None, :],
    }


def main():
    rows = []
    for name in DATASETS:
        ds = data.load(name)
        pi = train_prior(name, ds)
        imb = pi.max() * len(pi)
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
            V = variants(P["dev"], P["bank"], pi)
            corr = {k: S.argmax(1) == gold for k, S in V.items()}
            for k in V:
                r = {"dataset": name, "model": m, "variant": k, "train_max_over_uniform": imb,
                     "n_dev": int(len(gold)), "acc": float(corr[k].mean())}
                for ref in ("raw", "sinkhorn", "inverted_softmax"):
                    if k == ref or (ref != "raw" and not k.startswith(ref)):
                        continue
                    bs = stats.paired_bootstrap(lambda x: x.mean(), corr[ref].astype(float), corr[k].astype(float))
                    r.update({f"vs_{ref}": bs["diff"], f"vs_{ref}_lo": bs["lo"], f"vs_{ref}_hi": bs["hi"]})
                rows.append(r)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "decision" / "arm_b_imbalance.csv"
    df.to_csv(out, index=False)
    s = df.pivot_table(index="dataset", columns="variant", values="acc", aggfunc="mean").mul(100).round(1)
    s.insert(0, "train_max/uniform", df.groupby("dataset").train_max_over_uniform.first().round(1))
    s["n_models"] = df[df.variant == "raw"].groupby("dataset").size()
    print("Mean accuracy over models (%):")
    print(s.reindex(DATASETS).to_string())
    for v, ref in (("sinkhorn_prior", "sinkhorn"), ("inverted_softmax_prior", "inverted_softmax"),
                   ("sinkhorn_prior", "raw"), ("inverted_softmax_prior", "raw")):
        g = df[df.variant == v]
        up, down = (g[f"vs_{ref}_lo"] > 0).groupby(g.dataset).sum(), (g[f"vs_{ref}_hi"] < 0).groupby(g.dataset).sum()
        print(f"{v} vs {ref}: CI above 0 {up.reindex(DATASETS).tolist()} | below 0 {down.reindex(DATASETS).tolist()} "
              f"(datasets {DATASETS})")


if __name__ == "__main__":
    main()
