"""Screen the unsaturated-dataset pilot (EXPLORATORY, dev only, no API calls): is each candidate dataset hard enough
for the closed decision APIs, and does it show the hub pattern the corrections target?

Per (dataset, API): raw accuracy on the answered dev queries with a Wilson 95% CI, refusals, the busiest option's
picks over its true count (max_pick_over_true), the share of options never picked, and the train-prior imbalance.
Keep rule (pre-stated in the pilot plan, 2026-12-02): at least two APIs with raw accuracy in [40%, 85%] AND visible
hub skew (median max_pick_over_true across those APIs >= 2). Where a 300-query bank is cached too, every Arm B
correction is scored against raw (paired bootstrap CI), as in scripts/arm_b_all_methods.py.

    python scripts/unsat_pilot_screen.py -> results/unsat_pilot/screen.csv, corrections.csv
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


AD, IMB, PILOT = _load("analyze_decision"), _load("arm_b_imbalance"), _load("run_unsat_pilot")
OUT = ROOT / "results" / "unsat_pilot"
METHODS = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY, **X.PRIOR_REGISTRY}
BAND, SKEW = (0.40, 0.85), 2.0


def dev_order(n_dev):
    """The seeded dev permutation run_decision.py takes --dev-n prefixes of."""
    return np.random.default_rng(20261119).permutation(n_dev)


def explore_idx(n_dev, n=600):
    return dev_order(n_dev)[:n]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, crows = [], []
    for name in PILOT.DATASETS:
        try:
            ds = data.load(name)
        except Exception as e:  # not downloaded yet
            print(f"{name}: not loadable ({type(e).__name__}); skipped")
            continue
        pi = IMB.train_prior(name, ds)
        K = len(ds.option_names)
        for m in PILOT.MODELS:
            L = {p: AD.load_part(m, p, name) for p in ("dev", "bank")}
            if len(L["dev"]["idx"]) == 0:
                continue
            # exploratory set = first 600 of the seeded dev permutation; later queries are the replication set
            # (docs/unsat_replication_prereg.md) and must not leak into this analysis
            keep = np.isin(L["dev"]["idx"], explore_idx(len(ds.parts["dev"].texts)))
            L["dev"] = {**L["dev"], "idx": L["dev"]["idx"][keep], "z": L["dev"]["z"][keep]}
            gold_all = ds.parts["dev"].labels[L["dev"]["idx"]].astype(int)
            ok = np.isfinite(L["dev"]["z"]).all(1) & (gold_all >= 0)
            T = float(L["dev"]["T"])
            Pq = softmax(L["dev"]["z"][ok] / T, axis=1)
            gold = gold_all[ok]
            pred = Pq.argmax(1)
            hm = M.hub_metrics(pred, gold, K)
            k, n = int((pred == gold).sum()), len(gold)
            lo, hi = wilson(k, n)
            rows.append({"dataset": name, "model": m, "K": K, "n_dev": n,
                         "refused": int((~np.isfinite(L["dev"]["z"]).all(1)).sum()),
                         "acc": k / n, "acc_lo": lo, "acc_hi": hi, "in_band": BAND[0] <= k / n <= BAND[1],
                         "max_pick_over_true": hm["max_pick_over_true"],
                         "top10_pick_over_true": hm["top10_pick_over_true"],
                         "never_picked": float(np.mean(np.bincount(pred, minlength=K) == 0)),
                         "prior_max_over_min": float(pi.max() / pi.min()),
                         "n_bank": len(L["bank"]["idx"])})
            if len(L["bank"]["idx"]) < 300:
                continue
            okb = np.isfinite(L["bank"]["z"]).all(1)
            Pb = softmax(L["bank"]["z"][okb] / T, axis=1)
            correct = {}
            for c, fn in METHODS.items():
                S = fn(Pq, Pb, pi=pi) if c in X.NEEDS_PRIOR else fn(Pq, Pb)
                correct[c] = np.asarray(S).argmax(1) == gold
            for c in METHODS:
                if c == "raw":
                    continue
                bs = stats.paired_bootstrap(lambda x: x.mean(), correct["raw"].astype(float), correct[c].astype(float))
                r = {"dataset": name, "model": m, "method": c, "n_dev": n, "acc_raw": correct["raw"].mean(),
                     "acc": correct[c].mean(), "gain": bs["diff"], "gain_lo": bs["lo"], "gain_hi": bs["hi"]}
                # what the bank adds beyond the train prior alone (prior-aware methods vs the no-bank control raw+prior)
                if c in X.PRIOR_REGISTRY and c != "raw+prior":
                    bp = stats.paired_bootstrap(lambda x: x.mean(), correct["raw+prior"].astype(float),
                                                correct[c].astype(float))
                    r.update(vs_rawprior=bp["diff"], vs_rawprior_lo=bp["lo"], vs_rawprior_hi=bp["hi"])
                crows.append(r)
    if not rows:
        print("nothing cached yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "screen.csv", index=False)
    verdict = []
    for name, g in df.groupby("dataset", sort=False):
        band = g[g.in_band]
        keep = len(band) >= 2 and band.max_pick_over_true.median() >= SKEW
        verdict.append({"dataset": name, "apis_in_band": len(band), "apis_scored": len(g),
                        "median_skew_in_band": band.max_pick_over_true.median() if len(band) else np.nan,
                        "keep": keep})
    v = pd.DataFrame(verdict)
    v.to_csv(OUT / "verdict.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print("\n" + v.round(2).to_string(index=False))
    if crows:
        cd = pd.DataFrame(crows)
        cd.to_csv(OUT / "corrections.csv", index=False)
        s = cd.groupby(["dataset", "method"]).agg(mean_gain=("gain", "mean"),
                                                  helps=("gain_lo", lambda x: int((x > 0).sum())),
                                                  hurts=("gain_hi", lambda x: int((x < 0).sum())))
        s["mean_gain"] = (100 * s.mean_gain).round(1)
        print("\n" + s.sort_values("mean_gain", ascending=False).groupby(level=0).head(6).to_string())


if __name__ == "__main__":
    main()
