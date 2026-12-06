"""review_v2 POST HOC (written 2026-12-04 after the run; see DESIGN.md "Dated notes"). Cached embeddings only, $0.

    python research_notes/review_v2/posthoc.py

1. Summary fix. In experiments.py score_label, the descriptive tables `stacking_mean_gain_over_proto_pts` and
   `proto_mean_acc_pts` group by K and then key every K other than 8 as "K_max", so each dataset's K_max row
   overwrites the previous one and the "K_max" entries in verdicts.json are CLINC150 only. The predictions (L1, L3,
   m*) are not affected: they look up each dataset's own K_max. This recomputes the two tables over all 4 datasets
   from label.csv -> results/review_v2/label/summary_kmax_all.csv.
2. EM diagnostic. Why sinkhorn+em and calprior+em lose: for the E3 cells, the distance between the EM prior and the
   true prior, and how much EM's prior mass sits on raw's busiest options (hubs) -> results/review_v2/prior/em_diagnostic.csv.
   Re-draws the same banks with the frozen RNG sequence; no accuracy is recomputed.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("review_v2_experiments", HERE / "experiments.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
V1, D, M, RUN, SPL, C = E.V1, E.D, E.M, E.RUN, E.SPL, E.C


def summary_fix():
    d = pd.read_csv(E.OUT / "label/label.csv")
    d["Kc"] = np.where(d.K == 8, "K=8", "K_max")
    a = d.groupby(["dataset", "encoder", "Kc", "variant", "m", "seed", "method"]).accuracy.mean()
    a = a.groupby(level=["dataset", "encoder", "Kc", "variant", "m", "method"]).mean().unstack("method") * 100
    g = a[["centring", "cis", "knn"]].sub(a["raw"], axis=0).add_prefix("gain_")
    out = pd.concat([a["raw"].rename("proto_acc"), g], axis=1).groupby(level=["Kc", "variant", "m"]).mean().round(2)
    out.to_csv(E.OUT / "label/summary_kmax_all.csv")
    print(out.to_string())


def em_diagnostic():
    rows = []
    for name in E.BAL:
        ds = D.load(name)
        K = len(ds.options)
        tl = np.asarray(ds.train_label)
        pools = [np.flatnonzero(tl == j) for j in range(K)]
        gold_all = np.asarray(ds.test_in_label)
        tests = [np.flatnonzero(gold_all == j) for j in range(K)]
        vt, vl = SPL.val_in(ds)
        for enc in E.OPEN:
            P = RUN.train_pool(enc, name, ds)
            O = V1.cached_embed(enc, E.option_texts(name, ds.options, "name_def"), "option", f"{name}_opt_name_def")
            Qval = V1.cached_embed(enc, vt, "query", f"{name}_val_in")
            T = M.fit_temperature(Qval @ O.T, vl)
            for s in [0.0, 0.5, 1.0, 1.5]:
                for seed in [0, 1, 2]:
                    rng = np.random.default_rng([E.E3_SEED, E.BAL.index(name), int(s * 10), seed])
                    pi = np.empty(K)
                    pi[rng.permutation(K)] = np.arange(1, K + 1, dtype=float) ** (-s)
                    pi /= pi.sum()
                    bl = rng.choice(K, 2000, p=pi)
                    B = P[[rng.choice(pools[j]) for j in bl]]
                    Bs = B @ O.T
                    em = E.mlls(softmax(Bs / T, axis=1))
                    est = np.bincount(C.centring(B, O, B).argmax(1), minlength=K) + 1.0
                    est /= est.sum()
                    picks = np.bincount(Bs.argmax(1), minlength=K)
                    hubs = np.argsort(-picks, kind="stable")[:10]
                    rows.append(dict(dataset=name, encoder=enc, s=s, seed=seed, T=T,
                                     tv_em=0.5 * np.abs(em - pi).sum(), tv_est=0.5 * np.abs(est - pi).sum(),
                                     tv_uniform=0.5 * np.abs(1 / K - pi).sum(),
                                     em_mass_on_raw_top10=em[hubs].sum(), true_mass_on_raw_top10=pi[hubs].sum(),
                                     em_max_over_true_max=em.max() / pi.max()))
            print(f"[em {name} {enc}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(E.OUT / "prior/em_diagnostic.csv", index=False)
    print(df.groupby(["dataset", "s"])[["tv_em", "tv_est", "tv_uniform", "em_mass_on_raw_top10",
                                        "true_mass_on_raw_top10"]].mean().round(3).to_string())


if __name__ == "__main__":
    summary_fix()
    em_diagnostic()
