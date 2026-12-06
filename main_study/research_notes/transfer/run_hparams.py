"""EXPLORATORY: level (b) hyperparameter transfer. Are the CLINC150-selected values
(c_IS = 1.0, c_cIS = 0.75, c_OT = 1.5, eps = 100, CSLS k = 10) near-optimal elsewhere?

Per open encoder x dataset, in-domain bank, K_max, name_def: score an extended grid on
BOTH rehearsal halves. The per-dataset optimum is chosen on half A ("fit") and its
accuracy is read on half B ("eval"), so regret = acc_B(argmax_A) - acc_B(frozen) is not
inflated by selecting and scoring on the same queries. The full-half-B oracle is also
stored (an upper bound, optimistic by construction).

    python research_notes/transfer/run_hparams.py
Writes results/hparam_rows.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import common as K
from hubharness import corrections as C

GRID_C = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
GRID_EPS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
GRID_K = [1, 3, 5, 10, 20, 50, 100]
FROZEN = {"inverted_softmax": C.IS_C, "centring_inverted_softmax": C.CIS_C, "sinkhorn": C.SINKHORN_C,
          "whitening": C.WHITEN_EPS, "csls": C.CSLS_K}
SEL_GRID = {"c": [0.5, 0.75, 1.0, 1.25, 1.5], "eps": [0.1, 1.0, 10.0, 100.0], "k": GRID_K}


def cands():
    for c in GRID_C:
        yield "inverted_softmax", "c", c, lambda q, o, b, c=c: C.inverted_softmax(q, o, b, c=c)
        yield "centring_inverted_softmax", "c", c, lambda q, o, b, c=c: C.centring_inverted_softmax(q, o, b, c=c)
        yield "sinkhorn", "c", c, lambda q, o, b, c=c: C.sinkhorn(q, o, b, c=c)
    for e in GRID_EPS:
        yield "whitening", "eps", e, lambda q, o, b, e=e: C.whitening(q, o, b, eps=e)
    for k in GRID_K:
        yield "csls", "k", k, lambda q, o, b, k=k: C.csls(q, o, b, k=k)


def main():
    K.OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for enc in K.OPEN_ENCODERS:
        t0 = time.time()
        for ds in K.DATASETS:
            try:
                (Qa, ya), (Qb, yb) = K.rehearsal_halves(enc, ds)
                O, Bk = K.options(enc, ds), K.bank(enc, ds)
            except K.MissingCache as e:
                print("MISSING", enc, ds, e)
                continue
            raw_a = float((C.raw(Qa, O, Bk).argmax(1) == ya).mean())
            raw_b = float((C.raw(Qb, O, Bk).argmax(1) == yb).mean())
            for corr, p, v, fn in cands():
                rows.append(dict(encoder=enc, dataset=ds, correction=corr, param=p, value=v,
                                 frozen=FROZEN[corr], acc_fit=float((fn(Qa, O, Bk).argmax(1) == ya).mean()),
                                 acc_eval=float((fn(Qb, O, Bk).argmax(1) == yb).mean()),
                                 raw_fit=raw_a, raw_eval=raw_b, n_fit=len(ya), n_eval=len(yb)))
        print(f"[{enc}] {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(K.OUT / "hparam_rows.csv", index=False)


if __name__ == "__main__":
    main()
