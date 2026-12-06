"""EXPLORATORY: does a global (GEN) warm start for the online IS-type corrections fail because beta
is frozen at warm start?

hubharness/online.py fixes beta = c / sigma from the warm-start bank and never changes it. With a
GEN warm start, sigma comes from generic text, not from this use case's traffic. Here the online
inverted softmax and centring+IS loops are re-implemented (same updates as online.py) with three
beta policies, all warm-started from GEN:
  warm      beta from the GEN bank (= online.py behaviour)
  in        beta from the in-domain 5,000 bank (oracle reference: needs in-domain data up front)
  refit300  beta re-estimated, label-free, from the first 300 stream queries; the EMA state is then
            rebuilt exactly under the new beta (warm-start bank weight (1-a)^300, queries the rest)
Validation only (rehearsal eval half), stationary stream, seeds 0-2, name_def, K_max.
Output: out/online_beta_gen.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp

import gc_run as G
from hubharness import corrections as C
from hubharness import online as ON

REFIT_AT = 300


def run(Q, O, bank, method, beta_policy, bank_in, window=ON.EMA_WINDOW):
    a = 1.0 / window
    la, l1a = np.log(a), np.log1p(-a)
    centred = method == "centring_inverted_softmax"
    c = C.CIS_C if centred else C.IS_C
    Oc = C._norm(O - O.mean(0, keepdims=True)) if centred else O
    mu = bank.mean(0)

    def scores(X, m):
        return (C._norm(X - m) if centred else X) @ Oc.T

    Bs = scores(bank, mu)
    if beta_policy == "in":
        b = C.scale_free_beta(scores(bank_in, bank_in.mean(0)), c)
    else:
        b = C.scale_free_beta(Bs, c)
    L = logsumexp(b * Bs, axis=0) - np.log(len(Bs))
    pred = np.empty(len(Q), int)
    seen = []
    for t, q in enumerate(Q):
        if beta_policy == "refit300" and t == REFIT_AT:
            S = scores(np.asarray(seen), mu)
            b = C.scale_free_beta(S, c)
            # exact EMA state under the new beta: bank weight (1-a)^t, query i weight a(1-a)^(t-1-i)
            wi = np.log(a) + (t - 1 - np.arange(t)) * np.log1p(-a)
            Lb = logsumexp(b * scores(bank, mu), axis=0) - np.log(len(bank)) + t * np.log1p(-a)
            Lq = logsumexp(b * S + wi[:, None], axis=0)
            L = np.logaddexp(Lb, Lq)
        s = b * (scores(q[None, :], mu)[0])
        pred[t] = int(np.argmax(s - L))
        L = np.logaddexp(l1a + L, la + s)
        if centred:
            mu = (1 - a) * mu + a * q
        if t < REFIT_AT:
            seen.append(q)
    return pred


def main():
    rows = []
    encs = [e for e in G.OPEN if G.has_gen(e)]
    for enc in encs:
        for name in G.DATASETS:
            d, Qin, gold, Qoos, banks = G._cell(enc, name)
            O = G.options(enc, name, "name_def")
            for s in range(3):
                sidx, _ = ON.make_stream(gold, len(d.options), "stationary", seed=s)
                Qs, gs = Qin[sidx], gold[sidx]
                for m in ("inverted_softmax", "centring_inverted_softmax"):
                    for pol in ("warm", "in", "refit300"):
                        ok = run(Qs, O, banks["GEN"], m, pol, banks["IN"]) == gs
                        rows.append(dict(encoder=enc, dataset=name, seed=s, method=m, beta=pol,
                                         acc_all=ok.mean(), acc_last4000=ok[-4000:].mean()))
            print(enc, name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(G.OUT / "online_beta_gen.csv", index=False)
    print((df.groupby(["method", "beta"])[["acc_all", "acc_last4000"]].mean() * 100).round(2))
    print((df.groupby(["method", "beta", "dataset"]).acc_last4000.mean().unstack() * 100).round(1))


if __name__ == "__main__":
    main()
