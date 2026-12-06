"""EXPLORATORY: source -> target bank-transfer matrix (levels a and c).

For each open encoder, target dataset B (rehearsal eval half of B's in-scope validation,
B's K_max options, name_def) and source bank S in
  {clinc150, banking77, hwu64, massive_en, pooled3 (the three non-B banks), pooled4 (all four)}
run every grid correction with the frozen hyperparameters, using S as the bank.
Level (c) decompositions (single foreign sources only) split a correction into the
learned statistic and the bank samples:
  whitening_mean{F}_cov{T}  /  whitening_mean{T}_cov{F}   (ZCA mean vs covariance)
  cis_mean{F}_bank{T}       /  cis_mean{T}_bank{F}        (centring mean vs IS column normaliser)
where F = foreign source, T = target's own bank.

    python research_notes/transfer/run_matrix.py
Writes results/matrix_rows.csv and results/matrix_correct.npz (per-query correctness).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import common as K
from hubharness import corrections as C
from hubharness import metrics as M

CORRS = ["raw", "centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn",
         "centring_inverted_softmax"]


def whiten_parts(Q, O, mu, w, V, eps=C.WHITEN_EPS):
    w = w + eps * w.mean()
    W = (V / np.sqrt(w)) @ V.T
    return C._scores(C._norm((Q - mu) @ W), C._norm((O - mu) @ W))


def cis_parts(Q, O, mean_bank, is_bank, c=C.CIS_C):
    mu_q = mean_bank.mean(axis=0, keepdims=True)
    Qc, Oc, Bc = C._norm(Q - mu_q), C._norm(O - O.mean(0, keepdims=True)), C._norm(is_bank - mu_q)
    return C.inverted_softmax_from_scores(Qc @ Oc.T, Bc @ Oc.T, c)


def score(S, y, Kopt):
    pred = S.argmax(1)
    conc = M.concentration(pred, y, Kopt)
    return {"accuracy": M.accuracy(pred, y), "busiest_ratio": conc["busiest_ratio"],
            "max_vs_true": conc["max_vs_true"], "pick_skew": conc["pick_skew"],
            "top_err_share": conc["top_err_share"]}, pred == y


def main():
    K.OUT.mkdir(parents=True, exist_ok=True)
    rows, correct, missing = [], {}, []
    for enc in K.OPEN_ENCODERS:
        t0 = time.time()
        try:
            banks = {d: K.bank(enc, d) for d in K.DATASETS}
        except K.MissingCache as e:
            missing.append((enc, "bank", str(e)))
            continue
        for ti, tgt in enumerate(K.DATASETS):
            try:
                _, (Q, y) = K.rehearsal_halves(enc, tgt)
                O = K.options(enc, tgt)
            except K.MissingCache as e:
                missing.append((enc, tgt, str(e)))
                continue
            others = [d for d in K.DATASETS if d != tgt]
            srcs = {d: banks[d] for d in K.DATASETS}
            srcs["pooled3"] = K.pooled_bank(banks, others, 10 * ti)
            srcs["pooled4"] = K.pooled_bank(banks, K.DATASETS, 10 * ti + 1)
            base = dict(encoder=enc, target=tgt, n=len(y), K=O.shape[0])
            for src, Bk in srcs.items():
                for cn in CORRS:
                    if cn == "raw" and src != tgt:
                        continue
                    r, ok = score(C.CORRECTIONS[cn](Q, O, Bk), y, O.shape[0])
                    rows.append({**base, "source": src, "correction": cn, "level": "a", **r})
                    correct[f"{enc}|{tgt}|{src}|{cn}"] = ok
            # level (c): learned statistic vs bank samples
            mu_t, w_t, V_t = C._bank_eig(banks[tgt])
            for src in others:
                mu_f, w_f, V_f = C._bank_eig(banks[src])
                variants = {
                    "whitening|mean=src,cov=tgt": whiten_parts(Q, O, mu_f, w_t, V_t),
                    "whitening|mean=tgt,cov=src": whiten_parts(Q, O, mu_t, w_f, V_f),
                    "cis|mean=src,bank=tgt": cis_parts(Q, O, banks[src], banks[tgt]),
                    "cis|mean=tgt,bank=src": cis_parts(Q, O, banks[tgt], banks[src]),
                }
                for vn, S in variants.items():
                    r, ok = score(S, y, O.shape[0])
                    rows.append({**base, "source": src, "correction": vn, "level": "c", **r})
                    correct[f"{enc}|{tgt}|{src}|{vn}"] = ok
        print(f"[{enc}] {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(K.OUT / "matrix_rows.csv", index=False)
    np.savez_compressed(K.OUT / "matrix_correct.npz", **correct)
    pd.DataFrame(missing, columns=["encoder", "what", "path"]).to_csv(K.OUT / "missing_cache.csv", index=False)
    print("missing:", missing or "none")


if __name__ == "__main__":
    main()
