"""EXPLORATORY: label-free descriptors of a (source bank A, target B) pair that might predict
how well A's bank works for B. All are computable without labels at deployment time,
except the two dataset-level overlap counts (label names, verbatim text), which are
reported as context.

Per encoder and ordered pair (A, B):
  mean_dist2_rel  ||mu_A - mu_B||^2 / trace(Cov_B)          (bank means, scale-free)
  mean_cos        cos(mu_A, mu_B)
  mmd2            unbiased RBF MMD^2 between A's bank and B's bank (1,500 rows each,
                  bandwidth = median pairwise distance in B's bank sample)
  opt_cover       mean over B's options of max cosine to A's options (name_def)
  q_cover_rel     mean top-10 cosine of B's eval queries to A's bank, minus the same to B's bank
  prior_corr      Pearson r between the option-prior vectors mean_bank(s_bj) of A's and B's
                  banks over B's options (what option prior / IS actually use)
  support         share of B's options that are the raw argmax of >= 10 of A's bank rows
Dataset-level: name_overlap (share of B's intent names also in A), text_overlap (share of
B's eval utterances found verbatim, case/space-normalised, in A's bank).

    python research_notes/transfer/predictors.py      -> results/predictors.csv
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import common as K
from hubharness import data as D
from hubharness.options import render_name

N_MMD, SEED = 1500, 20261201


def norm_text(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def mmd2_rbf(X, Y, sigma):
    g = 1.0 / (2 * sigma ** 2)

    def k(A, B):
        d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-g * np.clip(d, 0, None))
    kxx, kyy, kxy = k(X, X), k(Y, Y), k(X, Y)
    n, m = len(X), len(Y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                 - 2 * kxy.mean())


def topk_mean(Q, Bk, k=10):
    S = Q @ Bk.T
    return float(np.sort(S, axis=1)[:, -k:].mean())


def main():
    names = {d: {render_name(o) for o in D.load(d).options} for d in K.DATASETS}
    btext = {d: {norm_text(t) for t in K.bank_texts(d)} for d in K.DATASETS}
    etext = {d: [norm_text(t) for t in K.rehearsal_texts(d)] for d in K.DATASETS}
    rows = []
    rng = np.random.default_rng(SEED)
    for enc in K.OPEN_ENCODERS:
        banks = {d: K.bank(enc, d).astype(np.float64) for d in K.DATASETS}
        opts = {d: K.options(enc, d).astype(np.float64) for d in K.DATASETS}
        evalq = {d: K.rehearsal_halves(enc, d)[1][0].astype(np.float64) for d in K.DATASETS}
        sub = {d: banks[d][rng.choice(len(banks[d]), N_MMD, replace=False)] for d in K.DATASETS}
        for B in K.DATASETS:
            mu_B = banks[B].mean(0)
            tr_B = float(((banks[B] - mu_B) ** 2).sum(1).mean())
            Yb = sub[B]
            dd = (Yb ** 2).sum(1)[:, None] + (Yb ** 2).sum(1)[None, :] - 2 * Yb @ Yb.T
            sigma = float(np.sqrt(np.median(dd[np.triu_indices(len(Yb), 1)].clip(0))))
            own_cover = topk_mean(evalq[B], banks[B])
            prior_B = (banks[B] @ opts[B].T).mean(0)
            for A in K.DATASETS:
                mu_A = banks[A].mean(0)
                SA = banks[A] @ opts[B].T
                picks = np.bincount(SA.argmax(1), minlength=opts[B].shape[0])
                rows.append(dict(
                    encoder=enc, source=A, target=B,
                    mean_dist2_rel=float(((mu_A - mu_B) ** 2).sum() / tr_B),
                    mean_cos=float(mu_A @ mu_B / np.linalg.norm(mu_A) / np.linalg.norm(mu_B)),
                    mmd2=mmd2_rbf(sub[A], Yb, sigma) if A != B else 0.0,
                    opt_cover=float((opts[B] @ opts[A].T).max(1).mean()),
                    q_cover_rel=topk_mean(evalq[B], banks[A]) - own_cover,
                    prior_corr=float(np.corrcoef(SA.mean(0), prior_B)[0, 1]),
                    support=float((picks >= 10).mean()),
                    name_overlap=len(names[A] & names[B]) / len(names[B]),
                    text_overlap=float(np.mean([t in btext[A] for t in etext[B]])),
                ))
        print(enc, "done", flush=True)
    pd.DataFrame(rows).to_csv(K.OUT / "predictors.csv", index=False)


if __name__ == "__main__":
    main()
