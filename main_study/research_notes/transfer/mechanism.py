"""EXPLORATORY: why does a foreign bank help or hurt? Two checks.

1. Class imbalance per dataset (validation and bank-pool labels; labels used for DIAGNOSIS only,
   never by a correction): max/mean class share and normalised entropy. If the true traffic is
   skewed, an in-domain bank's option statistics penalise genuinely popular options, not just hubs.

2. Per-option mechanism. For target B and foreign source A, an option's "excess foreign mass" is
       x_j = log( share of A's bank rows whose raw argmax is j + 1/n ) - log( same for B's bank + 1/n ).
   Bank-based corrections penalise options in proportion to their bank mass, so options with
   x_j > 0 should lose accuracy under A's bank relative to B's bank, and options with x_j < 0 gain.
   We report the per-encoder Spearman rho between x_j and the per-option accuracy change
   (gold-option accuracy, foreign minus in-domain), and the accuracy change split by tercile of x_j.

    python research_notes/transfer/mechanism.py     -> results/tables/mechanism_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common as K
from hubharness import data as D
from hubharness.run import bank_indices

CORRS = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn",
         "centring_inverted_softmax"]


def imbalance():
    rows = []
    for d in K.DATASETS:
        ds = D.load(d)
        Kopt = len(ds.options)
        b = bank_indices(len(ds.train_text), K.BANK_SIZE, K.BANK_SEED)
        for split, lab in [("val_in", [l for l in ds.val_label if l >= 0]),
                           ("bank", [ds.train_label[i] for i in b if ds.train_label[i] >= 0])]:
            c = np.bincount(lab, minlength=Kopt) / len(lab)
            nz = c[c > 0]
            rows.append(dict(dataset=d, split=split, K=Kopt, max_over_mean=c.max() * Kopt,
                             min_over_mean=c.min() * Kopt, cv=c.std() / c.mean(),
                             norm_entropy=float(-(nz * np.log(nz)).sum() / np.log(Kopt))))
    return pd.DataFrame(rows)


def per_option():
    corr = np.load(K.OUT / "matrix_correct.npz")
    rows, terc = [], []
    for enc in K.OPEN_ENCODERS:
        banks = {d: K.bank(enc, d) for d in K.DATASETS}
        for tgt in K.DATASETS:
            O = K.options(enc, tgt)
            Kopt = O.shape[0]
            _, (_, y) = K.rehearsal_halves(enc, tgt)
            share = {s: np.bincount((banks[s] @ O.T).argmax(1), minlength=Kopt) / len(banks[s]) for s in K.DATASETS}
            eps = 1.0 / K.BANK_SIZE
            present = np.bincount(y, minlength=Kopt) > 0
            for src in K.DATASETS:
                if src == tgt:
                    continue
                x = np.log(share[src] + eps) - np.log(share[tgt] + eps)
                for cn in CORRS:
                    c1 = corr[f"{enc}|{tgt}|{src}|{cn}"].astype(float)
                    c0 = corr[f"{enc}|{tgt}|{tgt}|{cn}"].astype(float)
                    dj = np.array([(c1[y == j] - c0[y == j]).mean() if present[j] else np.nan for j in range(Kopt)])
                    ok = present
                    rho = spearmanr(x[ok], dj[ok]).statistic
                    rows.append(dict(encoder=enc, target=tgt, source=src, correction=cn, rho=rho))
                    q = np.quantile(x[ok], [1 / 3, 2 / 3])
                    xq = x[y]
                    for name, mask in [("low x (foreign under-covers)", xq <= q[0]),
                                       ("mid x", (xq > q[0]) & (xq <= q[1])),
                                       ("high x (foreign over-covers)", xq > q[1])]:
                        terc.append(dict(encoder=enc, target=tgt, source=src, correction=cn, tercile=name,
                                         d_acc=100 * (c1[mask] - c0[mask]).mean(), n=int(mask.sum())))
    return pd.DataFrame(rows), pd.DataFrame(terc)


def main():
    tab = K.OUT / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    im = imbalance()
    im.to_csv(tab / "mechanism_imbalance.csv", index=False)
    print(im.round(3).to_string(index=False))
    r, t = per_option()
    r.to_csv(tab / "mechanism_rho.csv", index=False)
    t.to_csv(tab / "mechanism_terciles.csv", index=False)
    print(r.groupby("correction").rho.agg(["mean", "median", lambda s: (s < 0).mean()]).round(2))
    print(r.groupby(["target", "source"]).rho.mean().round(2))
    print(t.groupby(["correction", "tercile"]).d_acc.mean().unstack().round(2))


if __name__ == "__main__":
    main()
