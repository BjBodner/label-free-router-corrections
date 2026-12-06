"""Paired statistics: exact McNemar, paired bootstrap, Holm."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261130


def mcnemar_exact(correct_a, correct_b):
    """Exact (binomial) McNemar test on paired correctness vectors."""
    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    n01 = int((~a & b).sum())   # a wrong, b right
    n10 = int((a & ~b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(n01, n, 0.5).pvalue
    return {"n01": n01, "n10": n10, "p": float(p)}


def paired_bootstrap(stat_fn, n, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED, alpha=0.05):
    """stat_fn(idx) -> float on resampled query indices; returns point, lo, hi."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.arange(n))
    vals = np.array([stat_fn(rng.integers(0, n, n)) for _ in range(resamples)])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values for a dict name -> p."""
    names = sorted(pvals, key=pvals.get)
    m = len(names)
    out, running = {}, 0.0
    for i, k in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def auroc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties counted half (Mann-Whitney)."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.r_[pos, neg])
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stratified_bootstrap(stat_fn, n_a, n_b, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED, alpha=0.05):
    """Bootstrap over two independent groups (e.g. in-scope and OOS queries), resampled
    separately; stat_fn(idx_a, idx_b) -> float. Paired across methods because every
    method sees the same resampled indices when stat_fn compares them."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.arange(n_a), np.arange(n_b))
    vals = np.array([stat_fn(rng.integers(0, n_a, n_a), rng.integers(0, n_b, n_b))
                     for _ in range(resamples)])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    v = vals[~np.isnan(vals)]
    # two-sided bootstrap p-value for "statistic = 0" (percentile method), floored at 1/resamples
    p = min(1.0, max(2 * min((v <= 0).mean(), (v >= 0).mean()), 1 / len(v))) if len(v) else float("nan")
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "p": float(p),
            "n_nan": int(np.isnan(vals).sum())}
