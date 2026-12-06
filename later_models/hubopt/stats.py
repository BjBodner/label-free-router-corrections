"""Paired statistics fixed by the pre-registration: McNemar, bootstrap CIs, Holm."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on paired per-query correctness."""
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_only": b, "b_only": c, "p": float(p)}


def paired_bootstrap(stat, a, b, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """CI for stat(b_rows) - stat(a_rows) under the same resampled query indices."""
    rng = np.random.default_rng(seed)
    N = len(a)
    point = stat(b) - stat(a)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        diffs[i] = stat(b[idx]) - stat(a[idx])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values over one pre-declared family."""
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out
