"""EXPLORATORY (backlog D5, research_notes/reject_option/DESIGN.md): reject option and OOS exemplar pools.

Every mechanism returns (pred, conf): pred is the decided option index (K = reject, M1/M2 only), and conf is an
in-scope confidence (higher = more in-scope), used for OOS AUROC and the 95%-coverage operating point.
Q holds all queries decided in one batch (in-scope + OOS, as hubharness/run.py does).
"""
from __future__ import annotations

import numpy as np

from hubharness import corrections as C

REJECT_TEXT = "none of these: the request is not one of the services offered here"
KNN_K = 10


def _topk_mean(S, k):
    k = min(k, S.shape[1])
    return np.partition(S, -k, axis=1)[:, -k:].mean(axis=1)


def m0(f, Q, O, bank, **_):
    s = f(Q, O, bank)
    return s.argmax(1), s.max(1)


def _with_reject(f, Q, O, bank, r):
    s = f(Q, np.vstack([O, r[None, :]]), bank)
    K = O.shape[0]
    pred = s.argmax(1)
    conf = s[:, :K].max(1) - s[:, K]
    return pred, conf


def m1(f, Q, O, bank, r_text=None, **_):
    return _with_reject(f, Q, O, bank, r_text)


def m2(f, Q, O, bank, r_text=None, pool=None, **_):
    r = C._norm((r_text + pool.mean(0))[None, :])[0]
    return _with_reject(f, Q, O, bank, r)


def knn_pool_score(Q, pool, bank, k=KNN_K, exclude_self=False, chunk=2048):
    """Mean top-k cosine to the OOS pool minus mean top-k cosine to the unlabelled bank (higher = more OOS)."""
    out = np.empty(len(Q))
    P32, B32 = pool.astype(np.float32), bank.astype(np.float32)
    for i in range(0, len(Q), chunk):
        q = Q[i:i + chunk].astype(np.float32)
        sb = q @ B32.T
        if exclude_self:   # Q is the bank itself: drop each row's own entry
            idx = np.arange(i, i + len(q))
            sb[np.arange(len(q)), idx] = -np.inf
        out[i:i + chunk] = _topk_mean(q @ P32.T, k) - _topk_mean(sb, k)
    return out


def m3(f, Q, O, bank, pool=None, **_):
    pred = f(Q, O, bank).argmax(1)
    return pred, -knn_pool_score(Q, pool, bank)


def m4(f, Q, O, bank, **_):
    pred = f(Q, O, bank).argmax(1)
    return pred, C.centring_inverted_softmax(Q, O, bank).max(1)


def m5(f, Q, O, bank, pool=None, **_):
    """z-scored M4 confidence minus z-scored M3 OOS score; z-scores fitted on the unlabelled bank."""
    pred = f(Q, O, bank).argmax(1)
    c4 = C.centring_inverted_softmax(Q, O, bank).max(1)
    c4b = C.centring_inverted_softmax(bank, O, bank).max(1)
    s3 = knn_pool_score(Q, pool, bank)
    s3b = knn_pool_score(bank, pool, bank, exclude_self=True)
    z = lambda x, ref: (x - ref.mean()) / max(ref.std(), 1e-12)
    return pred, z(c4, c4b) - z(s3, s3b)


def bank_density(Q, bank, k=KNN_K, exclude_self=False, chunk=2048):
    """Mean top-k cosine to the unlabelled bank (higher = more like recurring traffic). Added after validation."""
    return -knn_pool_score(Q, np.zeros((1, Q.shape[1])), bank, k=k, exclude_self=exclude_self, chunk=chunk)


def m6(f, Q, O, bank, **_):
    """Pool-free: z-scored M4 confidence plus z-scored bank density (added after validation, see TEST_ADDENDUM.md)."""
    pred = f(Q, O, bank).argmax(1)
    c4 = C.centring_inverted_softmax(Q, O, bank).max(1)
    c4b = C.centring_inverted_softmax(bank, O, bank).max(1)
    d, db = bank_density(Q, bank), bank_density(bank, bank, exclude_self=True)
    z = lambda x, ref: (x - ref.mean()) / max(ref.std(), 1e-12)
    return pred, z(c4, c4b) + z(d, db)


MECHANISMS = {"M0": m0, "M1": m1, "M2": m2, "M3": m3, "M4": m4, "M5": m5, "M6": m6}
NEEDS_POOL = {"M2", "M3", "M5"}
