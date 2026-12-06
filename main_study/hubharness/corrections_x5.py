"""EXPLORATORY X5 baselines (research_notes/x5_baselines/DESIGN.md): neighbourhood methods against kNN smoothing.

Same contract as hubharness/corrections.py: f(Q, O, bank) -> (n_q, K) scores, decision = argmax.
All are inductive: they read the unlabelled bank, never other test queries or labels.
  LAME            Boudiaf et al. 2022, Laplacian-regularised MLE
  label spreading Zhou et al. 2004
  T3A             Iwasawa & Matsuo 2021, template adjustment (bank as support set)
Primary variants start from the centring + IS (cIS) posteriors, as kNN smoothing does; *_rawbase start from the
raw-cosine softmax, as the methods were published.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import sparse
from scipy.special import logsumexp, softmax

from hubharness import corrections as C
from hubharness.corrections_ext import _cis_logpost, _lsm

GRIDS = {
    "lame": ("k", [1, 3, 5, 10, 20]),
    "label_spreading": ("alpha", [0.25, 0.5, 0.75, 0.9, 0.99]),
    "t3a": ("M", [1, 5, 20, 50, 100, -1]),
}
# conservative = closer to "no change": smaller k, smaller alpha, larger M (-1 = all = largest)
CONSERVATIVE_IS_LARGER = {"t3a"}
LS_K, LS_ITERS, LAME_ITERS, LAME_TOL = 10, 50, 100, 1e-6
_GRAPH_CACHE: dict = {}


def _key(X):
    return hashlib.sha1(np.ascontiguousarray(X[:: max(1, len(X) // 64)]).tobytes()).hexdigest() + str(X.shape)


def _knn_idx(A, B, k, exclude_self=False, chunk=1024):
    """Indices of the k nearest rows of B (cosine, rows normalised) for each row of A."""
    B32 = B.astype(np.float32)
    out = np.empty((len(A), k), dtype=np.int64)
    for i in range(0, len(A), chunk):
        sim = A[i:i + chunk].astype(np.float32) @ B32.T
        if exclude_self:
            r = np.arange(i, min(i + chunk, len(A)))
            sim[r - i, r] = -np.inf
        out[i:i + chunk] = np.argpartition(-sim, k, axis=1)[:, :k]
    return out


def _bank_graph(Bc, k):
    """Symmetrised binary kNN affinity on the bank (no self loops), cached per (bank, k)."""
    key = (_key(Bc), k)
    if key not in _GRAPH_CACHE:
        n = len(Bc)
        idx = _knn_idx(Bc, Bc, k, exclude_self=True)
        W = sparse.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
        W = W.maximum(W.T)
        _GRAPH_CACHE[key] = W.tocsr()
    return _GRAPH_CACHE[key]


def _base(Q, O, bank, base):
    """Centred inputs and the base posteriors of queries and bank."""
    Qc, Oc, Bc = C._centre(Q, O, bank)
    if base == "cis":
        pq, pb = np.exp(_cis_logpost(Qc, Oc, Bc)), np.exp(_cis_logpost(Bc, Oc, Bc))
    else:  # raw cosine softmax on the original (uncentred) embeddings
        S, B = Q @ O.T, bank @ O.T
        beta = C.scale_free_beta(B, C.IS_C)
        pq, pb = softmax(beta * S, axis=1), softmax(beta * B, axis=1)
    return Qc, Oc, Bc, pq, pb


def lame(Q, O, bank, k=5, base="cis"):
    Qc, Oc, Bc, pq, pb = _base(Q, O, bank, base)
    W = _bank_graph(Bc, k)
    logp = np.log(pb + 1e-300)
    Z = pb.copy()
    for _ in range(LAME_ITERS):
        Zn = softmax(logp + W @ Z, axis=1)
        done = np.abs(Zn - Z).max() < LAME_TOL
        Z = Zn
        if done:
            break
    idx = _knn_idx(Qc, Bc, k)
    return _lsm(np.log(pq + 1e-300) + Z[idx].sum(axis=1))


def label_spreading(Q, O, bank, alpha=0.5, base="cis"):
    Qc, Oc, Bc, pq, pb = _base(Q, O, bank, base)
    W = _bank_graph(Bc, LS_K)
    d = np.asarray(W.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(np.clip(d, 1e-12, None))
    S = sparse.diags(dinv) @ W @ sparse.diags(dinv)
    F = pb.copy()
    for _ in range(LS_ITERS):
        F = alpha * (S @ F) + (1 - alpha) * pb
    idx = _knn_idx(Qc, Bc, LS_K)
    return np.log((1 - alpha) * pq + alpha * F[idx].mean(axis=1) + 1e-300)


def t3a(Q, O, bank, M=-1, base="cis"):
    Qc, Oc, Bc, pq, pb = _base(Q, O, bank, base)
    K = Oc.shape[0]
    lab = pb.argmax(axis=1)
    ent = -(pb * np.log(pb + 1e-300)).sum(axis=1)
    P = np.empty_like(Oc)
    for j in range(K):
        members = np.flatnonzero(lab == j)
        if M > 0 and len(members) > M:
            members = members[np.argsort(ent[members], kind="stable")[:M]]
        sup = np.vstack([Oc[j:j + 1], Bc[members]])
        P[j] = sup.mean(axis=0)
    return Qc @ C._norm(P).T


FUNCS = {"lame": lame, "label_spreading": label_spreading, "t3a": t3a}


def with_value(name, value, base="cis"):
    hp = GRIDS[name][0]
    f = FUNCS[name]
    return lambda Q, O, bank, f=f, hp=hp, value=value, base=base: f(Q, O, bank, **{hp: value, "base": base})


def register(selection: dict):
    """selection: {"cis": {name: value}, "raw": {name: value}}; adds 'x5_<name>' (cIS base) and
    'x5_<name>_rawbase' to corrections.CORRECTIONS."""
    names = []
    for base, suffix in [("cis", ""), ("raw", "_rawbase")]:
        for name, value in selection[base].items():
            C.CORRECTIONS["x5_" + name + suffix] = with_value(name, value, base)
            names.append("x5_" + name + suffix)
    return names
