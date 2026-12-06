"""EXPLORATORY hierarchical / adaptive hub corrections (not part of prereg-v1).

See DESIGN.md. Imports the frozen harness read-only; every function has the harness
signature f(Q, O, bank) -> (n_q, K) scores, except that groupings are passed in.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, log_softmax, softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hubharness import corrections as C  # noqa: E402

_norm = C._norm


# ------------------------------------------------------------------ flat cIS pieces
def cis_parts(Q, O, bank, c=C.CIS_C):
    Qc, Oc, Bc = C._centre(Q, O, bank)
    S, B = Qc @ Oc.T, Bc @ Oc.T
    beta = C.scale_free_beta(B, c)
    bias = -logsumexp(beta * B, axis=0)
    return dict(Qc=Qc, Oc=Oc, Bc=Bc, S=S, B=B, beta=beta, Lq=beta * S + bias, Lb=beta * B + bias)


# ------------------------------------------------------------------ groupings (label-free)
def n_groups(K, m):
    return int(min(K - 1, max(2, round(m * np.sqrt(K)))))


def group_optkm(Q, O, bank, G, seed=0):
    from sklearn.cluster import KMeans
    _, Oc, _ = C._centre(Q[:1], O, bank)
    return KMeans(n_clusters=G, n_init=10, random_state=seed).fit_predict(Oc)


def group_bankconf(Q, O, bank, G, top=5, seed=0):
    """Spectral clustering of the option co-occurrence graph: edge j-k = number of bank
    queries whose cIS top-`top` list contains both j and k."""
    from sklearn.cluster import SpectralClustering
    Lb = cis_parts(Q[:1], O, bank)["Lb"]
    K = Lb.shape[1]
    t = min(top, K)
    M = np.zeros_like(Lb, dtype=np.float64)
    np.put_along_axis(M, np.argsort(-Lb, axis=1)[:, :t], 1.0, axis=1)
    A = M.T @ M
    np.fill_diagonal(A, 0.0)
    A = A / max(A.max(), 1e-12) + 1e-3          # keep the graph connected
    return SpectralClustering(n_clusters=G, affinity="precomputed", random_state=seed,
                              assign_labels="kmeans", n_init=10).fit_predict(A)


def relabel(groups):
    _, inv = np.unique(groups, return_inverse=True)
    return inv


# ------------------------------------------------------------------ Idea 1: hierarchical cIS
def hcis(Q, O, bank, groups, lam=0.5, local_beta=True, local_bank=True, hard=False, c=C.CIS_C):
    """log p(j|q) = log p(g(j)|q) + log p_loc(j|q,g(j)).

    Router p(g|q): flat cIS posterior summed within groups (soft) or its argmax (hard).
    Local model inside group g: optional local centring (lam), local temperature
    beta_g = c / sigma_g, and an IS normaliser over bank queries weighted by p(g|q').
    With lam=0, local_beta=False, local_bank=False and soft routing this equals cIS's argmax."""
    groups = relabel(np.asarray(groups))
    G = groups.max() + 1
    P = cis_parts(Q, O, bank, c)
    Qc, Oc, Bc, beta = P["Qc"], P["Oc"], P["Bc"], P["beta"]

    def route(L):
        p = softmax(L, axis=1)
        R = np.stack([p[:, groups == g].sum(1) for g in range(G)], axis=1)
        if hard:
            R = np.eye(G)[R.argmax(1)]
        return R

    Rq, Rb = route(P["Lq"]), route(P["Lb"])
    out = np.empty_like(P["S"])
    for g in range(G):
        idx = groups == g
        w = Rb[:, g]
        if w.sum() < 1e-9:                      # no bank query routed here: fall back to uniform weights
            w = np.ones_like(w)
        if lam > 0:
            muQ = (w[:, None] * Bc).sum(0) / w.sum()
            muO = Oc[idx].mean(0)
            qg, bg, og = _norm(Qc - lam * muQ), _norm(Bc - lam * muQ), _norm(Oc[idx] - lam * muO)
        else:
            qg, bg, og = Qc, Bc, Oc[idx]
        Sg, Bg = qg @ og.T, bg @ og.T
        if local_beta:
            ww = np.repeat(w[:, None], Bg.shape[1], axis=1)
            mu = (ww * Bg).sum() / ww.sum()
            sd = np.sqrt((ww * (Bg - mu) ** 2).sum() / ww.sum())
            beta_g = c / max(sd, 1e-6)
        else:
            beta_g = beta
        if local_bank:
            bias = -logsumexp(beta_g * Bg + np.log(np.clip(w, 1e-300, None))[:, None], axis=0)
        else:
            bias = -logsumexp(beta_g * Bg, axis=0)
        loc = log_softmax(beta_g * Sg + bias, axis=1)
        out[:, idx] = np.log(np.clip(Rq[:, [g]], 1e-300, None)) + loc
    return out


# ------------------------------------------------------------------ Idea 2: per-option adaptive temperature
def mp_z(Q, O, bank):
    """Option-side Gaussian mutual proximity on centred scores: (s - mu_j) / sd_j over the bank."""
    P = cis_parts(Q, O, bank)
    B = P["B"]
    return (P["S"] - B.mean(0, keepdims=True)) / np.clip(B.std(0, keepdims=True), 1e-6, None)


def cis_optbeta(Q, O, bank, c=C.CIS_C):
    """Centring + IS with a per-option temperature beta_j = c / sd_j (std of option j's bank column)."""
    P = cis_parts(Q, O, bank)
    B = P["B"]
    bj = c / np.clip(B.std(0, keepdims=True), 1e-6, None)
    return bj * P["S"] - logsumexp(bj * B, axis=0, keepdims=True)


# ------------------------------------------------------------------ Sinkhorn without the batch
def sinkhorn_inductive(Q, O, bank, c=C.SINKHORN_C, iters=C.SINKHORN_ITERS):
    """Balanced OT fitted on the BANK ONLY; its column (option) scalings are then applied to each
    query on its own. This is the limit of the frozen Sinkhorn when one query is decided at a time,
    so the decided queries never shape the marginals (not transductive)."""
    B = bank @ O.T
    beta = C.scale_free_beta(B, c)
    L = beta * B
    n, K = L.shape
    u, v = np.zeros(n), np.zeros(K)
    for _ in range(iters):
        u = -np.log(n) - logsumexp(L + v[None, :], axis=1)
        v = -np.log(K) - logsumexp(L + u[:, None], axis=0)
    return log_softmax(beta * (Q @ O.T) + v[None, :], axis=1)


# ------------------------------------------------------------------ Idea 3: mixture
def mix_cis_ot(Q, O, bank):
    """Mean of the cIS and Sinkhorn log-posteriors (transductive through Sinkhorn)."""
    return 0.5 * log_softmax(C.centring_inverted_softmax(Q, O, bank), axis=1) + 0.5 * C.sinkhorn(Q, O, bank)
