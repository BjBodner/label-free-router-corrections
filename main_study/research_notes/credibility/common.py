"""Shared helpers for E1-E4 (research_notes/credibility/DESIGN.md). EXPLORATORY."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hubharness import corrections as C          # noqa: E402

OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
FROZEN7 = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn", "centring_inverted_softmax"]
OUT = ROOT / "results" / "credibility"
SEED = 20261203


def acc(scores, gold):
    return float((np.asarray(scores).argmax(1) == gold).mean())


def is_prior(Q, O, bank, pi):
    """Inverted softmax with expected share pi_j instead of 1/K: add log(pi_j K) back."""
    return C.inverted_softmax(Q, O, bank) + np.log(pi * len(pi))[None, :]


def cis_prior(Q, O, bank, pi):
    return C.centring_inverted_softmax(Q, O, bank) + np.log(pi * len(pi))[None, :]


def sinkhorn_prior(Q, O, bank, pi, c=C.SINKHORN_C, iters=C.SINKHORN_ITERS):
    """Frozen Sinkhorn (log domain) with column marginal pi instead of uniform."""
    S, B = Q @ O.T, bank @ O.T
    beta = C.scale_free_beta(B, c)
    L = beta * np.vstack([S, B])
    n, K = L.shape
    log_r, log_c = -np.log(n) * np.ones(n), np.log(pi)
    u, v = np.zeros(n), np.zeros(K)
    for _ in range(iters):
        u = log_r - logsumexp(L + v[None, :], axis=1)
        v = log_c - logsumexp(L + u[:, None], axis=0)
    P = (L + u[:, None] + v[None, :])[: S.shape[0]]
    return P - logsumexp(P, axis=1, keepdims=True)


def self_check():
    rng = np.random.default_rng(0)
    norm = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
    Q, O, B = norm(rng.normal(size=(40, 16))), norm(rng.normal(size=(6, 16))), norm(rng.normal(size=(80, 16)))
    u = np.full(6, 1 / 6)
    assert np.allclose(sinkhorn_prior(Q, O, B, u), C.sinkhorn(Q, O, B), atol=1e-6)
    assert np.allclose(is_prior(Q, O, B, u), C.inverted_softmax(Q, O, B))
    assert np.allclose(cis_prior(Q, O, B, u), C.centring_inverted_softmax(Q, O, B))


if __name__ == "__main__":
    self_check()
    print("ok")
