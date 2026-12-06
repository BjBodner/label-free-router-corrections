"""Training-free hubness corrections for K-way option selection.

Every correction maps (Q, O, B) to an (n, K) score matrix, where
  Q: (n, d) query embeddings (L2-normalised),
  O: (K, d) option embeddings (L2-normalised),
  B: (m, d) unlabelled bank of past queries (L2-normalised), never test queries.
The pick is argmax over axis 1. Scores are only comparable within one correction
(OOS AUROC uses the row max, which is rank-based, so the scale does not matter).

Everything an option needs from the bank is precomputed from B alone, so each
correction is non-transductive: a new query can be scored without other test queries.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, log_softmax

Array = np.ndarray


def l2n(X: Array) -> Array:
    return X / np.clip(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12, None)


def raw(Q, O, B, **_):
    return Q @ O.T


def centring(Q, O, B, **_):
    """Subtract the bank mean from queries and the option mean from options, renormalise."""
    mu_q = B.mean(0)
    mu_o = O.mean(0)
    return l2n(Q - mu_q) @ l2n(O - mu_o).T


def whitening(Q, O, B, shrink: float = 0.1, **_):
    """ZCA whitening fitted on the bank (with shrinkage toward identity), applied to both sides."""
    mu = B.mean(0)
    C = np.cov(B - mu, rowvar=False)
    C = (1 - shrink) * C + shrink * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    w, V = np.linalg.eigh(C)
    W = V @ np.diag(1.0 / np.sqrt(np.clip(w, 1e-8, None))) @ V.T
    return l2n((Q - mu) @ W) @ l2n((O - mu) @ W).T


def option_prior(Q, O, B, beta: float = 20.0, **_):
    """PMI-like: log p(o|q) minus the option's mean log-probability over the bank."""
    lp_q = log_softmax(beta * (Q @ O.T), axis=1)
    lp_b = log_softmax(beta * (B @ O.T), axis=1)
    return lp_q - lp_b.mean(0, keepdims=True)


def _topk_mean(S: Array, k: int, axis: int) -> Array:
    k = max(1, min(k, S.shape[axis]))
    part = -np.partition(-S, k - 1, axis=axis)
    return np.take(part, np.arange(k), axis=axis).mean(axis)


def csls(Q, O, B, k: int = 10, **_):
    """Conneau et al. 2018: 2 cos - r_O(q) - r_B(o).

    r_B(o) = mean cos of option o with its k nearest bank queries.
    r_O(q) = mean cos of query q with its k nearest options (does not change the
    argmax but does change the row max, so it matters for OOS AUROC).
    """
    S = Q @ O.T
    r_b = _topk_mean(B @ O.T, k, axis=0)          # (K,)
    r_o = _topk_mean(S, min(k, O.shape[0]), axis=1)  # (n,)
    return 2 * S - r_o[:, None] - r_b[None, :]


def inverted_softmax(Q, O, B, beta: float = 20.0, **_):
    """Smith et al. 2017 / querybank normalisation (Bogolin et al. 2022), log domain.

    log [ exp(beta s_qo) / sum_b exp(beta s_bo) ].
    """
    S = Q @ O.T
    log_den = logsumexp(beta * (B @ O.T), axis=0)   # (K,)
    return beta * S - log_den[None, :]


def centring_inverted_softmax(Q, O, B, beta: float = 20.0, **_):
    mu_q, mu_o = B.mean(0), O.mean(0)
    return inverted_softmax(l2n(Q - mu_q), l2n(O - mu_o), l2n(B - mu_q), beta=beta)


def nnn(Q, O, B, k: int = 16, alpha: float = 0.75, **_):
    """Nearest Neighbor Normalization (Chowdhury et al., arXiv 2410.24114, Eq. 1-2).

    s(q,o) - alpha * mean of the top-k s(b,o) over bank queries b. Bias is per option.
    """
    bias = alpha * _topk_mean(B @ O.T, k, axis=0)
    return Q @ O.T - bias[None, :]


def _sinkhorn_target_potential(S: Array, tau: float, iters: int, col_mass: Array | None = None) -> Array:
    """Log-domain Sinkhorn on a (m, n) similarity matrix with uniform row marginals.

    Returns tau * log(beta) for each column (the target-side potential).
    """
    m, n = S.shape
    logK = S / tau
    log_a = np.full(m, -np.log(m))
    log_b = np.log(col_mass) if col_mass is not None else np.full(n, -np.log(n))
    log_beta = np.zeros(n)
    for _ in range(iters):
        log_alpha = log_a - logsumexp(logK + log_beta[None, :], axis=1)
        log_beta = log_b - logsumexp(logK + log_alpha[:, None], axis=0)
    return tau * log_beta


def sinkhorn(Q, O, B, tau: float = 0.05, iters: int = 50, **_):
    """Balanced optimal transport, query-agnostic (SN in Pan et al., arXiv 2508.02538, Sec. 3.3).

    Sinkhorn is run on bank x options with uniform marginals, so each option is
    expected to receive an equal share of the bank. Rank by s(q,o) + tau*log(beta_o).
    """
    h_t = _sinkhorn_target_potential(B @ O.T, tau, iters)
    return Q @ O.T + h_t[None, :]


def dbsn(Q, O, B, T_bank: Array | None = None, tau: float = 0.05, iters: int = 50, **_):
    """Dual Bank Sinkhorn Normalization (Pan et al., arXiv 2508.02538, Alg. A2), query-agnostic.

    The target bank T_bank (extra gallery-side embeddings, e.g. options from other
    datasets) is concatenated with the options before Sinkhorn on the query bank.
    With T_bank=None this reduces to `sinkhorn`. Column marginals are uniform over the
    concatenated targets: the paper text read so far does not pin this down, so check
    against github.com/ppanzx/DBSN before pre-registering.
    """
    if T_bank is None or len(T_bank) == 0:
        return sinkhorn(Q, O, B, tau=tau, iters=iters)
    G = np.vstack([O, T_bank])
    h = _sinkhorn_target_potential(B @ G.T, tau, iters)
    return Q @ O.T + h[None, : O.shape[0]]


def frozen(Q, O, B, path: str, **_):
    """A frozen discovery winner (discovery/frozen/h10_<sha>.py), used only after its
    amendment is committed. The file is loaded as-is; its sha256 is in the amendment."""
    from pathlib import Path
    ns: dict = {}
    src = (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
    exec(compile(src, path, "exec"), ns)  # noqa: S102 - frozen, hashed, reviewed file
    return np.asarray(ns["score"](Q, O, B), dtype=np.float64)


REGISTRY = {
    "frozen": frozen,
    "raw": raw,
    "centring": centring,
    "whitening": whitening,
    "option_prior": option_prior,
    "csls": csls,
    "inverted_softmax": inverted_softmax,
    "centring_inverted_softmax": centring_inverted_softmax,
    "nnn": nnn,
    "sinkhorn": sinkhorn,
    "dbsn": dbsn,
}


def apply(name: str, Q, O, B, **params) -> Array:
    fn = REGISTRY[params.pop("fn", name)]
    return fn(Q, O, B, **params)


# ---------------------------------------------------------------------------
# Arm B: corrections that need only a per-option probability matrix (no vectors).
# P_q: (n, K) probabilities for the queries; P_b: (m, K) for the bank.
# ---------------------------------------------------------------------------

def _logp(P):
    return np.log(np.clip(P, 1e-12, None))


def probs_option_prior(P_q, P_b, **_):
    return _logp(P_q) - _logp(P_b).mean(0, keepdims=True)


def probs_csls(P_q, P_b, k: int = 10, **_):
    S, Sb = _logp(P_q), _logp(P_b)
    return 2 * S - _topk_mean(S, min(k, S.shape[1]), 1)[:, None] - _topk_mean(Sb, k, 0)[None, :]


def probs_inverted_softmax(P_q, P_b, **_):
    return _logp(P_q) - logsumexp(_logp(P_b), axis=0)[None, :]


def probs_sinkhorn(P_q, P_b, iters: int = 50, **_):
    h = _sinkhorn_target_potential(_logp(P_b), 1.0, iters)
    return _logp(P_q) + h[None, :]


def probs_em_prior(P_q, P_b, iters: int = 100, **_):
    """Saerens et al. 2002: EM re-estimation of the class prior from the unlabelled bank."""
    K = P_b.shape[1]
    train_prior = np.full(K, 1.0 / K)
    prior = train_prior.copy()
    for _ in range(iters):
        W = P_b * (prior / train_prior)[None, :]
        W /= W.sum(1, keepdims=True)
        prior = W.mean(0)
    return _logp(P_q) + np.log(prior / train_prior)[None, :]


PROBS_REGISTRY = {
    "raw": lambda P_q, P_b, **_: _logp(P_q),
    "option_prior": probs_option_prior,
    "csls": probs_csls,
    "inverted_softmax": probs_inverted_softmax,
    "sinkhorn": probs_sinkhorn,
    "em_prior": probs_em_prior,
}
