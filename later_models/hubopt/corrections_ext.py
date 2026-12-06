"""Arm B versions of the EXPLORATORY extension corrections (OneDrive/Papers/hubness/hubharness/corrections_ext.py,
research_notes/extension/DESIGN.md). Decision APIs return one probability per option and no vectors, so every method
here works on log-probability matrices only:

    f(P_q, P_b, pi=None) -> (n_q, K) scores; decision = argmax
    P_q: query probabilities (n_q, K); P_b: unlabelled bank probabilities (n_b, K); pi: train-split option frequencies

Hyper-parameters are the values the extension selected ONCE on CLINC150 validation with BGE encoders
(results/ext/selection.json, 2026-12-01). They are not re-tuned here. As in hubopt.corrections.PROBS_REGISTRY, scores
are log-probabilities with no extra temperature (beta = 1), so these are adaptations, not the frozen embedding code.

Not applicable without vectors: ABTT (principal directions of the embedding) and prototype refinement (moves option
vectors). Their Arm B entries are absent on purpose.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, ndtr

from . import corrections as C

SELECTED = {"csls_k": 100, "nicdm": 100, "dual_softmax": 1.0, "dis": 1.0, "softmax_prior": 1.5,
            "ot_unbalanced": 10.0, "knn_smooth": 0.5}
KNN_K = 10


def _lsm(X):
    return X - logsumexp(X, axis=1, keepdims=True)


def _lp(P):
    return C._logp(P)


def _is_logpost(lq, lb):
    """Inverted softmax (score-only, beta = 1) as a row log-posterior."""
    return _lsm(lq - logsumexp(lb, axis=0)[None, :])


def csls_k(P_q, P_b, k=SELECTED["csls_k"], **_):
    return C.probs_csls(P_q, P_b, k=k)


def nicdm(P_q, P_b, k=SELECTED["nicdm"], **_):
    """Local scaling with the probability as similarity: d = 1 - p, divided by sqrt(mu_q * mu_j)."""
    kb, kq = min(k, P_b.shape[0]), min(k, P_q.shape[1])
    mu_o = 1 - (-np.sort(-P_b, axis=0)[:kb]).mean(axis=0, keepdims=True)
    mu_q = 1 - (-np.sort(-P_q, axis=1)[:, :kq]).mean(axis=1, keepdims=True)
    return -(1 - P_q) / np.sqrt(np.clip(mu_q, 1e-6, None) * np.clip(mu_o, 1e-6, None))


def mutual_proximity(P_q, P_b, **_):
    """Empirical: CDF of s_qj within option j's bank column x its CDF within q's row (ranks; scale-free)."""
    S, B = _lp(P_q), _lp(P_b)
    Bs = np.sort(B, axis=0)
    col = np.empty_like(S)
    for j in range(S.shape[1]):
        col[:, j] = np.searchsorted(Bs[:, j], S[:, j], side="right") / Bs.shape[0]
    row = (S.argsort(axis=1).argsort(axis=1) + 1) / S.shape[1]
    return col * row + 1e-9 * S


def mutual_proximity_gauss(P_q, P_b, **_):
    """Gaussian MP (tried in the extension's earlier notes): Normal CDFs from the bank column and the query row."""
    S, B = _lp(P_q), _lp(P_b)
    col = ndtr((S - B.mean(0, keepdims=True)) / np.clip(B.std(0, keepdims=True), 1e-6, None))
    row = ndtr((S - S.mean(1, keepdims=True)) / np.clip(S.std(1, keepdims=True), 1e-6, None))
    return np.log(np.clip(col * row, 1e-300, None)) + 1e-9 * S


def dual_softmax(P_q, P_b, c=SELECTED["dual_softmax"], **_):
    """DSL in log form: row log-probability + log of the column softmax over (bank + q)."""
    S, B = c * _lp(P_q), c * _lp(P_b)
    log_col = S - np.logaddexp(logsumexp(B, axis=0, keepdims=True), S)
    return _lp(P_q) + log_col


def dis(P_q, P_b, t=SELECTED["dis"], **_):
    """QB-Norm dynamic IS: inverted softmax only where q's raw top-1 is an option the bank over-uses."""
    lq, lb = _lp(P_q), _lp(P_b)
    K = lq.shape[1]
    active = np.bincount(lb.argmax(axis=1), minlength=K) >= t * lb.shape[0] / K
    use = active[lq.argmax(axis=1)]
    return np.where(use[:, None], _is_logpost(lq, lb), _lsm(lq))


def softmax_prior(P_q, P_b, c=SELECTED["softmax_prior"], **_):
    """Batch calibration (bank version): log softmax(c S) - log mean_bank softmax(c B) (arithmetic-mean prior)."""
    S, B = c * _lp(P_q), c * _lp(P_b)
    log_prior = logsumexp(_lsm(B), axis=0, keepdims=True) - np.log(B.shape[0])
    return _lsm(S) - log_prior


def ot_unbalanced(P_q, P_b, lam=SELECTED["ot_unbalanced"], iters=50, **_):
    """Inductive KL-relaxed OT fitted on the bank; option potentials applied to each query."""
    L = _lp(P_b)
    n, K = L.shape
    log_r, log_c, fac = -np.log(n), -np.log(K), lam / (lam + 1.0)
    u, v = np.zeros(n), np.zeros(K)
    for _ in range(iters):
        u = log_r - logsumexp(L + v[None, :], axis=1)
        v = fac * (log_c - logsumexp(L + u[:, None], axis=0))
    return _lsm(_lp(P_q) + v[None, :])


def _knn(P_q, P_b, base_q, base_b, alpha, k=KNN_K):
    """Neighbours by Hellinger affinity (cosine of sqrt p) between probability vectors."""
    A = np.sqrt(np.clip(P_q, 0, None)) @ np.sqrt(np.clip(P_b, 0, None)).T
    idx = np.argpartition(-A, min(k, A.shape[1] - 1), axis=1)[:, :k]
    nb = base_b[idx].mean(axis=1)
    return np.log((1 - alpha) * base_q + alpha * nb + 1e-300)


def knn_smooth(P_q, P_b, alpha=SELECTED["knn_smooth"], **_):
    """ZLaP-style: (1 - a) p_IS(.|q) + a * mean p_IS over q's 10 nearest bank queries (IS stands in for cIS)."""
    lq, lb = _lp(P_q), _lp(P_b)
    return _knn(P_q, P_b, np.exp(_is_logpost(lq, lb)), np.exp(_is_logpost(lb, lb)), alpha)


def knn_smooth_raw(P_q, P_b, alpha=SELECTED["knn_smooth"], **_):
    """Same smoothing on the model's own probabilities (no IS), since IS hurts strong decision models."""
    return _knn(P_q, P_b, P_q / P_q.sum(1, keepdims=True), P_b / P_b.sum(1, keepdims=True), alpha)


def is_sinkhorn_mix(P_q, P_b, **_):
    """The cIS + Sinkhorn mixture from the extension's earlier notes: mean of the two row log-posteriors."""
    lq, lb = _lp(P_q), _lp(P_b)
    sk = _lsm(lq + C._sinkhorn_target_potential(lb, 1.0, 50)[None, :])
    return 0.5 * _is_logpost(lq, lb) + 0.5 * sk


def sinkhorn_prior(P_q, P_b, pi=None, **_):
    """Sinkhorn with each option's bank share set to its train-split frequency (iteration 10 diagnostic)."""
    lq, lb = _lp(P_q), _lp(P_b)
    return lq + C._sinkhorn_target_potential(lb, 1.0, 50, col_mass=pi)[None, :]


def inverted_softmax_prior(P_q, P_b, pi=None, **_):
    lq, lb = _lp(P_q), _lp(P_b)
    return lq - logsumexp(lb, axis=0)[None, :] + np.log(pi * lq.shape[1])[None, :]


EXT_REGISTRY = {
    "csls_k100": csls_k, "nicdm": nicdm, "mutual_proximity": mutual_proximity,
    "mutual_proximity_gauss": mutual_proximity_gauss, "dual_softmax": dual_softmax, "dis": dis,
    "softmax_prior": softmax_prior, "ot_unbalanced": ot_unbalanced, "knn_smooth": knn_smooth,
    "knn_smooth_raw": knn_smooth_raw, "is_sinkhorn_mix": is_sinkhorn_mix,
}


# ---- Prior-aware versions (2026-12-02, exploratory). Every correction that assumes equal traffic per option is made
# to expect each option's TRAIN-split frequency pi instead: bias-subtracting corrections get log(pi K) added back,
# transport corrections take pi as their column mass, DIS measures over-use against pi, EM is pulled towards pi.
# Not given a prior version: NICDM and mutual proximity (their scores are not log-probabilities).

def _lpk(pi, K):
    return np.log(pi * K)[None, :]


def raw_prior(P_q, P_b, pi=None, **_):
    """Control: the model's own log-probabilities reweighted by the train prior, no bank at all."""
    lq = _lp(P_q)
    return lq + _lpk(pi, lq.shape[1])


def option_prior_prior(P_q, P_b, pi=None, **_):
    return C.probs_option_prior(P_q, P_b) + _lpk(pi, P_q.shape[1])


def csls_prior(P_q, P_b, pi=None, **_):
    return C.probs_csls(P_q, P_b) + _lpk(pi, P_q.shape[1])


def softmax_prior_prior(P_q, P_b, pi=None, **_):
    return softmax_prior(P_q, P_b) + _lpk(pi, P_q.shape[1])


def dual_softmax_prior(P_q, P_b, pi=None, **_):
    return dual_softmax(P_q, P_b) + _lpk(pi, P_q.shape[1])


def _is_prior_logpost(lq, lb, pi):
    return _lsm(lq - logsumexp(lb, axis=0)[None, :] + _lpk(pi, lq.shape[1]))


def dis_prior(P_q, P_b, pi=None, t=SELECTED["dis"], **_):
    lq, lb = _lp(P_q), _lp(P_b)
    K = lq.shape[1]
    active = np.bincount(lb.argmax(axis=1), minlength=K) >= t * lb.shape[0] * pi
    use = active[lq.argmax(axis=1)]
    return np.where(use[:, None], _is_prior_logpost(lq, lb, pi), _lsm(lq))


def ot_unbalanced_prior(P_q, P_b, pi=None, lam=SELECTED["ot_unbalanced"], iters=50, **_):
    L = _lp(P_b)
    n, K = L.shape
    log_r, log_c, fac = -np.log(n), np.log(pi), lam / (lam + 1.0)
    u, v = np.zeros(n), np.zeros(K)
    for _ in range(iters):
        u = log_r - logsumexp(L + v[None, :], axis=1)
        v = fac * (log_c - logsumexp(L + u[:, None], axis=0))
    return _lsm(_lp(P_q) + v[None, :])


def knn_smooth_prior(P_q, P_b, pi=None, alpha=SELECTED["knn_smooth"], **_):
    lq, lb = _lp(P_q), _lp(P_b)
    return _knn(P_q, P_b, np.exp(_is_prior_logpost(lq, lb, pi)), np.exp(_is_prior_logpost(lb, lb, pi)), alpha)


def is_sinkhorn_mix_prior(P_q, P_b, pi=None, **_):
    lq, lb = _lp(P_q), _lp(P_b)
    sk = _lsm(lq + C._sinkhorn_target_potential(lb, 1.0, 50, col_mass=pi)[None, :])
    return 0.5 * _is_prior_logpost(lq, lb, pi) + 0.5 * sk


def em_prior_map(P_q, P_b, pi=None, iters=100, **_):
    """Saerens EM with a Dirichlet prior centred on pi (pseudo-counts n_bank * pi, i.e. equal weight to the bank and
    to the train prior; fixed, not tuned). Keeps EM from driving most options to zero mass with 2-5 bank queries each."""
    K, n = P_b.shape[1], P_b.shape[0]
    u = np.full(K, 1.0 / K)
    prior = pi.copy()
    for _ in range(iters):
        W = P_b * (prior / u)[None, :]
        W /= W.sum(1, keepdims=True)
        prior = (W.sum(0) + n * pi) / (2 * n)
    return _lp(P_q) + np.log(prior / u)[None, :]


PRIOR_REGISTRY = {
    "raw+prior": raw_prior, "option_prior+prior": option_prior_prior, "csls+prior": csls_prior,
    "inverted_softmax+prior": inverted_softmax_prior, "sinkhorn+prior": sinkhorn_prior,
    "em_prior+prior": em_prior_map, "softmax_prior+prior": softmax_prior_prior, "dual_softmax+prior": dual_softmax_prior,
    "dis+prior": dis_prior, "ot_unbalanced+prior": ot_unbalanced_prior, "knn_smooth+prior": knn_smooth_prior,
    "is_sinkhorn_mix+prior": is_sinkhorn_mix_prior,
}
# the uniform method each prior-aware version is paired with ("raw+prior" pairs with raw)
UNIFORM_OF = {k: (k.split("+")[0] if k != "raw+prior" else "raw") for k in PRIOR_REGISTRY}
NEEDS_PRIOR = set(PRIOR_REGISTRY)
