"""Training-free hubness corrections.

Every correction sees only:
  Q     (n_q, d)  L2-normalised query embeddings to be decided
  O     (K, d)    L2-normalised option embeddings for the current option set
  bank  (n_b, d)  L2-normalised embeddings of UNLABELLED past queries (never test)

and returns a score matrix (n_q, K); the decision is argmax over K.
Hyperparameters are fixed in PREREGISTRATION.md and must not be tuned per dataset.

Score-only variants (`*_from_scores`) take raw score matrices S (n_q, K) and
B (n_b, K) so the same code serves Arm B (closed decision models that return
per-option probabilities only).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

# --- defaults (see PREREGISTRATION.md, section 4). Temperatures are SCALE-FREE:
# beta = c / sigma_bank, where sigma_bank is the std of the bank x option score matrix
# for the current option set. Raw cosine spreads differ several-fold across encoders,
# so a fixed beta is not comparable between them. c and the whitening ridge are chosen
# once on the CLINC150 *validation* split (scripts/select_hparams.py) and then frozen.
CSLS_K = 10            # Conneau et al. 2018
IS_C = 1.0             # FROZEN (val-selected) inverted softmax / querybank normalisation (Smith et al. 2017; Bogolin et al. 2022)
CIS_C = 0.75           # FROZEN (val-selected) centring + inverted softmax
SINKHORN_C = 1.5       # FROZEN (val-selected; grid edge) balanced optimal transport
SINKHORN_ITERS = 100
WHITEN_EPS = 100.0     # FROZEN (val-selected; grid edge) ridge added to the bank covariance, as a multiple of its mean eigenvalue


def _norm(X: np.ndarray) -> np.ndarray:
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------- score-only
def raw_from_scores(S, B):
    return S


def prior_from_scores(S, B):
    """Option prior (PMI-like): subtract each option's mean score over the bank.

    For log-probabilities this is log p(j|q) - mean_bank log p(j|q'); for cosine
    it is s_qj - mean_bank s_q'j (the per-query softmax normaliser is constant in j).
    """
    return S - B.mean(axis=0, keepdims=True)


def csls_from_scores(S, B, k: int = CSLS_K):
    """CSLS (Conneau et al. 2018): 2 s_qj - r(q) - r(o_j), where r(o_j) is the mean of
    option j's top-k bank scores and r(q) the mean of query q's top-k option scores.
    r(q) does not change the argmax but does change the confidence used for OOS AUROC."""
    kb = min(k, B.shape[0])
    r_o = (-np.sort(-B, axis=0)[:kb]).mean(axis=0, keepdims=True)
    kq = min(k, S.shape[1])
    r_q = (-np.sort(-S, axis=1)[:, :kq]).mean(axis=1, keepdims=True)
    return 2 * S - r_q - r_o


def scale_free_beta(B, c: float) -> float:
    return float(c / max(B.std(), 1e-6))


def inverted_softmax_from_scores(S, B, c: float = IS_C, beta: float | None = None):
    """Inverted softmax / querybank normalisation: normalise each option's column
    over the bank, p(j|q) = exp(b s_qj) / sum_{q' in bank} exp(b s_q'j).
    beta = c / std(B) unless given explicitly. Returned as log-scores."""
    beta = scale_free_beta(B, c) if beta is None else beta
    return beta * S - logsumexp(beta * B, axis=0, keepdims=True)


def sinkhorn_from_scores(S, B, c: float = SINKHORN_C, beta: float | None = None,
                         iters: int = SINKHORN_ITERS):
    """Balanced optimal transport over a batch = bank + the queries being decided.
    Uniform marginals over options (each option expected to receive an equal share).
    Returns the row-conditional log p(j|q) = log P_qj - log sum_j P_qj for the decided queries.
    (Raw plan rows sum to 1/n, so their level would depend on the batch size n.)
    Transductive: the decision for one query depends on the other queries in the batch."""
    n_q = S.shape[0]
    beta = scale_free_beta(B, c) if beta is None else beta
    L = beta * np.vstack([S, B])            # (n_q + n_b, K)
    n, K = L.shape
    # Fast path: the same iterations in the exp domain (matrix-vector products), with the
    # kernel shifted by its max. Used when the kernel and scalings stay well inside float64;
    # otherwise fall back to the log-domain loop below. Both give the same plan up to rounding.
    E = np.exp(L - L.max())
    if E.min() > 1e-280:
        r, cm = np.full(n, 1.0 / n), np.full(K, 1.0 / K)
        a, b = np.ones(n), np.ones(K)
        ok = True
        for _ in range(iters):
            a = r / (E @ b)
            b = cm / (E.T @ a)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                ok = False
                break
        if ok:
            P = np.log(E[:n_q]) + np.log(a[:n_q])[:, None] + np.log(b)[None, :]
            return P - logsumexp(P, axis=1, keepdims=True)
    log_r = -np.log(n) * np.ones(n)
    log_c = -np.log(K) * np.ones(K)
    u = np.zeros(n)
    v = np.zeros(K)
    for _ in range(iters):
        u = log_r - logsumexp(L + v[None, :], axis=1)
        v = log_c - logsumexp(L + u[:, None], axis=0)
    P = (L + u[:, None] + v[None, :])[:n_q]
    return P - logsumexp(P, axis=1, keepdims=True)


# ---------------------------------------------------------------- embedding-level
def _scores(Q, O):
    return Q @ O.T


def raw(Q, O, bank):
    return _scores(Q, O)


def _centre(Q, O, bank):
    """Modality-wise centring: queries (and the bank) on the bank mean, options on the
    mean of the current option set; then re-normalise. This is the pilot's definition
    (Phase 0 reproduced its row exactly: 74.1 / 70 / 25.7 / 9.2 / 0.921)."""
    mu_q = bank.mean(axis=0, keepdims=True)
    mu_o = O.mean(axis=0, keepdims=True)
    return _norm(Q - mu_q), _norm(O - mu_o), _norm(bank - mu_q)


def centring(Q, O, bank):
    Qc, Oc, _ = _centre(Q, O, bank)
    return _scores(Qc, Oc)


def centring_bank_mean(Q, O, bank):
    """Ablation: centre BOTH sides on the bank mean."""
    mu = bank.mean(axis=0, keepdims=True)
    return _scores(_norm(Q - mu), _norm(O - mu))


_EIG_CACHE: dict = {}


def _bank_eig(bank):
    """Mean and covariance eigendecomposition of the bank, memoised per bank array
    (the bank does not change across option subsets, so this runs once per cell)."""
    import hashlib
    step = max(1, len(bank) // 256)   # content fingerprint (id() can be reused after GC)
    key = (bank.shape, hashlib.blake2b(np.ascontiguousarray(bank[::step]).tobytes(), digest_size=16).hexdigest(),
           float(bank.sum()))
    if key not in _EIG_CACHE:
        if len(_EIG_CACHE) > 8:
            _EIG_CACHE.clear()
        mu = bank.mean(axis=0, keepdims=True)
        Xc = bank - mu
        w, V = np.linalg.eigh(Xc.T @ Xc / max(len(Xc) - 1, 1))
        _EIG_CACHE[key] = (mu, np.clip(w, 0, None), V)
    return _EIG_CACHE[key]


def whitening(Q, O, bank, eps: float = WHITEN_EPS):
    """ZCA-whiten with the bank's mean and covariance (ridge eps x mean eigenvalue),
    re-normalise, then cosine."""
    mu, w, V = _bank_eig(bank)
    w = w + eps * w.mean()
    W = (V / np.sqrt(w)) @ V.T
    return _scores(_norm((Q - mu) @ W), _norm((O - mu) @ W))


def option_prior(Q, O, bank):
    return prior_from_scores(_scores(Q, O), _scores(bank, O))


def csls(Q, O, bank, k: int = CSLS_K):
    return csls_from_scores(_scores(Q, O), _scores(bank, O), k)


def inverted_softmax(Q, O, bank, c: float = IS_C, beta: float | None = None):
    return inverted_softmax_from_scores(_scores(Q, O), _scores(bank, O), c, beta)


def sinkhorn(Q, O, bank, c: float = SINKHORN_C, beta: float | None = None):
    return sinkhorn_from_scores(_scores(Q, O), _scores(bank, O), c, beta)


def centring_inverted_softmax(Q, O, bank, c: float = CIS_C, beta: float | None = None):
    """Modality-wise centring (as in `centring`), then inverted softmax; sigma is taken
    from the centred bank scores, so the scale-free c applies."""
    Qc, Oc, Bc = _centre(Q, O, bank)
    return inverted_softmax_from_scores(_scores(Qc, Oc), _scores(Bc, Oc), c, beta)


def pilot_inverted_softmax(Q, O, bank):
    """The pilot's setting (fixed beta = 20 on raw cosine); kept for the Phase 0 gate only."""
    return inverted_softmax(Q, O, bank, beta=20.0)


CORRECTIONS = {
    "raw": raw,
    "centring": centring,
    "whitening": whitening,
    "option_prior": option_prior,
    "csls": csls,
    "inverted_softmax": inverted_softmax,
    "sinkhorn": sinkhorn,
    "centring_inverted_softmax": centring_inverted_softmax,
    # ablation / gate-only variants (not in the Phase 1 grid)
    "centring_bank_mean": centring_bank_mean,
    "pilot_inverted_softmax": pilot_inverted_softmax,
}

SCORE_ONLY = {
    "raw": raw_from_scores,
    "option_prior": prior_from_scores,
    "csls": csls_from_scores,
    "inverted_softmax": inverted_softmax_from_scores,
    "sinkhorn": sinkhorn_from_scores,
}
