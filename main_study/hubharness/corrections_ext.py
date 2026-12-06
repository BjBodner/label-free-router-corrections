"""EXPLORATORY corrections (research_notes/extension/DESIGN.md). Not part of prereg-v1.

Same contract as hubharness/corrections.py: f(Q, O, bank) -> (n_q, K) scores, decision = argmax.
`register(selection)` adds them to corrections.CORRECTIONS at run time with the values chosen by
scripts/ext_select.py, so the frozen runner can score them without any frozen file being edited.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from hubharness import corrections as C

GRIDS = {
    "abtt": ("D", [1, 2, 5, 10, 20]),
    "csls_k": ("k", [10, 25, 50, 100]),
    "nicdm": ("k", [5, 10, 25, 50, 100]),
    "mutual_proximity": (None, [None]),
    "dual_softmax": ("c", [0.5, 0.75, 1.0, 1.5, 2.0]),
    "dis": ("t", [1.0, 1.5, 2.0, 3.0]),
    "softmax_prior": ("c", [0.5, 0.75, 1.0, 1.5, 2.0]),
    "ot_unbalanced": ("lam", [0.1, 0.3, 1.0, 3.0, 10.0]),
    "proto_refine": ("lam", [0.25, 0.5, 1.0, 2.0]),
    "knn_smooth": ("alpha", [0.1, 0.25, 0.5, 0.75]),
}
# tie-break: prefer the more conservative value (closest to "no change")
CONSERVATIVE_IS_LARGER = {"csls_k", "nicdm"}


def _lsm(X):
    return X - logsumexp(X, axis=1, keepdims=True)


def _cis_logpost(Qc, Oc, Bc, c=C.CIS_C):
    """Row log-posteriors of cIS for already-centred inputs (Qc may be the bank itself)."""
    return _lsm(C.inverted_softmax_from_scores(Qc @ Oc.T, Bc @ Oc.T, c))


def abtt(Q, O, bank, D=2):
    mu, w, V = C._bank_eig(bank)
    U = V[:, -D:]
    Qx = Q - mu
    Ox = O - O.mean(axis=0, keepdims=True)
    Qp = C._norm(Qx - (Qx @ U) @ U.T)
    Op = C._norm(Ox - (Ox @ U) @ U.T)
    return Qp @ Op.T


def csls_k(Q, O, bank, k=10):
    return C.csls(Q, O, bank, k=k)


def nicdm(Q, O, bank, k=10):
    S, B = Q @ O.T, bank @ O.T
    kb, kq = min(k, B.shape[0]), min(k, S.shape[1])
    mu_o = 1 - (-np.sort(-B, axis=0)[:kb]).mean(axis=0, keepdims=True)
    mu_q = 1 - (-np.sort(-S, axis=1)[:, :kq]).mean(axis=1, keepdims=True)
    return -(1 - S) / np.sqrt(np.clip(mu_q, 1e-6, None) * np.clip(mu_o, 1e-6, None))


def mutual_proximity(Q, O, bank, _=None):
    S, B = Q @ O.T, bank @ O.T
    Bs = np.sort(B, axis=0)
    col = np.empty_like(S)
    for j in range(S.shape[1]):
        col[:, j] = np.searchsorted(Bs[:, j], S[:, j], side="right") / Bs.shape[0]
    row = (S.argsort(axis=1).argsort(axis=1) + 1) / S.shape[1]
    return col * row + 1e-9 * S          # tiny tie-break by raw cosine


def dual_softmax(Q, O, bank, c=1.0):
    S, B = Q @ O.T, bank @ O.T
    beta = C.scale_free_beta(B, c)
    lse_bank = logsumexp(beta * B, axis=0, keepdims=True)
    log_prior = beta * S - np.logaddexp(lse_bank, beta * S)
    return S * np.exp(log_prior)


def dis(Q, O, bank, t=1.5):
    S, B = Q @ O.T, bank @ O.T
    K = S.shape[1]
    active = np.bincount(B.argmax(axis=1), minlength=K) >= t * B.shape[0] / K
    raw_lp = _lsm(C.scale_free_beta(B, C.IS_C) * S)
    is_lp = _lsm(C.inverted_softmax_from_scores(S, B, C.IS_C))
    use = active[S.argmax(axis=1)]
    return np.where(use[:, None], is_lp, raw_lp)


def softmax_prior(Q, O, bank, c=1.0):
    S, B = Q @ O.T, bank @ O.T
    beta = C.scale_free_beta(B, c)
    log_prior = logsumexp(_lsm(beta * B), axis=0, keepdims=True) - np.log(B.shape[0])
    return _lsm(beta * S) - log_prior


def ot_unbalanced(Q, O, bank, lam=1.0, c=C.SINKHORN_C, iters=C.SINKHORN_ITERS):
    """Inductive KL-relaxed OT: rows exact, column marginal relaxed with strength lam (entropic eps = 1
    after scaling by beta). Fitted on the bank only; the option potentials are applied to each query."""
    S, B = Q @ O.T, bank @ O.T
    beta = C.scale_free_beta(B, c)
    L = beta * B
    n, K = L.shape
    log_r, log_c, fac = -np.log(n), -np.log(K), lam / (lam + 1.0)
    u, v = np.zeros(n), np.zeros(K)
    for _ in range(iters):
        u = log_r - logsumexp(L + v[None, :], axis=1)
        v = fac * (log_c - logsumexp(L + u[:, None], axis=0))
    return _lsm(beta * S + v[None, :])


def proto_refine(Q, O, bank, lam=0.5):
    Qc, Oc, Bc = C._centre(Q, O, bank)
    P = np.exp(_cis_logpost(Bc, Oc, Bc))                      # (n_b, K) soft assignment of the bank
    M = C._norm((P.T @ Bc) / np.clip(P.sum(axis=0)[:, None], 1e-12, None))
    On = C._norm(Oc + lam * M)
    return C.inverted_softmax_from_scores(Qc @ On.T, Bc @ On.T, C.CIS_C)


def knn_smooth(Q, O, bank, alpha=0.25, k=10, chunk=1024):
    Qc, Oc, Bc = C._centre(Q, O, bank)
    pq = np.exp(_cis_logpost(Qc, Oc, Bc))
    pb = np.exp(_cis_logpost(Bc, Oc, Bc))
    nb = np.empty_like(pq)
    Bc32 = Bc.astype(np.float32)
    for i in range(0, len(Qc), chunk):
        sim = Qc[i:i + chunk].astype(np.float32) @ Bc32.T
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        nb[i:i + chunk] = pb[idx].mean(axis=1)
    return np.log((1 - alpha) * pq + alpha * nb + 1e-300)


FUNCS = {"abtt": abtt, "csls_k": csls_k, "nicdm": nicdm, "mutual_proximity": mutual_proximity,
         "dual_softmax": dual_softmax, "dis": dis, "softmax_prior": softmax_prior,
         "ot_unbalanced": ot_unbalanced, "proto_refine": proto_refine, "knn_smooth": knn_smooth}


def with_value(name, value):
    hp = GRIDS[name][0]
    f = FUNCS[name]
    return f if hp is None else (lambda Q, O, bank, f=f, hp=hp, value=value: f(Q, O, bank, **{hp: value}))


def register(selection: dict):
    """selection: {name: value}; adds 'x_<name>' entries to corrections.CORRECTIONS."""
    for name, value in selection.items():
        C.CORRECTIONS["x_" + name] = with_value(name, value)
    return ["x_" + n for n in selection]
