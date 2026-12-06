"""Phase 3: online (exponential-moving-average) corrections and query streams.

An online correction keeps running bank statistics and updates them with each query
AFTER deciding it (the query is unlabelled past traffic from then on). State is
warm-started from the static bank. Effective window W: decay alpha = 1 / W.

  option_prior              m_j   <- (1-a) m_j + a s_qj                 score s_qj - m_j
  inverted_softmax          L_j   <- logaddexp(log(1-a) + L_j, log a + b s_qj)
                                                                       score b s_qj - L_j
  centring                  mu_q  <- (1-a) mu_q + a q                   score cos(q - mu_q, o - mu_o)
  centring_inverted_softmax mu_q and L_j on the centred scores

beta (b) is fixed from the static bank exactly as in the static correction (scale-free c).
Static inverted softmax uses logsumexp over the bank; the online state uses log-mean-exp,
which differs by the constant log(n_bank) and gives the same argmax.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from . import corrections as C

EMA_WINDOW = 1000          # FROZEN with the pre-registration
STREAM_LEN = 8000          # queries per stream (sampled with replacement from the eval queries)
N_SEGMENTS = 4             # drift stream: 4 segments, each over-weighting one quarter of the options
DRIFT_WEIGHT = 5.0         # weight of the segment's own option group (others 1): 62.5% share vs 25%
ONLINE = ("option_prior", "inverted_softmax", "centring", "centring_inverted_softmax")


def make_stream(gold: np.ndarray, K: int, kind: str, seed: int):
    """Indices into the eval queries. kind='stationary': uniform with replacement.
    kind='drift': N_SEGMENTS consecutive segments; in segment j, queries whose gold option
    is in group j (a seeded random quarter of the options) have weight DRIFT_WEIGHT."""
    rng = np.random.default_rng(seed)
    n = len(gold)
    if kind == "stationary":
        return rng.integers(0, n, STREAM_LEN), np.zeros(STREAM_LEN, int)
    group = np.empty(K, int)
    group[rng.permutation(K)] = np.arange(K) % N_SEGMENTS
    seg_len = STREAM_LEN // N_SEGMENTS
    idx, seg = [], []
    for j in range(N_SEGMENTS):
        w = np.where(group[gold] == j, DRIFT_WEIGHT, 1.0)
        idx.append(rng.choice(n, seg_len, replace=True, p=w / w.sum()))
        seg.append(np.full(seg_len, j))
    return np.concatenate(idx), np.concatenate(seg)


def online_predict(Q, O, bank, method: str, window: int = EMA_WINDOW):
    """Decide each row of Q in order, updating the state after each decision."""
    a = 1.0 / window
    la, l1a = np.log(a), np.log1p(-a)
    if method == "option_prior":
        m = (bank @ O.T).mean(0)
        pred = np.empty(len(Q), int)
        for t, q in enumerate(Q):
            s = O @ q
            pred[t] = int(np.argmax(s - m))
            m = (1 - a) * m + a * s
        return pred
    if method == "inverted_softmax":
        B = bank @ O.T
        b = C.scale_free_beta(B, C.IS_C)
        L = logsumexp(b * B, axis=0) - np.log(len(B))
        pred = np.empty(len(Q), int)
        for t, q in enumerate(Q):
            s = b * (O @ q)
            pred[t] = int(np.argmax(s - L))
            L = np.logaddexp(l1a + L, la + s)
        return pred
    if method in ("centring", "centring_inverted_softmax"):
        mu = bank.mean(0)
        Oc = C._norm(O - O.mean(0, keepdims=True))
        if method == "centring_inverted_softmax":
            Bc = C._norm(bank - mu) @ Oc.T
            b = C.scale_free_beta(Bc, C.CIS_C)
            L = logsumexp(b * Bc, axis=0) - np.log(len(Bc))
        pred = np.empty(len(Q), int)
        for t, q in enumerate(Q):
            qc = q - mu
            s = Oc @ (qc / max(np.linalg.norm(qc), 1e-12))
            if method == "centring":
                pred[t] = int(np.argmax(s))
            else:
                pred[t] = int(np.argmax(b * s - L))
                L = np.logaddexp(l1a + L, la + b * s)
            mu = (1 - a) * mu + a * q
        return pred
    raise KeyError(method)
