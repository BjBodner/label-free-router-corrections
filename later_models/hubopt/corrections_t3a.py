"""EXPLORATORY: T3A (Iwasawa & Matsuo 2021) for decision models, in probability space (docs/t3a_decision_prereg.md).

Decision models return one probability per option and no vectors, so the template adjustment of the embedding version
(OneDrive/Papers/hubness/hubharness/corrections_x5.py::t3a) is carried over to the Hellinger embedding sqrt(p), the
same geometry kNN smoothing uses here (hubopt/corrections_ext.py::_knn):
  feature of a query   f(q) = sqrt(p(.|q))                      (unit norm, since p sums to 1)
  option j's template  e_j (one-hot; sqrt(e_j) = e_j)
  supports of j        bank queries whose base posterior picks j (all of them: M = all, the X5 selection, not re-tuned)
  prototype of j       normalise(e_j + sum of the supports' features)
  score                f(q) . prototype_j
Bases for the pseudo-labels, as for kNN smoothing: "is" (inverted softmax over the bank, standing in for cIS),
"raw" (the model's own probabilities) and "prior" (inverted softmax with the train-split prior).

    f(P_q, P_b, pi=None) -> (n_q, K) scores
"""
from __future__ import annotations

import numpy as np

from .corrections_ext import _is_logpost, _is_prior_logpost, _lp


def _t3a(P_q, P_b, base_b):
    K = P_b.shape[1]
    Fb = np.sqrt(np.clip(P_b, 0, None))
    lab = base_b.argmax(1)
    proto = np.eye(K)
    np.add.at(proto, lab, Fb)
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)
    return np.sqrt(np.clip(P_q, 0, None)) @ proto.T


def t3a_is(P_q, P_b, **_):
    return _t3a(P_q, P_b, _is_logpost(_lp(P_b), _lp(P_b)))


def t3a_raw(P_q, P_b, **_):
    return _t3a(P_q, P_b, P_b)


def t3a_prior(P_q, P_b, pi=None, **_):
    return _t3a(P_q, P_b, _is_prior_logpost(_lp(P_b), _lp(P_b), pi))


T3A_REGISTRY = {"t3a": t3a_is, "t3a_raw": t3a_raw}
T3A_PRIOR_REGISTRY = {"t3a+prior": t3a_prior}
