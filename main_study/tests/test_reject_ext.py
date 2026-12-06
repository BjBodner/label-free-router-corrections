"""Sanity checks for the D5 reject mechanisms (no embeddings needed)."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hubharness import corrections as C   # noqa: E402
from hubharness import reject_ext as R    # noqa: E402


def _data(seed=0, K=20, d=32):
    rng = np.random.default_rng(seed)
    O = C._norm(rng.normal(size=(K, d)))
    y = rng.integers(0, K, 400)
    Qin = C._norm(O[y] * 2 + rng.normal(size=(400, d)))
    oos_dir = C._norm(rng.normal(size=(1, d)))
    Qoos = C._norm(oos_dir * 2 + rng.normal(size=(100, d)))
    pool = C._norm(oos_dir * 2 + rng.normal(size=(60, d)))
    bank = C._norm(O[rng.integers(0, K, 800)] * 2 + rng.normal(size=(800, d)))
    return Qin, y, Qoos, pool, bank, O


def test_shapes_and_decoupling():
    Qin, y, Qoos, pool, bank, O = _data()
    Q = np.vstack([Qin, Qoos])
    r = C._norm(np.ones((1, O.shape[1])))[0]
    for name, m in R.MECHANISMS.items():
        pred, conf = m(C.raw, Q, O, bank, r_text=r, pool=pool)
        assert pred.shape == conf.shape == (len(Q),) and np.isfinite(conf).all(), name
    base = C.raw(Q, O, bank).argmax(1)
    for name in ("M3", "M4", "M5"):   # decoupled: the in-scope decision is the base argmax
        assert (R.MECHANISMS[name](C.raw, Q, O, bank, pool=pool)[0] == base).all()


def test_pool_score_detects_planted_oos():
    Qin, y, Qoos, pool, bank, O = _data(1)
    Q = np.vstack([Qin, Qoos])
    conf = R.m3(C.raw, Q, O, bank, pool=pool)[1]
    lab = np.r_[np.ones(len(Qin)), np.zeros(len(Qoos))]
    assert roc_auc_score(lab, conf) > 0.8      # well above chance (0.5) at this noise level


def test_exclude_self():
    _, _, _, pool, bank, _ = _data(2)
    a = R.knn_pool_score(bank, pool, bank, exclude_self=True)
    b = R.knn_pool_score(bank, pool, bank, exclude_self=False)
    assert (a >= b - 1e-6).all() and (a > b).any()


def test_m6_is_pool_free_and_decoupled():
    Qin, y, Qoos, pool, bank, O = _data(3)
    Q = np.vstack([Qin, Qoos])
    pred, conf = R.m6(C.raw, Q, O, bank)
    assert (pred == C.raw(Q, O, bank).argmax(1)).all() and np.isfinite(conf).all()
    assert np.allclose(R.bank_density(Q, bank), R._topk_mean(Q @ bank.T, R.KNN_K), atol=1e-5)
