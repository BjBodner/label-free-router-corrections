"""Sanity checks for the exploratory corrections (no embeddings needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hubharness import corrections as C          # noqa: E402
from hubharness import corrections_ext as X      # noqa: E402


def _data(seed=0, n_q=200, n_b=600, K=30, d=24):
    rng = np.random.default_rng(seed)
    hub = rng.normal(size=d)
    O = C._norm(rng.normal(size=(K, d)) + 0.8 * hub)
    y = rng.integers(0, K, n_q + n_b)
    X_ = C._norm(O[y] * 1.5 + rng.normal(size=(n_q + n_b, d)) + 0.8 * hub)
    return X_[:n_q], y[:n_q], O, X_[n_q:]


def test_all_finite_and_shaped():
    Q, y, O, B = _data()
    for name, (hp, grid) in X.GRIDS.items():
        for v in grid:
            S = X.with_value(name, v)(Q, O, B)
            assert S.shape == (len(Q), len(O)) and np.isfinite(S).all(), (name, v)


def test_reductions():
    Q, y, O, B = _data(1)
    cis = C.centring_inverted_softmax(Q, O, B).argmax(1)
    assert (X.knn_smooth(Q, O, B, alpha=0.0).argmax(1) == cis).all()
    assert (X.proto_refine(Q, O, B, lam=0.0).argmax(1) == cis).all()
    assert (X.dis(Q, O, B, t=1e9).argmax(1) == C.raw(Q, O, B).argmax(1)).all()      # empty activation set
    assert (X.ot_unbalanced(Q, O, B, lam=1e-9).argmax(1) == C.raw(Q, O, B).argmax(1)).all()
    assert (X.csls_k(Q, O, B, k=10).argmax(1) == C.csls(Q, O, B).argmax(1)).all()


def test_register():
    names = X.register({"abtt": 2, "mutual_proximity": None})
    assert names == ["x_abtt", "x_mutual_proximity"] and "x_abtt" in C.CORRECTIONS
