"""Synthetic hub fixture: one option sits near the centre of the query cloud, so raw
cosine over-picks it. Every correction must keep shapes, and the bank-based ones must
reduce that option's share of picks."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hubopt import corrections as C, metrics as M, stats  # noqa: E402


def make_fixture(K=20, d=32, n_per=40, m=2000, seed=0, noise=1.0, pull=0.8):
    rng = np.random.default_rng(seed)
    c = C.l2n(rng.normal(size=d))
    O = C.l2n(rng.normal(size=(K, d)))
    O[0] = C.l2n(c + 0.3 * C.l2n(rng.normal(size=d)))   # option 0 sits near the query centre: a hub

    def sample(g):
        return C.l2n(O[g] + noise * C.l2n(rng.normal(size=(len(g), d))) + pull * c)

    gold = np.repeat(np.arange(K), n_per)
    return sample(gold), O, sample(rng.integers(0, K, m)), gold


@pytest.fixture(scope="module")
def fx():
    return make_fixture()


def test_raw_has_hub(fx):
    Q, O, B, gold = fx
    hm = M.hub_metrics((Q @ O.T).argmax(1), gold, O.shape[0])
    assert hm["busiest_ratio"] > 1.5


@pytest.mark.parametrize("name", [n for n in C.REGISTRY if n != "frozen"])
def test_shapes_and_finite(fx, name):
    Q, O, B, _ = fx
    S = C.apply(name, Q, O, B)
    assert S.shape == (len(Q), len(O)) and np.isfinite(S).all()


@pytest.mark.parametrize("name", ["inverted_softmax", "csls", "nnn", "sinkhorn", "option_prior", "centring"])
def test_bank_corrections_reduce_hub(fx, name):
    Q, O, B, gold = fx
    raw = M.hub_metrics((Q @ O.T).argmax(1), gold, O.shape[0])["busiest_ratio"]
    cor = M.hub_metrics(C.apply(name, Q, O, B).argmax(1), gold, O.shape[0])["busiest_ratio"]
    assert cor < raw


def test_inverted_softmax_matches_definition(fx):
    Q, O, B, _ = fx
    beta = 7.0
    S = C.inverted_softmax(Q[:5], O, B, beta=beta)
    ref = np.log(np.exp(beta * Q[:5] @ O.T) / np.exp(beta * B @ O.T).sum(0))
    assert np.allclose(S, ref)


def test_nnn_matches_definition(fx):
    Q, O, B, _ = fx
    S = C.nnn(Q[:3], O, B, k=5, alpha=0.5)
    sims = np.sort(B @ O.T, axis=0)[-5:].mean(0)
    assert np.allclose(S, Q[:3] @ O.T - 0.5 * sims)


def test_sinkhorn_balances_bank(fx):
    _, O, B, _ = fx
    pre = np.bincount((B @ O.T).argmax(1), minlength=len(O)).max()
    post = np.bincount(C.sinkhorn(B, O, B).argmax(1), minlength=len(O)).max()
    assert post < pre


def test_dbsn_without_target_bank_is_sinkhorn(fx):
    Q, O, B, _ = fx
    assert np.allclose(C.dbsn(Q, O, B), C.sinkhorn(Q, O, B))


def test_probs_corrections(fx):
    Q, O, B, gold = fx
    from scipy.special import softmax
    Pq, Pb = softmax(20 * Q @ O.T, 1), softmax(20 * B @ O.T, 1)
    for name, fn in C.PROBS_REGISTRY.items():
        S = fn(Pq, Pb)
        assert S.shape == Pq.shape and np.isfinite(S).all(), name


def test_holm():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_mcnemar_symmetry():
    a = np.array([1, 1, 0, 0, 1], bool)
    b = np.array([1, 0, 1, 1, 1], bool)
    r = stats.mcnemar(a, b)
    assert (r["a_only"], r["b_only"]) == (1, 2)


def test_temperature_and_ece(fx):
    Q, O, _, gold = fx
    S = Q @ O.T
    T = M.fit_temperature(S, gold)
    assert T > 0 and 0 <= M.ece(M.calibrated_probs(S, T), gold) <= 1
