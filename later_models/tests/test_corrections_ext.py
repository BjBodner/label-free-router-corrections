import numpy as np
import pytest

from hubopt import corrections_ext as X


def _probs(n, k, seed):
    z = np.random.default_rng(seed).normal(size=(n, k)) * 2
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


ALL = {**X.EXT_REGISTRY, **X.PRIOR_REGISTRY}


@pytest.mark.parametrize("name", sorted(ALL))
def test_shape_finite_and_option_order(name):
    Pq, Pb, K = _probs(40, 12, 0), _probs(60, 12, 1), 12
    pi = np.linspace(1, 3, K); pi /= pi.sum()
    kw = {"pi": pi} if name in X.NEEDS_PRIOR else {}
    S = ALL[name](Pq, Pb, **kw)
    assert S.shape == (40, K) and np.all(np.isfinite(S))
    # relabelling the options must relabel the decisions (no method may depend on option order)
    perm = np.random.default_rng(2).permutation(K)
    kw2 = {"pi": pi[perm]} if name in X.NEEDS_PRIOR else {}
    S2 = ALL[name](Pq[:, perm], Pb[:, perm], **kw2)
    assert np.array_equal(perm[S2.argmax(1)], S.argmax(1))


def test_prior_versions_match_uniform_versions_when_prior_is_uniform():
    Pq, Pb = _probs(30, 8, 3), _probs(50, 8, 4)
    u = np.full(8, 1 / 8)
    from hubopt import corrections as C
    assert np.array_equal(X.sinkhorn_prior(Pq, Pb, pi=u).argmax(1), C.probs_sinkhorn(Pq, Pb).argmax(1))
    assert np.array_equal(X.inverted_softmax_prior(Pq, Pb, pi=u).argmax(1), C.probs_inverted_softmax(Pq, Pb).argmax(1))


@pytest.mark.parametrize("name", sorted(X.PRIOR_REGISTRY))
def test_every_prior_version_reduces_to_its_uniform_partner(name):
    """With a uniform prior, each '+prior' method must decide exactly like its uniform partner (EM excepted: its
    Dirichlet pull changes the estimate even when pi is uniform)."""
    from hubopt import corrections as C
    if name == "em_prior+prior":
        return
    Pq, Pb = _probs(30, 8, 5), _probs(50, 8, 6)
    u = np.full(8, 1 / 8)
    partner = X.UNIFORM_OF[name]
    f = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY}[partner]
    assert np.array_equal(X.PRIOR_REGISTRY[name](Pq, Pb, pi=u).argmax(1), f(Pq, Pb).argmax(1))
