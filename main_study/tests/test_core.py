import numpy as np

from hubharness import corrections as C
from hubharness import metrics as M
from hubharness import stats as S
from hubharness.subsets import make_subsets


def _norm(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def planted_hub(seed=0, K=20, d=32, n_per=40):
    """Options on a sphere; option 0 is pulled toward the data mean, so it becomes a hub."""
    rng = np.random.default_rng(seed)
    O = _norm(rng.normal(size=(K, d)))
    common = _norm(rng.normal(size=(1, d)))
    O[0] = _norm(O[0] + 3 * common)
    gold = np.repeat(np.arange(K), n_per)
    Q = _norm(O[gold] + 0.9 * rng.normal(size=(len(gold), d)) / np.sqrt(d) * 4 + 1.0 * common)
    bank = _norm(O[rng.integers(0, K, 2000)] + 0.9 * rng.normal(size=(2000, d)) / np.sqrt(d) * 4 + 1.0 * common)
    return Q, O, bank, gold


def test_hub_exists_and_corrections_reduce_it():
    Q, O, bank, gold = planted_hub()
    pred = C.raw(Q, O, bank).argmax(1)
    raw_conc = M.concentration(pred, gold, O.shape[0])
    assert raw_conc["top_options"][0] == 0 and raw_conc["busiest_ratio"] > 1.5
    for name in ["centring", "option_prior", "csls", "inverted_softmax", "sinkhorn",
                 "centring_inverted_softmax", "whitening"]:
        p = C.CORRECTIONS[name](Q, O, bank).argmax(1)
        assert M.concentration(p, gold, O.shape[0])["busiest_ratio"] < raw_conc["busiest_ratio"], name


def test_score_only_matches_embedding_versions():
    Q, O, bank, _ = planted_hub(1)
    S_, B_ = Q @ O.T, bank @ O.T
    for name in ["option_prior", "csls", "inverted_softmax", "sinkhorn"]:
        a = C.CORRECTIONS[name](Q, O, bank).argmax(1)
        b = C.SCORE_ONLY[name](S_, B_).argmax(1)
        assert (a == b).all(), name


def test_sinkhorn_marginals():
    Q, O, bank, _ = planted_hub(2)
    L = C.sinkhorn(Q, O, bank)
    assert np.isfinite(L).all()


def test_stats():
    a = np.array([1, 1, 0, 0, 1] * 20, bool)
    b = np.array([1, 1, 1, 1, 1] * 20, bool)
    r = S.mcnemar_exact(a, b)
    assert r["n01"] == 40 and r["p"] < 1e-6
    h = S.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert h["x"] == 0.03 and h["z"] == 0.06 and h["y"] == 0.06


def test_subsets_deterministic():
    names = [f"o{i}" for i in range(50)]
    a = make_subsets("toy", names, [8, 16])
    b = make_subsets("toy", names, [8, 16])
    assert a == b and len(a["subsets"]["8"]) == 30 and a["subsets"]["50"] == [sorted(names)]


def test_online_matches_static_with_infinite_window():
    import numpy as np
    from hubharness import corrections as C
    from hubharness import online as ON
    rng = np.random.default_rng(1)
    n = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
    Q, O, B = n(rng.normal(size=(200, 16))), n(rng.normal(size=(12, 16))), n(rng.normal(size=(300, 16)))
    for m in ON.ONLINE:
        assert (ON.online_predict(Q, O, B, m, window=1e15) == C.CORRECTIONS[m](Q, O, B).argmax(1)).all(), m


def test_drift_stream_shifts_mix():
    import numpy as np
    from hubharness import online as ON
    gold = np.repeat(np.arange(40), 25)
    idx, seg = ON.make_stream(gold, 40, "drift", 3)
    assert len(idx) == ON.STREAM_LEN
    # each segment's most common quarter of options holds ~62.5% of its queries
    for j in range(ON.N_SEGMENTS):
        counts = np.bincount(gold[idx[seg == j]], minlength=40)
        assert np.sort(counts)[-10:].sum() / counts.sum() > 0.55
