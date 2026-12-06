"""Paid-API plumbing, tested offline with the mock decision provider: no network, no keys, no spend."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hubopt import apis, decision_api as D  # noqa: E402

OPTS = ["check balance", "transfer money", "freeze card", "report fraud", "pay bill", "book flight",
        "weather today", "set alarm", "play music", "order food", "translate phrase", "find restaurant"]


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(apis, "API_CACHE", tmp_path / "api")


def counting(transport):
    n = {"calls": 0}

    def t(url, body, headers):
        n["calls"] += 1
        return transport(url, body, headers)
    return t, n


def model(max_usd=1.0, dry=False, **kw):
    t, n = counting(D.MockProvider.transport())
    return D.APIDecisionModel("mock-decision", apis.Ledger(max_usd, "test", dry_run=dry), transport=t), n


def test_unshuffle_gives_seed_independent_scores():
    m, _ = model()
    a = m.score_shuffled("what is my account balance", OPTS, seed=1)
    b = m.score_shuffled("what is my account balance", OPTS, seed=2)
    assert np.allclose(a, b)
    assert OPTS[int(np.argmax(a))] == "check balance"
    assert np.isclose(np.exp(a).sum(), 1.0)


def test_cache_means_no_second_payment():
    m, n = model()
    m.score_shuffled("freeze my card now", OPTS, seed=7)
    spent = m.ledger.spent
    m2, n2 = model()
    m2.score_shuffled("freeze my card now", OPTS, seed=7)
    assert n["calls"] == 1 and n2["calls"] == 0 and m2.ledger.cache_hits == 1 and m2.ledger.spent == 0
    assert spent > 0 and apis.Ledger.total_all_time() == pytest.approx(spent)


def test_default_budget_is_zero():
    m, n = model(max_usd=0.0)
    with pytest.raises(apis.BudgetExceeded):
        m.score_shuffled("pay my bill", OPTS, seed=3)
    assert n["calls"] == 0


def test_dry_run_makes_no_call_and_estimates_cost():
    m, n = model(max_usd=0.0, dry=True)
    assert m.score_shuffled("pay my bill", OPTS, seed=3) is None
    assert n["calls"] == 0 and m.ledger.dry_calls == 1 and m.ledger.est_pending > 0


def test_option_cap_raises():
    m, _ = model()
    with pytest.raises(ValueError, match="at most"):
        m.logits("x", [f"o{i}" for i in range(D.MockProvider.MAX_OPTIONS + 1)])


def test_missing_key_message_points_to_env(tmp_path, monkeypatch):
    monkeypatch.delenv("HUBOPT_TEST_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("# HUBOPT_TEST_KEY=\nOTHER_VAR=1\n", encoding="utf-8")
    apis.load_env(env)
    with pytest.raises(apis.MissingKey, match=r"\.env"):
        apis.key("HUBOPT_TEST_KEY")


def test_env_loader_reads_values_without_overriding(tmp_path, monkeypatch):
    monkeypatch.setenv("HUBOPT_KEEP", "from-shell")
    monkeypatch.delenv("HUBOPT_NEW", raising=False)
    env = tmp_path / ".env"
    env.write_text('HUBOPT_KEEP=from-file\nexport HUBOPT_NEW="abc123"\n# HUBOPT_COMMENTED=zzz\n', encoding="utf-8")
    apis.load_env(env)
    assert os.environ["HUBOPT_KEEP"] == "from-shell" and os.environ["HUBOPT_NEW"] == "abc123"
    assert "HUBOPT_COMMENTED" not in os.environ
    monkeypatch.delenv("HUBOPT_NEW")


def test_corrections_find_the_mock_hub():
    """End to end on scores only: the mock boosts every option containing 'balance'; option prior over a bank of
    mock responses must pick that option less often than raw does."""
    from hubopt import corrections as C
    opts = OPTS + ["balance transfer", "minimum balance"]
    m, _ = model(max_usd=1.0)
    qs = [f"{o} please" for o in opts for _ in range(3)]
    bank = [f"I want to {o}" for o in opts for _ in range(4)]
    P = np.exp(np.array([m.score_shuffled(q, opts, seed=i) for i, q in enumerate(qs)]))
    B = np.exp(np.array([m.score_shuffled(q, opts, seed=1000 + i) for i, q in enumerate(bank)]))
    hub = [i for i, o in enumerate(opts) if "balance" in o]
    raw = np.isin(C.PROBS_REGISTRY["raw"](P, B).argmax(1), hub).mean()
    fixed = np.isin(C.PROBS_REGISTRY["option_prior"](P, B).argmax(1), hub).mean()
    assert fixed <= raw


def test_api_encoder_buys_only_through_ledger(tmp_path, monkeypatch):
    from hubopt import embed_api, encoders
    monkeypatch.setattr(encoders, "CACHE", tmp_path / "emb")
    monkeypatch.setitem(encoders.ENCODERS, "mock-embed",
                        dict(hf=None, api="mock", model_id="mock-embed-1", usd_per_m_in=0.1, dim=16))
    t, n = counting(embed_api.MockEmbed.transport())
    monkeypatch.setattr(embed_api, "MockEmbed", type("M", (embed_api.MockEmbed,), {"transport": staticmethod(lambda: t)}))
    monkeypatch.setitem(embed_api.PROVIDERS, "mock", embed_api.MockEmbed)
    texts = [f"utterance {i}" for i in range(20)]
    with pytest.raises(RuntimeError, match="embed_api.py"):        # the grid can never buy vectors
        encoders.encode("mock-embed", texts, "query", "toy__dev")
    encoders.API_LEDGER = apis.Ledger(0.0, "dry", dry_run=True)    # dry run: no call, nothing cached
    try:
        assert not encoders.encode("mock-embed", texts, "query", "toy__dev").any()
        assert n["calls"] == 0 and encoders.API_LEDGER.dry_calls == 3
        encoders.API_LEDGER = apis.Ledger(1.0, "buy")
        X = encoders.encode("mock-embed", texts, "query", "toy__dev")
        assert X.shape == (20, 16) and np.allclose(np.linalg.norm(X, axis=1), 1) and n["calls"] == 3
    finally:
        encoders.API_LEDGER = None
    assert np.allclose(encoders.encode("mock-embed", texts, "query", "toy__dev"), X)   # cached read, no ledger
    assert n["calls"] == 3
