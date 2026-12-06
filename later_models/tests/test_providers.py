"""Vendor adapters against fake servers that answer in each vendor's documented response shape (no network)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hubopt import apis, decision_api as D, decision_providers  # noqa: E402,F401
from hubopt import embed_api as E, embed_providers, encoders  # noqa: E402,F401

OPTS = ["check balance", "transfer money", "freeze card", "report fraud", "pay bill", "book flight"]
STATE = "please freeze my card"


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(apis, "API_CACHE", tmp_path / "api")
    for k in ["GEMINI_API_KEY", "OPENAI_API_KEY", "TYPESAFE_API_KEY", "MS_DECISION_API_KEY", "MS_DECISION_ENDPOINT",
              "VOYAGE_API_KEY", "CO_API_KEY", "PERPLEXITY_API_KEY", "OPENROUTER_API_KEY"]:
        monkeypatch.setenv(k, "test-" + k.lower())
    monkeypatch.setattr(apis, "_ENV_LOADED", True)


def truth(desc: str) -> float:          # the fake model: prefers the option whose text matches the state
    return 5.0 if desc == "freeze card" else (1.0 if "card" in desc or "balance" in desc else 0.0)


def fake_decision(url, body, headers):
    seen = {"url": url, "headers": headers}
    if "questions" in body and isinstance(body["questions"], list):                 # OpenAI
        q = body["questions"][0]
        keys, descs = [c["value"] for c in q["choices"]], [c["description"] for c in q["choices"]]
    else:                                                                           # Gemini / System One maps
        q = body["questions"]["intent"]
        keys, descs = list(q["criteria"]), list(q["criteria"].values())
    s = np.array([truth(d) for d in descs])
    p = np.exp(s) / np.exp(s).sum()
    fake_decision.last = seen | {"keys": keys, "body": body}
    if isinstance(body["questions"], list):
        return {"model": "gpt-6-luna", "answers": [{"type": "choice", "name": "intent", "choice": keys[int(s.argmax())],
                "probabilities": [{"value": k, "probability": float(x)} for k, x in zip(keys, p)], "confidence": 0.9}],
                "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 40}, "output_tokens": 0}}
    if "generativelanguage" in url:
        return {"answers": {"intent": {"type": "choice", "choice": keys[int(s.argmax())],
                "probabilities": dict(sorted(zip(keys, p.round(6).tolist()))), "confidence": 0.9}},
                "usage": {"total_input_tokens": 100, "total_output_tokens": 0, "total_tokens": 100}}
    pr = {k: round(float(x), 2) for k, x in zip(keys, p) if round(float(x), 2) > 0}   # Jev: 2 decimals, zeros dropped
    served = ("jev-1.14.0" if "typesafe.ai" in url else body["model"] + "-20261014" if "openrouter" in url
              else body["model"] if "perplexity" in url else "microsoft-decision-1.1")
    if "openrouter" in url:
        served = D.API_DECISION[next(k for k, v in D.API_DECISION.items() if v.get("pin", "").startswith(body["model"]))]["pin"]
    return {"model": served,
            "answers": {"intent": {"type": "choice", "choice": keys[int(s.argmax())], "confidence": 0.7,
                                   "probabilities": pr}}, "usage": {"input_tokens": 100, "output_tokens": 0}}


@pytest.mark.parametrize("key", sorted(k for k in D.API_DECISION if k != "mock-decision"))
def test_decision_adapter_round_trip(key):
    m = D.APIDecisionModel(key, apis.Ledger(1.0, key), transport=fake_decision)
    z = m.score_shuffled(STATE, OPTS, seed=5)
    assert OPTS[int(np.argmax(z))] == "freeze card"
    assert np.isclose(np.exp(z).sum(), 1, atol=1e-6)
    assert fake_decision.last["keys"] == [f"o{i:03d}" for i in range(len(OPTS))]   # positional, sortable keys
    assert np.allclose(z, m.score_shuffled(STATE, OPTS, seed=9), atol=0.05)          # order undone (Jev rounds)
    assert m.ledger.spent > 0 and m.revision
    h = fake_decision.last["headers"]
    assert any(v.startswith(("Bearer test-", "test-")) for v in h.values())


def test_vendor_specific_fields():
    D.APIDecisionModel("jev-1.14", apis.Ledger(1, "j"), transport=fake_decision).score_shuffled(STATE, OPTS, 1)
    assert fake_decision.last["body"]["model"] == "jev-1.14.0" and fake_decision.last["url"].endswith("/v1/systemone")
    m = D.APIDecisionModel("ms-decision-1.1", apis.Ledger(1, "m"), transport=fake_decision)
    m.score_shuffled(STATE, OPTS, 1)
    assert fake_decision.last["url"] == "test-ms_decision_endpoint/providers/microsoft/v1/systemone"
    assert fake_decision.last["headers"] == {"api-key": "test-ms_decision_api_key"}
    assert m.revision == "microsoft-decision-1.1"
    o = D.APIDecisionModel("openai-decisions", apis.Ledger(1, "o"), transport=fake_decision)
    o.score_shuffled(STATE, OPTS, 1)
    assert o.ledger.spent == pytest.approx((60 * 0.10 + 40 * 0.01) / 1e6)              # cached tokens at $0.01/M


def test_refusal_raises():
    def refuse(url, body, headers):
        return {"model": "gpt-6-luna", "answers": [{"type": "refusal", "name": "intent"}], "usage": {"input_tokens": 5}}
    with pytest.raises(D.Refusal, match="refused question"):
        D.APIDecisionModel("openai-decisions", apis.Ledger(1, "r"), transport=refuse).score_shuffled(STATE, OPTS, 1)


@pytest.mark.parametrize("key", sorted(k for k in D.API_DECISION if k != "mock-decision"))
def test_dry_run_needs_no_key(key, monkeypatch):
    for k in ["GEMINI_API_KEY", "OPENAI_API_KEY", "TYPESAFE_API_KEY", "MS_DECISION_API_KEY", "MS_DECISION_ENDPOINT",
              "PERPLEXITY_API_KEY", "OPENROUTER_API_KEY"]:
        monkeypatch.delenv(k)
    m = D.APIDecisionModel(key, apis.Ledger(0, key, dry_run=True), transport=fake_decision)
    assert m.score_shuffled(STATE, OPTS, 1) is None and m.ledger.dry_calls == 1


def fake_embed(url, body, headers):
    texts = body.get("input") or body.get("texts") or [r["content"]["parts"][0]["text"] for r in body["requests"]]
    V = [[float(len(t)), 1.0, float(i)] for i, t in enumerate(texts)]
    if "openai" in url or "voyage" in url:
        data = [{"index": i, "embedding": v} for i, v in enumerate(V)][::-1]          # out of order on purpose
        return {"data": data, "usage": {"prompt_tokens": 7, "total_tokens": 7}}
    if "generativelanguage" in url:
        return {"embeddings": [{"values": v} for v in V], "usageMetadata": {"promptTokenCount": 7}}
    return {"embeddings": {"float": V}, "meta": {"billed_units": {"input_tokens": 7}}}


@pytest.mark.parametrize("enc", [e for e, s in encoders.ENCODERS.items() if s.get("api")])
def test_embed_adapter_round_trip(enc):
    spec = encoders.ENCODERS[enc]
    texts = [f"text number {'x' * i}" for i in range(5)]
    X = E.embed(spec, texts, "query", apis.Ledger(1, enc), transport=fake_embed)
    assert X.shape == (5, 3) and np.allclose(np.linalg.norm(X, axis=1), 1)
    assert np.all(np.diff(X[:, 2] / X[:, 1]) > 0)                                    # input order kept


def test_embed_roles_map_to_vendor_switch():
    seen = {}

    def t(url, body, headers):
        seen.update(body)
        return fake_embed(url, body, headers)
    E.embed(encoders.ENCODERS["voyage-4-lite"], ["a"], "option", apis.Ledger(1, "v"), transport=t)
    assert seen["input_type"] == "document"
    E.embed(encoders.ENCODERS["cohere-embed-5-fast"], ["a"], "query", apis.Ledger(1, "c"), transport=t)
    assert seen["input_type"] == "search_query"


def test_openrouter_refuses_an_unpinned_model():
    def other(url, body, headers):
        r = fake_decision(url, body, headers)
        r["model"] = "microsoft/microsoft-decision-1-20270101"
        return r
    with pytest.raises(RuntimeError, match="pinned"):
        D.APIDecisionModel("or-ms-decision-1", apis.Ledger(1, "o"), transport=other).score_shuffled(STATE, OPTS, 1)
    assert fake_decision.last["body"]["provider"] == {"allow_fallbacks": False}
