"""Offline tests for Arm B: request/response schemas per provider, and the full pipeline on a fake API.

    set HF_HUB_OFFLINE=1 & python -m pytest -q armb/tests
"""
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np  # noqa: E402

from armb import analyse, run  # noqa: E402
from armb.cells import build_cells, option_ids  # noqa: E402
from armb.client import MODELS, ModelSpec, Result, build_request, parse_response  # noqa: E402

OPTS = [("a1b2c3d4", "billing: payments"), ("00ff00ff", "refund: money back")]


def test_requests_match_documented_schemas(monkeypatch):
    for var in ("GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(var, "test-key")
    url, body, h = build_request(MODELS["gemini"], "hi", OPTS)
    assert url.endswith("/v1beta/decisions") and h == {"x-goog-api-key": "test-key"}
    assert body["questions"]["intent"]["criteria"] == dict(OPTS) and body["input"] == "hi"
    url, body, h = build_request(MODELS["openai"], "hi", OPTS)
    assert url == "https://api.openai.com/v1/decisions" and h["Authorization"] == "Bearer test-key"
    assert body["questions"][0]["choices"] == [{"value": i, "description": d} for i, d in OPTS]
    url, body, h = build_request(MODELS["jev"], "hi", OPTS)
    assert url.endswith("/api/alpha/decisions") and body["state"] == "hi" and body["model"] == "typesafe/jev-1.14"


def test_parse_documented_responses():
    g = {"answers": {"intent": {"type": "choice", "choice": "a1b2c3d4", "confidence": 0.7,
                                "probabilities": {"a1b2c3d4": 0.7, "00ff00ff": 0.3}}},
         "usage": {"total_input_tokens": 50, "total_output_tokens": 0}}
    r = parse_response(MODELS["gemini"], g)
    assert r.probs == {"a1b2c3d4": 0.7, "00ff00ff": 0.3} and r.input_tokens == 50 and abs(r.cost_usd - 5e-6) < 1e-12
    o = {"answers": [{"type": "choice", "name": "intent", "choice": "00ff00ff", "confidence": 0.6,
                      "probabilities": [{"value": "a1b2c3d4", "probability": 0.4}, {"value": "00ff00ff", "probability": 0.6}]}],
         "usage": {"input_tokens": 40}}
    assert parse_response(MODELS["openai"], o).probs == {"a1b2c3d4": 0.4, "00ff00ff": 0.6}
    j = {"model": "typesafe/jev-1.14-20261014", "answers": {"intent": {"type": "choice", "choice": "a1b2c3d4",
         "probabilities": {"a1b2c3d4": 0.9, "00ff00ff": 0.1}}}, "usage": {"input_tokens": 30, "cost": 1e-6}}
    r = parse_response(MODELS["jev"], j)
    assert r.model_reported.endswith("20261014") and r.cost_usd == 1e-6
    ref = {"answers": [{"type": "refusal", "name": "intent"}], "usage": {"input_tokens": 3}}
    assert parse_response(MODELS["openai"], ref).probs is None


def test_option_ids_fresh_and_unique():
    c = next(c for c in build_cells(("clinc150",)) if c.K == 150)
    a, b = option_ids(c, "in:1"), option_ids(c, "in:2")
    assert len(set(a)) == 150 and a != b and a == option_ids(c, "in:1")


class Fake:
    """Word-overlap scorer with a built-in hub (the alphabetically first description gets a bonus)."""
    spec = ModelSpec("fake", "fake", "fake-model", "NONE", 0.1)

    def __call__(self, query, options):
        q = set(query.lower().split())
        hub = min(d for _, d in options)
        s = np.array([len(q & set(d.lower().replace(":", " ").split())) + (1.5 if d == hub else 0.0)
                      for _, d in options], float)
        p = np.exp(2 * s - (2 * s).max())
        p /= p.sum()
        return Result({i: float(x) for (i, _), x in zip(options, p)}, input_tokens=100, cost_usd=1e-5,
                      model_reported="fake-model")


def test_full_pipeline_offline(tmp_path):
    fake = Fake()
    run.main(["--all", "--models", "fake", "--workers", "4"], fake=fake, out_dir=tmp_path)
    run.main(["--drift", "--models", "fake"], fake=fake, out_dir=tmp_path)
    df, v = analyse.main(out_dir=tmp_path, models=["fake"])
    assert set(df.correction) == {"raw", "option_prior", "csls", "inverted_softmax", "sinkhorn", "em_prior"}
    assert (df.n_in == df.n_in_expected).all()
    assert v["H9"]["per_model"]["fake"]["raw_busiest_ratio"] > 1.0
    assert v["drift"]["fake"]["argmax_agreement"] == 1.0
    # rerun is a no-op (resumable): no new lines
    n_before = sum(1 for _ in open(tmp_path / "fake" / "clinc150__K8__s0.jsonl", encoding="utf-8"))
    run.main(["--all", "--models", "fake"], fake=fake, out_dir=tmp_path)
    assert sum(1 for _ in open(tmp_path / "fake" / "clinc150__K8__s0.jsonl", encoding="utf-8")) == n_before
    json.dumps(v)
