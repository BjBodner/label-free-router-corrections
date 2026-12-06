"""Arm A: closed embedding APIs. Vectors are bought once by scripts/embed_api.py (budget-capped, cached per request)
and written to the normal embedding cache with the normal file names; scripts/run_grid.py then only reads that cache
and can never spend money (hubopt.encoders refuses to call an API unless a spend ledger is armed).

Each provider maps the harness role ("query" for utterances and the bank, "option" for option texts) to its own
query/document switch, so API encoders use no text prefix.
"""
from __future__ import annotations

import numpy as np

from . import apis


class EmbedProvider:
    NAME = "base"
    BATCH = 96                      # texts per request (kept under every vendor's documented limit)

    def __init__(self, spec: dict):
        self.spec = spec

    def build(self, texts: list[str], role: str) -> tuple[str, dict]:
        raise NotImplementedError

    def headers(self) -> dict:
        raise NotImplementedError

    def parse(self, resp: dict, n: int) -> np.ndarray:
        raise NotImplementedError

    def used_tokens(self, resp: dict) -> int | None:
        return None


class MockEmbed(EmbedProvider):
    NAME = "mock"
    BATCH = 8

    def build(self, texts, role):
        return "mock://embed", {"model": self.spec["model_id"], "input": list(texts), "role": role}

    def headers(self):
        return {}

    def parse(self, resp, n):
        X = np.asarray(resp["vectors"], np.float32)
        assert X.shape[0] == n
        return X

    @staticmethod
    def transport(dim: int = 16):
        def fake(url, body, headers):
            out = []
            for t in body["input"]:
                v = np.random.default_rng(abs(hash((t, body["role"]))) % 2**32).normal(size=dim)
                out.append((v / np.linalg.norm(v)).tolist())
            return {"vectors": out, "usage": {"tokens": sum(apis.est_tokens(t) for t in body["input"])}}
        return fake


PROVIDERS: dict[str, type[EmbedProvider]] = {"mock": MockEmbed}


def register(provider: type[EmbedProvider]) -> None:
    PROVIDERS[provider.NAME] = provider


def embed(spec: dict, texts: list[str], role: str, ledger: apis.Ledger, transport=None) -> np.ndarray | None:
    """L2-normalised (n, d) float32 vectors, or None in dry-run mode when any batch is uncached."""
    if spec["api"] not in PROVIDERS:
        from . import embed_providers  # noqa: F401  (registers the real vendors)
    p = PROVIDERS[spec["api"]](spec)
    transport = transport or (MockEmbed.transport() if spec["api"] == "mock" else apis.post_json)
    parts, missing = [], False
    for s in range(0, len(texts), p.BATCH):
        chunk = texts[s:s + p.BATCH]
        url, body = p.build(chunk, role)
        est_in = sum(apis.est_tokens(t) for t in chunk)
        price = spec["usd_per_m_in"] / 1e6
        resp = apis.call(f"embed/{spec['model_id']}", url, body, p.headers, est_in * price, ledger,
                         cost_fn=lambda r, est_in=est_in: (p.used_tokens(r) or est_in) * price, transport=transport)
        if resp is None:
            missing = True
            continue
        parts.append(p.parse(resp, len(chunk)))
    if missing:
        return None
    X = np.concatenate(parts).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)
