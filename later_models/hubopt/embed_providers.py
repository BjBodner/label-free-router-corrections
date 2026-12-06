"""Vendor adapters for Arm A embedding APIs. Importing this module registers them in hubopt.embed_api.

Formats follow the vendors' documentation as read on 2026-12-01 (URLs and examples in
OneDrive/Papers/hubness/research_notes/api_clients/embedding_apis.md). All requests use the vendor's default (full)
output dimension and float vectors; embed_api.embed() L2-normalises every vector (Cohere does not document it).
Roles: "query" = utterances and the unlabelled bank, "option" = option texts.
"""
from __future__ import annotations

import numpy as np

from . import apis
from .embed_api import EmbedProvider, register


def _bearer(env):
    return {"Authorization": f"Bearer {apis.key(env)}"}


def _check(X: list, n: int, who: str) -> np.ndarray:
    if len(X) != n:
        raise ValueError(f"{who}: got {len(X)} vectors for {n} inputs")
    return np.asarray(X, np.float32)


class OpenAIEmbed(EmbedProvider):
    """POST https://api.openai.com/v1/embeddings; data[i].embedding with index; no query/document switch."""
    NAME = "openai"

    def build(self, texts, role):
        return "https://api.openai.com/v1/embeddings", {"model": self.spec["model_id"], "input": list(texts),
                                                       "encoding_format": "float"}

    def headers(self):
        return _bearer(self.spec["env"])

    def parse(self, resp, n):
        return _check([d["embedding"] for d in sorted(resp["data"], key=lambda d: d["index"])], n, "openai")

    def used_tokens(self, resp):
        return resp.get("usage", {}).get("prompt_tokens")


class GeminiEmbed(EmbedProvider):
    """POST .../v1beta/models/<model>:batchEmbedContents, header x-goog-api-key; one Content per text (a list in a
    single Content would be aggregated into ONE vector). Task prefixes are in the text (encoder spec)."""
    NAME = "gemini"

    def build(self, texts, role):
        m = self.spec["model_id"]
        return (f"https://generativelanguage.googleapis.com/v1beta/models/{m}:batchEmbedContents",
                {"requests": [{"model": f"models/{m}", "content": {"parts": [{"text": t}]}} for t in texts]})

    def headers(self):
        return {"x-goog-api-key": apis.key(self.spec["env"])}

    def parse(self, resp, n):
        return _check([e["values"] for e in resp["embeddings"]], n, "gemini")

    def used_tokens(self, resp):
        return resp.get("usageMetadata", {}).get("promptTokenCount")


class VoyageEmbed(EmbedProvider):
    """POST https://api.voyageai.com/v1/embeddings; input_type query / document; data[i].embedding with index."""
    NAME = "voyage"

    def build(self, texts, role):
        return "https://api.voyageai.com/v1/embeddings", {
            "model": self.spec["model_id"], "input": list(texts),
            "input_type": "query" if role == "query" else "document"}

    def headers(self):
        return _bearer(self.spec["env"])

    def parse(self, resp, n):
        return _check([d["embedding"] for d in sorted(resp["data"], key=lambda d: d["index"])], n, "voyage")

    def used_tokens(self, resp):
        return resp.get("usage", {}).get("total_tokens")


class CohereEmbed(EmbedProvider):
    """POST https://api.cohere.com/v2/embed; input_type search_query / search_document (required); at most 96 texts
    per call; vectors at embeddings.float."""
    NAME = "cohere"
    BATCH = 96

    def build(self, texts, role):
        return "https://api.cohere.com/v2/embed", {
            "model": self.spec["model_id"], "texts": list(texts), "embedding_types": ["float"],
            "input_type": "search_query" if role == "query" else "search_document"}

    def headers(self):
        return _bearer(self.spec["env"])

    def parse(self, resp, n):
        return _check(resp["embeddings"]["float"], n, "cohere")

    def used_tokens(self, resp):
        return (resp.get("meta", {}).get("billed_units") or {}).get("input_tokens")


for _p in (OpenAIEmbed, GeminiEmbed, VoyageEmbed, CohereEmbed):
    register(_p)
