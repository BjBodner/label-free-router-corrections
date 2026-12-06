"""Encoder registry and on-disk embedding cache.

Embeddings are cached per (encoder, role, text) set so that every later run is
post-processing only. The cache lives OUTSIDE OneDrive by default
(env HUBNESS_CACHE, default ~/.cache/hubness) because it is large and regenerable.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CACHE_DIR = Path(os.environ.get("HUBNESS_CACHE", Path.home() / ".cache" / "hubness"))


@dataclass(frozen=True)
class EncoderSpec:
    name: str                 # short id used in configs and file names
    hf_id: str                # model id (or API model id)
    query_prefix: str = ""    # prepended to queries (user utterances, bank, OOS)
    option_prefix: str = ""   # prepended to option texts
    kind: str = "st"          # "st" = sentence-transformers; "api" = Arm A (hubharness/api_embed.py)
    revision: str | None = None
    extra: dict = field(default_factory=dict)


# Prefixes follow each model card's recommended usage for short-query -> passage matching.
# BGE v1.5: the query instruction is on by default; Phase 0 confirmed the pilot used it
# (raw CLINC150 accuracy 71.9% / busiest 89 reproduced exactly; without it: 70.9% / 93).
BGE_INSTR = "Represent this sentence for searching relevant passages: "
ENCODERS = {
    "bge-small": EncoderSpec("bge-small", "BAAI/bge-small-en-v1.5", query_prefix=BGE_INSTR,
                             revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "bge-large": EncoderSpec("bge-large", "BAAI/bge-large-en-v1.5", query_prefix=BGE_INSTR,
                             revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09"),
    "e5-large": EncoderSpec("e5-large", "intfloat/e5-large-v2",
                            query_prefix="query: ", option_prefix="passage: ",
                            revision="f169b11e22de13617baa190a028a32f3493550b6"),
    "gte-large": EncoderSpec("gte-large", "thenlper/gte-large",
                             revision="4bef63f39fcc5e2d6b0aae83089f307af4970164"),
    "modernbert": EncoderSpec("modernbert", "nomic-ai/modernbert-embed-base",
                              query_prefix="search_query: ", option_prefix="search_document: ",
                              revision="d556a88e332558790b210f7bdbe87da2fa94a8d8"),
    # Arm A: closed embedding APIs (hubharness/api_embed.py). No prefixes for OpenAI; for
    # gemini-embedding-2 the documented retrieval prompts (it has no task_type parameter).
    # Default output dimension (3072 for openai-large and gemini, 1536 for openai-small).
    "openai-large": EncoderSpec("openai-large", "text-embedding-3-large", kind="api",
                                extra={"provider": "openai"}),
    "openai-small": EncoderSpec("openai-small", "text-embedding-3-small", kind="api",
                                extra={"provider": "openai"}),
    "gemini": EncoderSpec("gemini", "gemini-embedding-2", kind="api",
                          query_prefix="task: search result | query: ",
                          option_prefix="title: none | text: ",
                          extra={"provider": "gemini"}),
    # ablation only: BGE without the query instruction
    "bge-large-noinstr": EncoderSpec("bge-large-noinstr", "BAAI/bge-large-en-v1.5",
                                     revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09"),
}

_MODELS: dict = {}


def _load(spec: EncoderSpec):
    if spec.hf_id not in _MODELS:
        from sentence_transformers import SentenceTransformer
        _MODELS[spec.hf_id] = SentenceTransformer(spec.hf_id, device="cpu", revision=spec.revision)
    return _MODELS[spec.hf_id]


def _key(spec: EncoderSpec, texts: list[str], prefix: str) -> str:
    h = hashlib.sha256()
    h.update(spec.hf_id.encode())
    h.update(str(spec.revision).encode())
    h.update(prefix.encode())
    for t in texts:
        h.update(b"\x00" + t.encode())
    return h.hexdigest()[:16]


def embed(encoder: str, texts: list[str], role: str, tag: str = "", batch_size: int = 64) -> np.ndarray:
    """Return L2-normalised float32 embeddings (len(texts), d), cached on disk.

    role: "query" or "option" (selects the prefix).  tag: human-readable cache label.
    """
    spec = ENCODERS[encoder]
    prefix = spec.query_prefix if role == "query" else spec.option_prefix
    key = _key(spec, texts, prefix)
    d = CACHE_DIR / spec.name
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{tag}__{role}__{key}.npy" if tag else d / f"{role}__{key}.npy"
    if f.exists():
        return np.load(f)
    t0 = time.time()
    if spec.kind == "api":
        from hubharness.api_embed import embed_api
        X = embed_api(spec.extra["provider"], spec.hf_id, [prefix + t for t in texts], tag)
    else:
        model = _load(spec)
        X = model.encode([prefix + t for t in texts], batch_size=batch_size,
                         normalize_embeddings=True, show_progress_bar=len(texts) > 2000,
                         convert_to_numpy=True).astype(np.float32)
    meta = {"encoder": spec.name, "hf_id": spec.hf_id, "role": role, "tag": tag,
            "n": len(texts), "dim": int(X.shape[1]), "prefix": prefix,
            "seconds": round(time.time() - t0, 1),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    np.save(f, X)
    f.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return X
