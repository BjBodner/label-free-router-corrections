"""Encode once, cache to disk with provenance; every later run is post-processing only."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(__import__("os").environ.get("HUBOPT_EMB_CACHE", ROOT / "cache" / "emb"))
DEVICE = __import__("os").environ.get("HUBOPT_DEVICE", "cpu")   # "cuda" on Colab

BGE_Q = "Represent this sentence for searching relevant passages: "

# Revisions pinned to the snapshots used from Phase 0 on (2026-12-01).
ENCODERS = {
    # BGE retrieval instruction on queries (and the bank), none on options: this is what
    # reproduces the original pilot within +/-0.5 points (docs/phase0_log.md, iteration 3).
    "bge-small": dict(hf="BAAI/bge-small-en-v1.5", revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", query_prefix=BGE_Q),
    "bge-large": dict(hf="BAAI/bge-large-en-v1.5", revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09", query_prefix=BGE_Q),
    # Every encoder uses its model card's ASYMMETRIC retrieval format (query vs short document),
    # fixed in Phase 0 before any Phase 1 number exists (docs/preregistration.md).
    "e5-large-v2": dict(hf="intfloat/e5-large-v2", revision="f169b11e22de13617baa190a028a32f3493550b6", query_prefix="query: ", option_prefix="passage: "),
    # GTE needs no instruction; its checkpoint loads as float16 by default, so pin float32 on CPU.
    "gte-large": dict(hf="thenlper/gte-large", revision="4bef63f39fcc5e2d6b0aae83089f307af4970164", query_prefix="", dtype="float32"),
    # ModernBERT bi-encoder (architecture used by several open decision models).
    "modernbert-embed": dict(hf="nomic-ai/modernbert-embed-base", revision="d556a88e332558790b210f7bdbe87da2fa94a8d8",
                             query_prefix="search_query: ", option_prefix="search_document: "),
}

# ---- 2026 open embedders (added 2026-12-01; revisions recorded in docs/model_downloads.json) ----
# One task sentence for every instruction-style model, fixed before any 2026-model result existed.
TASK = "Given a user request to an assistant, retrieve the intent that it expresses"
F2 = f"Instruct: {TASK}\nQuery: "          # F2LLM-v2 and harrier cards: "Query: " with a space
QW = f"Instruct: {TASK}\nQuery:"           # Qwen3-Embedding card: "Query:" with no space
_F2LLM = {"80m": "80M", "160m": "160M", "330m": "330M", "0.6b": "0.6B", "1.7b": "1.7B", "4b": "4B"}
for k, v in _F2LLM.items():
    ENCODERS[f"f2llm-v2-{k}"] = dict(hf=f"codefuse-ai/F2LLM-v2-{v}", query_prefix=F2, option_prefix="",
                                     **({"min_ram_gb": 24} if k == "4b" else {}))
    # size ladder for H3 at a common Matryoshka dimension, so hubness does not just track dimension
    ENCODERS[f"f2llm-v2-{k}-d256"] = dict(hf=f"codefuse-ai/F2LLM-v2-{v}", query_prefix=F2, option_prefix="",
                                          truncate_dim=256, cache_as=f"f2llm-v2-{k}")
ENCODERS.update({
    "qwen3-embed-0.6b": dict(hf="Qwen/Qwen3-Embedding-0.6B", query_prefix=QW, option_prefix=""),
    "qwen3-embed-4b": dict(hf="Qwen/Qwen3-Embedding-4B", query_prefix=QW, option_prefix="", gpu=True, min_ram_gb=24),
    "harrier-0.6b": dict(hf="microsoft/harrier-oss-v1-0.6b", query_prefix=F2, option_prefix=""),
    # EmbeddingGemma 2: asymmetric retrieval prompts from its card; never fp16 (card: NaN / degraded)
    "embeddinggemma-2": dict(hf="google/embeddinggemma-2", query_prefix="task: search result | query: ",
                             option_prefix="title: none | text: ", dtype="float32"),
    # Granite r2: encoder-only (ModernBERT), no prompts
    "granite-r2-311m": dict(hf="ibm-granite/granite-embedding-311m-multilingual-r2", query_prefix="", option_prefix=""),
})

# pin every 2026 model to the revision actually downloaded (scripts/download_models.py)
_DL = ROOT / "docs" / "model_downloads.json"
if _DL.exists():
    _revs = {k: v["revision"] for k, v in json.loads(_DL.read_text()).items()}
    for _spec in ENCODERS.values():
        if "revision" not in _spec and _spec["hf"] in _revs:
            _spec["revision"] = _revs[_spec["hf"]]

# ---- Arm A: closed embedding APIs (H8). Vectors are bought by scripts/embed_api.py; see hubopt/embed_api.py. ----
# Each vendor's own query/document switch stands in for the asymmetric format: Voyage and Cohere via input_type
# (set by the adapter from the role), Gemini via its documented text prefixes (kept here so they enter the cache key),
# OpenAI has none. Default (full) output dimensions; prices are USD per 1M input tokens (vendor pages, 2026-12-01).
_API = dict(hf=None, query_prefix="", option_prefix="")
ENCODERS.update({
    "openai-3-small": dict(_API, api="openai", model_id="text-embedding-3-small", env="OPENAI_API_KEY", usd_per_m_in=0.02),
    "openai-3-large": dict(_API, api="openai", model_id="text-embedding-3-large", env="OPENAI_API_KEY", usd_per_m_in=0.13),
    "gemini-embedding-2": dict(_API, api="gemini", model_id="gemini-embedding-2", env="GEMINI_API_KEY", usd_per_m_in=0.20,
                               query_prefix="task: search result | query: ", option_prefix="title: none | text: "),
    "voyage-4-large": dict(_API, api="voyage", model_id="voyage-4-large", env="VOYAGE_API_KEY", usd_per_m_in=0.12),
    "voyage-4-lite": dict(_API, api="voyage", model_id="voyage-4-lite", env="VOYAGE_API_KEY", usd_per_m_in=0.02),
    "cohere-embed-5-pro": dict(_API, api="cohere", model_id="embed-v5.0-pro", env="CO_API_KEY", usd_per_m_in=0.12),
    "cohere-embed-5-fast": dict(_API, api="cohere", model_id="embed-v5.0-fast", env="CO_API_KEY", usd_per_m_in=0.08),
})

_models: dict = {}
# Set only by scripts/embed_api.py. While it is None, an API encoder can read its cache but never buy vectors, so the
# deterministic grid (scripts/run_grid.py) cannot spend money.
API_LEDGER = None


def _model(hf_id: str, dtype: str | None = None, revision: str | None = None):
    if hf_id not in _models:
        from sentence_transformers import SentenceTransformer
        torch = __import__("torch")
        if dtype:
            kw = {"model_kwargs": {"dtype": getattr(torch, dtype)}}
        elif DEVICE == "cuda":   # fp16 on a T4 (no bf16); models that must stay fp32 pin dtype in their spec
            kw = {"model_kwargs": {"dtype": torch.float16}}
        else:
            kw = {}
        _models[hf_id] = SentenceTransformer(hf_id, device=DEVICE, revision=revision, **kw)
    return _models[hf_id]


def _key(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]


def encode(encoder: str, texts: list[str], role: str, tag: str, batch_size: int = 64,
           prefix_override: str | None = None) -> np.ndarray:
    """L2-normalised embeddings, cached at cache/emb/<encoder>/<tag>__<hash>.npy (+ .json provenance)."""
    spec = ENCODERS[encoder]
    prefix = prefix_override if prefix_override is not None else spec.get(f"{role}_prefix", "")
    full = [prefix + t for t in texts]
    path = CACHE / spec.get("cache_as", encoder) / f"{tag}__{_key(full)}.npy"
    if path.exists():
        return _truncate(np.load(path), spec)
    if spec.get("api"):
        if API_LEDGER is None:
            raise RuntimeError(f"{encoder} is a paid API encoder and {path.name} is not cached. Buy the vectors first "
                               "with scripts/embed_api.py (budget-capped); run_grid.py never calls a paid API.")
        from . import embed_api
        X = embed_api.embed(spec, full, role, API_LEDGER)
        if X is None:                                   # dry run: nothing bought, nothing cached
            return np.zeros((len(full), spec.get("dim", 8)), np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, X)
        path.with_suffix(".json").write_text(json.dumps({
            "encoder": encoder, "api": spec["api"], "model_id": spec["model_id"], "role": role, "prefix": prefix,
            "params": {k: v for k, v in spec.items() if k in ("dim", "task_type", "input_type")},
            "n": len(full), "dim": int(X.shape[1]), "created": dt.datetime.now().isoformat(timespec="seconds"),
        }, indent=1))
        return _truncate(X, spec)
    need = spec.get("min_ram_gb")
    if need and DEVICE == "cpu":    # 4B in fp32 is ~16 GB: a standard Colab CPU runtime (~12 GB) would be killed
        try:                        # Linux (Colab); elsewhere skip the check
            have = __import__("os").sysconf("SC_PAGE_SIZE") * __import__("os").sysconf("SC_PHYS_PAGES") / 1e9
        except (AttributeError, ValueError, OSError):
            have = float("inf")
        if have < need:
            raise MemoryError(f"{encoder} needs a High-RAM runtime ({need} GB); this machine has {have:.0f} GB")
    m = _model(spec["hf"], spec.get("dtype"), spec.get("revision"))
    X = m.encode(full, batch_size=batch_size, normalize_embeddings=True,
                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    rev = getattr(getattr(m, "model_card_data", None), "base_model_revision", None)
    path.with_suffix(".json").write_text(json.dumps({
        "encoder": encoder, "hf_id": spec["hf"], "revision": rev, "role": role, "prefix": prefix, "dtype": str(next(m.parameters()).dtype),
        "n": len(full), "dim": int(X.shape[1]), "created": dt.datetime.now().isoformat(timespec="seconds"),
    }, indent=1))
    return _truncate(X, spec)


def _truncate(X: np.ndarray, spec: dict) -> np.ndarray:
    """Matryoshka truncation: keep the first d dims of the full embedding, then re-normalise."""
    d = spec.get("truncate_dim")
    if not d:
        return X
    Y = X[:, :d]
    return Y / np.linalg.norm(Y, axis=1, keepdims=True)
