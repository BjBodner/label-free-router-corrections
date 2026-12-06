"""Encoders bigger than 4B, for the GPU waves (modal_app/manifest.py W3; BACKLOG K2: the size ladders for H3).

Kept out of hubopt/encoders.py on purpose: that file is hashed in docs/preregistration.md, and these models are
exploratory until Benjy adds them by dated amendment. Call install() before encoding or reading their caches:

    from hubopt import encoders_gpu; encoders_gpu.install()

Prompt formats follow each model card's asymmetric retrieval format and reuse the task sentence fixed in
hubopt/encoders.py, so the cache keys line up with the smaller members of each family. Revisions are pinned at first
download (recorded in each cache file's .json provenance and in the Volume's model_revisions.json); copy them into
docs/model_downloads.json before any scoring run.

`unverified` marks a field taken from secondary notes, not the model card itself. hub_modal.py refuses a job whose
encoder is still unverified unless it is run with --allow-unverified, so check the card and delete the key first.
"""
from __future__ import annotations

from . import encoders as E

BIG = {
    "qwen3-embed-8b": dict(hf="Qwen/Qwen3-Embedding-8B", query_prefix=E.QW, option_prefix="", gpu=True),
    "f2llm-v2-8b": dict(hf="codefuse-ai/F2LLM-v2-8B", query_prefix=E.F2, option_prefix="", gpu=True),
    "f2llm-v2-14b": dict(hf="codefuse-ai/F2LLM-v2-14B", query_prefix=E.F2, option_prefix="", gpu=True),
    # Card checked 2026-12-04 (public, Apache-2.0; LoRA fine-tune of Qwen3-Embedding-8B; last-token pooling, 4096-d).
    # The card gives no query instruction, so queries get none. It asks for "- " before every document (an upstream
    # Qwen3-Embedding issue), so the options get it.
    "octen-8b": dict(hf="Octen/Octen-Embedding-8B", query_prefix="", option_prefix="- ", gpu=True),
    # 54 GB of bf16 weights: float32 (108 GB) does not fit an 80 GB H100, so this one runs in bfloat16.
    "harrier-27b": dict(hf="microsoft/harrier-oss-v1-27b", query_prefix=E.F2, option_prefix="", gpu=True,
                        dtype="bfloat16"),
}
# Matryoshka d = 256 views for the H3 ladder (same cache as the full model, truncated on read)
for _k in ["f2llm-v2-8b", "f2llm-v2-14b"]:
    BIG[f"{_k}-d256"] = dict(BIG[_k], truncate_dim=256, cache_as=_k)


def install() -> None:
    for k, v in BIG.items():
        E.ENCODERS.setdefault(k, dict(v))
