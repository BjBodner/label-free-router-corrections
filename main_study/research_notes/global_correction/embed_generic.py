"""EXPLORATORY (not part of the frozen pre-registration).

Build a small generic query corpus from datasets already in the local Hugging Face cache
(no download, no paid API) and embed it with each OPEN encoder, using the encoder's query
prefix exactly as hubharness.encoders.embed does. Also embeds a few content-free queries
(for a zero-traffic "content-free" option prior, after Zhao et al. 2021).

Corpus (GEN, 2,000 texts, seed 0; cut from 5,000 because the shared CPU was saturated):
  1,000 questions from google/boolq (train)             -- generic web-search questions
  1,000 user prompts from lmsys/toxic-chat (train, toxicchat0124), toxicity == 0 and
        jailbreaking == 0, mostly ASCII, 3-200 words, truncated to the first 24 words
None of these are intent-classification utterances, so GEN shares no domain with the four
study datasets.

Embeddings go to ~/.cache/hubness_global_correction/<encoder>/ (outside OneDrive and outside
the study's own cache, so the confirmatory run's cache is never touched).

    python research_notes/global_correction/embed_generic.py [enc1,enc2,...]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import hubharness.encoders as E  # noqa: E402

GC_CACHE = Path.home() / ".cache" / "hubness_global_correction"
OPEN = ["bge-small", "modernbert", "gte-large", "e5-large", "bge-large"]   # cheapest first
CONTENT_FREE = ["N/A", "", "[MASK]"]
SEED = 0
N_EACH = 1000


def build_corpus() -> list[str]:
    f = HERE / "generic_corpus.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))["texts"]
    from datasets import load_dataset
    rng = np.random.default_rng(SEED)
    bq = load_dataset("google/boolq")["train"]["question"]
    bq = [q.strip() for q in bq if 3 <= len(q.split()) <= 24]
    bq = [bq[i] for i in rng.choice(len(bq), N_EACH, replace=False)]
    tc = load_dataset("lmsys/toxic-chat", "toxicchat0124")["train"]
    keep = []
    for u, tox, jb in zip(tc["user_input"], tc["toxicity"], tc["jailbreaking"]):
        if tox or jb:
            continue
        u = " ".join(u.split())
        if not (3 <= len(u.split()) <= 200):
            continue
        if sum(c.isascii() for c in u) / len(u) < 0.97:
            continue
        keep.append(" ".join(u.split()[:24]))
    keep = sorted(set(keep))
    tcs = [keep[i] for i in rng.choice(len(keep), N_EACH, replace=False)]
    texts = bq + tcs
    f.write_text(json.dumps({
        "description": "GEN corpus for the exploratory global-correction study; see embed_generic.py",
        "sources": {"google/boolq train questions": len(bq),
                    "lmsys/toxic-chat toxicchat0124 train, non-toxic, non-jailbreak, <=24 words": len(tcs)},
        "seed": SEED, "texts": texts}, indent=0), encoding="utf-8")
    return texts


def main():
    import torch
    torch.set_num_threads(4)
    encs = sys.argv[1].split(",") if len(sys.argv) > 1 else OPEN
    texts = build_corpus()
    E.CACHE_DIR = GC_CACHE          # embed() reads the module global at call time
    for enc in encs:
        X = E.embed(enc, texts, "query", "generic2000")
        C = E.embed(enc, CONTENT_FREE, "query", "contentfree")
        print(enc, X.shape, C.shape, flush=True)


if __name__ == "__main__":
    main()
