"""Phase 0: embed every dataset with every encoder and cache to disk, so later
phases are post-processing only. Query sets: test in-scope, test OOS, validation, and the
bank (5,000 unlabelled training utterances, seed BANK_SEED). Option sets: name, name_def,
name_long. Re-running is cheap: cached sets are skipped.

    python scripts/cache_embeddings.py [encoder ...] [--datasets=clinc150,banking77]
    python scripts/cache_embeddings.py [encoder ...] --train-pool   # Phase 3: rest of the training pool
    python scripts/cache_embeddings.py openai-large openai-small gemini --dry-run   # Arm A cost estimate, no calls
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import data as D                 # noqa: E402
from hubharness.encoders import ENCODERS, embed  # noqa: E402
from hubharness.options import CONDITIONS, option_texts  # noqa: E402
from hubharness.run import bank_indices, train_pool  # noqa: E402

BANK_SIZE, BANK_SEED = 5000, 0
# smallest first so partial runs are already useful
ORDER = ["bge-small", "modernbert", "bge-large", "e5-large", "gte-large"]
ARM_A = ["openai-large", "openai-small", "gemini"]


def text_sets(n: str):
    """(texts, role, tag) for every set cached for dataset n."""
    ds = D.load(n)
    for cond in CONDITIONS:
        yield option_texts(n, ds.options, cond), "option", f"{n}_opt_{cond}"
    yield ds.test_in_text, "query", f"{n}_test_in"
    if ds.test_oos_text:
        yield ds.test_oos_text, "query", f"{n}_test_oos"
    yield [t for t, l in zip(ds.val_text, ds.val_label) if l >= 0], "query", f"{n}_val_in"
    b = bank_indices(len(ds.train_text), BANK_SIZE, BANK_SEED)
    yield [ds.train_text[i] for i in b], "query", f"{n}_bank{BANK_SIZE}s{BANK_SEED}"


def dry_run(encoders, datasets, pool=False):
    from hubharness.api_embed import PRICE_PER_M, estimate_tokens
    total = 0.0
    for enc in encoders:
        spec = ENCODERS[enc]
        n_txt = n_tok = n_empty = 0
        for n in datasets:
            for texts, role, _ in text_sets(n):
                p = spec.query_prefix if role == "query" else spec.option_prefix
                n_txt += len(texts)
                n_tok += estimate_tokens([p + t for t in texts])
                n_empty += sum(not t.strip() for t in texts)
            if pool:   # Phase 3 pool: training utterances outside the bank
                ds = D.load(n)
                b = set(bank_indices(len(ds.train_text), BANK_SIZE, BANK_SEED).tolist())
                rest = [spec.query_prefix + t for i, t in enumerate(ds.train_text) if i not in b]
                n_txt += len(rest)
                n_tok += estimate_tokens(rest)
        usd = n_tok * PRICE_PER_M.get(spec.hf_id, 0) / 1e6
        total += usd
        print(f"{enc:14s} {spec.hf_id:24s} texts={n_txt:6d} ~tokens={n_tok:8d} "
              f"~USD={usd:.3f} empty_texts={n_empty}")
    print(f"total ~USD={total:.3f} (estimate; OpenAI reports exact usage in results/arm_a/costs.jsonl)")


def main(encoders, datasets=D.DATASETS, pool=False):
    for enc in encoders:
        for n in datasets:
            t0 = time.time()
            if pool:
                train_pool(enc, n, D.load(n), BANK_SIZE, BANK_SEED)
            else:
                for texts, role, tag in text_sets(n):
                    embed(enc, texts, role, tag)
            print(f"{enc} {n} cached in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    ds = [a.split("=", 1)[1].split(",") for a in args if a.startswith("--datasets=")]
    encs = [a for a in args if not a.startswith("--")]
    datasets = ds[0] if ds else D.DATASETS
    if "--dry-run" in args:
        dry_run(encs or ARM_A, datasets, pool="--train-pool" in args)
    else:
        main(encs or ORDER, datasets, pool="--train-pool" in args)
