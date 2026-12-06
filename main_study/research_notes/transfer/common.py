"""EXPLORATORY (not pre-registered): shared helpers for the cross-dataset transfer study.

Imports hubharness read-only. Uses VALIDATION data only, through the rehearsal split
(hubharness/splits.py: in-scope validation halved with REHEARSAL_SEED; half A = "fit",
half B = "eval"). Never reads test embeddings. Never computes an embedding: every
embedding must already be in HUBNESS_CACHE, otherwise MissingCache is raised.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import data as D                       # noqa: E402
from hubharness.encoders import ENCODERS, CACHE_DIR, _key, embed  # noqa: E402
from hubharness.options import option_texts            # noqa: E402
from hubharness.run import bank_indices                # noqa: E402
from hubharness.splits import REHEARSAL_SEED, val_in   # noqa: E402

OUT = HERE / "results"
OPEN_ENCODERS = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
DATASETS = list(D.DATASETS)
SHORT = {"clinc150": "CLINC", "banking77": "BANK", "hwu64": "HWU", "massive_en": "MASSIVE"}
BANK_SIZE, BANK_SEED = 5000, 0
OPT_COND = "name_def"
POOL_SEED = 20261201          # exploratory seed for the pooled banks (not a frozen value)


class MissingCache(RuntimeError):
    pass


def cached(enc: str, texts: list[str], role: str, tag: str) -> np.ndarray:
    """embed() but refuse to compute: raise if the cache file is absent."""
    spec = ENCODERS[enc]
    prefix = spec.query_prefix if role == "query" else spec.option_prefix
    f = CACHE_DIR / spec.name / f"{tag}__{role}__{_key(spec, texts, prefix)}.npy"
    if not f.exists():
        raise MissingCache(str(f))
    return embed(enc, texts, role, tag)


def bank_texts(ds_name: str) -> list[str]:
    ds = D.load(ds_name)
    return [ds.train_text[i] for i in bank_indices(len(ds.train_text), BANK_SIZE, BANK_SEED)]


def bank(enc: str, ds_name: str) -> np.ndarray:
    return cached(enc, bank_texts(ds_name), "query", f"{ds_name}_bank{BANK_SIZE}s{BANK_SEED}")


def options(enc: str, ds_name: str) -> np.ndarray:
    ds = D.load(ds_name)
    return cached(enc, option_texts(ds_name, ds.options, OPT_COND), "option", f"{ds_name}_opt_{OPT_COND}")


def rehearsal_halves(enc: str, ds_name: str):
    """(Q_fit, y_fit), (Q_eval, y_eval) exactly as hubharness.splits.query_sets(mode='rehearsal'),
    minus the OOS queries (not needed here; avoids embedding CLINC val OOS for 4 encoders)."""
    ds = D.load(ds_name)
    vt, vl = val_in(ds)
    Q = cached(enc, vt, "query", f"{ds_name}_val_in")
    perm = np.random.default_rng(REHEARSAL_SEED).permutation(len(vl))
    a, b = np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])
    return (Q[a], vl[a]), (Q[b], vl[b])


def rehearsal_texts(ds_name: str):
    ds = D.load(ds_name)
    vt, vl = val_in(ds)
    perm = np.random.default_rng(REHEARSAL_SEED).permutation(len(vl))
    return [vt[i] for i in np.sort(perm[len(perm) // 2:])]


def pooled_bank(banks: dict, sources: list[str], seed_offset: int) -> np.ndarray:
    """5,000 rows drawn without replacement, in (near-)equal shares, from the named source banks."""
    rng = np.random.default_rng(POOL_SEED + seed_offset)
    shares = np.full(len(sources), BANK_SIZE // len(sources))
    shares[: BANK_SIZE - shares.sum()] += 1
    parts = [banks[s][np.sort(rng.choice(len(banks[s]), n, replace=False))] for s, n in zip(sources, shares)]
    return np.vstack(parts)


def conc_primary(ds_name: str) -> str:
    """Pre-registered concentration metric per dataset (PREREGISTRATION.md section 4)."""
    return "busiest_ratio" if ds_name in ("clinc150", "banking77") else "max_vs_true"
