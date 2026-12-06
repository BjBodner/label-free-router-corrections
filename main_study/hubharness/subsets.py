"""Pre-registered K-subset lists.

For each dataset and each K < K_max we draw N_SUBSETS random option subsets with a
fixed seed derived from (MASTER_SEED, dataset, K). At K = K_max there is one subset:
the full option set. The lists are written to prereg/ksubsets/<dataset>.json and
committed before Phase 1 runs; runs read the file, never regenerate it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MASTER_SEED = 20261130
N_SUBSETS = 30
PHASE1_KS = [8, 16, 32, 64]          # plus K_max of each dataset
PILOT_KS = [8, 32, 75]               # plus 150, CLINC150 pilot grid

ROOT = Path(__file__).resolve().parents[1]
SUBSET_DIR = ROOT / "prereg" / "ksubsets"


def seed_for(dataset: str, K: int) -> int:
    h = hashlib.sha256(f"{MASTER_SEED}|{dataset}|{K}".encode()).hexdigest()
    return int(h[:8], 16)


def make_subsets(dataset: str, option_names: list[str], ks: list[int]) -> dict:
    names = sorted(option_names)
    kmax = len(names)
    out = {"dataset": dataset, "master_seed": MASTER_SEED, "n_subsets": N_SUBSETS,
           "k_max": kmax, "subsets": {}}
    for K in sorted(set(k for k in ks if k < kmax)):
        rng = np.random.default_rng(seed_for(dataset, K))
        out["subsets"][str(K)] = [sorted(rng.choice(names, K, replace=False).tolist())
                                  for _ in range(N_SUBSETS)]
    out["subsets"][str(kmax)] = [names]
    return out


def write_subsets(dataset: str, option_names: list[str], ks: list[int], overwrite=False) -> Path:
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    f = SUBSET_DIR / f"{dataset}.json"
    if f.exists() and not overwrite:
        raise FileExistsError(f"{f} is frozen; refuse to overwrite")
    f.write_text(json.dumps(make_subsets(dataset, option_names, ks), indent=0))
    return f


def load_subsets(dataset: str) -> dict[int, list[list[str]]]:
    d = json.loads((SUBSET_DIR / f"{dataset}.json").read_text())
    return {int(k): v for k, v in d["subsets"].items()}
