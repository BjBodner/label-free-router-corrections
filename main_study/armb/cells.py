"""Deterministic Arm B cells (research_notes/arm_b/DESIGN.md section 3).

A cell is (dataset, K, subset). Each holds its option names (frozen K-subsets), in-scope test queries with their
gold option index, OOS test queries (CLINC150 only) and bank rows from the frozen 5,000-query bank.
Every item carries a stable key; per-call random option IDs are derived from it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from hubharness.data import load
from hubharness.options import option_texts
from hubharness.run import bank_indices
from hubharness.subsets import load_subsets

SEED = 20261201
BANK_SIZE, BANK_SEED = 5000, 0
N_OOS = 300
N_FULL_IN = 1000
PLAN = {  # dataset -> [(K, n_subsets, bank_n)]
    "clinc150": [(8, 3, 500), (32, 3, 500), (150, 1, 1000)],
    "massive_en": [(8, 3, 500), (60, 1, 1000)],
}
DRIFT = ("clinc150", 32, 0, 200)   # re-scored at the end of each model's run


@dataclass
class Item:
    key: str          # role:index, unique within a cell
    role: str         # in | oos | bank
    text: str
    gold: int         # option position in the cell, -1 for OOS and bank


@dataclass
class Cell:
    dataset: str
    K: int
    subset: int
    options: list[str]          # intent names, in cell order
    descriptions: list[str]     # name_def texts, same order
    items: list[Item]

    @property
    def name(self) -> str:
        return f"{self.dataset}__K{self.K}__s{self.subset}"


def stable_int(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def option_ids(cell: Cell, item_key: str) -> list[str]:
    """Fresh random 8-hex-character ID per option and per call; unique within the call."""
    rng = np.random.default_rng(stable_int("armb-ids", cell.name, item_key))
    ids: list[str] = []
    seen = set()
    while len(ids) < cell.K:
        x = f"{int(rng.integers(0, 2**32)):08x}"
        if x not in seen:
            seen.add(x)
            ids.append(x)
    return ids


def call_order(cell: Cell, item_key: str) -> np.ndarray:
    """Random option order sent to APIs that keep the order (OpenAI); Gemini sorts by ID anyway."""
    return np.random.default_rng(stable_int("armb-order", cell.name, item_key)).permutation(cell.K)


def build_cells(datasets=("clinc150", "massive_en")) -> list[Cell]:
    cells = []
    for d in datasets:
        ds = load(d)
        subsets = load_subsets(d)
        rng = np.random.default_rng(stable_int(SEED, d))
        bank_all = bank_indices(len(ds.train_text), BANK_SIZE, BANK_SEED)
        bank_perm = bank_all[rng.permutation(len(bank_all))]
        oos_idx = rng.choice(len(ds.test_oos_text), N_OOS, replace=False) if ds.test_oos_text else np.array([], int)
        test_lab = np.asarray(ds.test_in_label)
        for K, n_sub, bank_n in PLAN[d]:
            for s in range(n_sub):
                names = subsets[K][s]
                pos = {ds.options.index(n): i for i, n in enumerate(names)}
                in_idx = np.flatnonzero(np.isin(test_lab, list(pos)))
                if K == max(subsets) and len(in_idx) > N_FULL_IN:
                    in_idx = np.sort(np.random.default_rng(stable_int(SEED, d, K, "in")).choice(in_idx, N_FULL_IN, replace=False))
                items = [Item(f"in:{i}", "in", ds.test_in_text[i], pos[test_lab[i]]) for i in in_idx]
                items += [Item(f"oos:{i}", "oos", ds.test_oos_text[i], -1) for i in oos_idx]
                items += [Item(f"bank:{i}", "bank", ds.train_text[i], -1) for i in bank_perm[:bank_n]]
                cells.append(Cell(d, K, s, list(names), option_texts(d, list(names), "name_def"), items))
    return cells


def drift_cell(cells: list[Cell]) -> Cell:
    d, K, s, n = DRIFT
    c = next(c for c in cells if (c.dataset, c.K, c.subset) == (d, K, s))
    probe = [it for it in c.items if it.role == "in"][:n]
    return Cell(c.dataset, c.K, c.subset, c.options, c.descriptions, probe)
