"""EXPLORATORY: choose each new correction's value ONCE with the frozen selection rule
(scripts/select_hparams.py): CLINC150 validation (3,000 in-scope), K = 150, name options,
BGE-small + BGE-large, bank seed 0; highest mean accuracy, ties to the conservative value.

    python scripts/ext_select.py   ->  results/ext/selection.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import corrections as C          # noqa: E402
from hubharness import corrections_ext as X      # noqa: E402
from hubharness import data as D                 # noqa: E402
from hubharness.encoders import embed            # noqa: E402
from hubharness.options import option_texts      # noqa: E402
from hubharness.run import bank_indices          # noqa: E402

ENCODERS = ["bge-small", "bge-large"]


def main():
    ds = D.load("clinc150")
    lab = np.asarray(ds.val_label)
    keep = lab >= 0
    val_text = [t for t, k in zip(ds.val_text, keep) if k]
    gold = lab[keep]
    bank_text = [ds.train_text[i] for i in bank_indices(len(ds.train_text), 5000, 0)]
    table = {}
    for enc in ENCODERS:
        Q = embed(enc, val_text, "query", "clinc150_val_in")
        O = embed(enc, option_texts("clinc150", ds.options, "name"), "option", "clinc150_opt_name")
        B = embed(enc, bank_text, "query", "clinc150_bank5000s0")
        for ref in ["raw", "centring_inverted_softmax", "sinkhorn"]:
            table.setdefault(f"ref:{ref}", {})[enc] = float((C.CORRECTIONS[ref](Q, O, B).argmax(1) == gold).mean())
        for name, (hp, grid) in X.GRIDS.items():
            for v in grid:
                t0 = time.time()
                acc = float((X.with_value(name, v)(Q, O, B).argmax(1) == gold).mean())
                table.setdefault(f"{name}|{v}", {})[enc] = acc
                print(f"{enc:10s} {name:17s} {str(v):5s} {100 * acc:5.1f}  ({time.time() - t0:.1f}s)", flush=True)
    for k in table:
        table[k]["mean"] = float(np.mean([table[k][e] for e in ENCODERS]))
    chosen = {}
    for name, (hp, grid) in X.GRIDS.items():
        def key(v):
            tie = (v if name in X.CONSERVATIVE_IS_LARGER else -v) if v is not None else 0
            return (round(table[f"{name}|{v}"]["mean"], 6), tie)
        chosen[name] = max(grid, key=key)
    out = ROOT / "results" / "ext"
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps({"rule": __doc__, "table": table, "chosen": chosen}, indent=1))
    print("CHOSEN:", chosen)
    for k in ["ref:raw", "ref:centring_inverted_softmax", "ref:sinkhorn"] + [f"{n}|{v}" for n, v in chosen.items()]:
        print(f"{k:36s} mean {100 * table[k]['mean']:.2f}")


if __name__ == "__main__":
    main()
