"""EXPLORATORY X5 (research_notes/x5_baselines/DESIGN.md): choose each baseline's value ONCE with the frozen
selection rule (as scripts/ext_select.py): CLINC150 validation (3,000 in-scope), K = 150, name options,
BGE-small + BGE-large, bank seed 0; highest mean accuracy, ties to the conservative value. Both bases.

    python scripts/x5_select.py   ->  results/x5/selection.json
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
from hubharness import corrections_x5 as X5      # noqa: E402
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
        for ref in ["raw", "centring_inverted_softmax"]:
            table.setdefault(f"ref:{ref}", {})[enc] = float((C.CORRECTIONS[ref](Q, O, B).argmax(1) == gold).mean())
        table.setdefault("ref:knn_smooth|0.5", {})[enc] = float(
            (X.with_value("knn_smooth", 0.5)(Q, O, B).argmax(1) == gold).mean())
        for base in ["cis", "raw"]:
            for name, (hp, grid) in X5.GRIDS.items():
                for v in grid:
                    t0 = time.time()
                    acc = float((X5.with_value(name, v, base)(Q, O, B).argmax(1) == gold).mean())
                    table.setdefault(f"{base}:{name}|{v}", {})[enc] = acc
                    print(f"{enc:10s} {base:3s} {name:16s} {str(v):5s} {100 * acc:5.1f}  ({time.time() - t0:.1f}s)",
                          flush=True)
    for k in table:
        table[k]["mean"] = float(np.mean([table[k][e] for e in ENCODERS]))
    chosen = {}
    for base in ["cis", "raw"]:
        chosen[base] = {}
        for name, (hp, grid) in X5.GRIDS.items():
            def key(v):
                vv = 1e9 if (name == "t3a" and v == -1) else v
                tie = vv if name in X5.CONSERVATIVE_IS_LARGER else -vv
                return (round(table[f"{base}:{name}|{v}"]["mean"], 6), tie)
            chosen[base][name] = max(grid, key=key)
    out = ROOT / "results" / "x5"
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps({"rule": __doc__, "table": table, "chosen": chosen}, indent=1))
    print("CHOSEN:", chosen)
    for k in sorted(table):
        print(f"{k:36s} mean {100 * table[k]['mean']:.2f}")


if __name__ == "__main__":
    main()
