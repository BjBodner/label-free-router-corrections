"""Choose the few correction hyperparameters ONCE, on the CLINC150 validation split
(3,000 in-scope queries; never the test split), and print the values to freeze in
hubharness/corrections.py and PREREGISTRATION.md section 4.

Selection rule (pre-declared): for each hyperparameter, the grid value with the highest
mean K = 150 validation accuracy over BGE-small and BGE-large (name options, bank seed 0,
5,000 unlabelled training utterances). Ties go to the smaller value.

    python scripts/select_hparams.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import corrections as C          # noqa: E402
from hubharness import data as D                 # noqa: E402
from hubharness.encoders import embed            # noqa: E402
from hubharness.options import option_texts      # noqa: E402
from hubharness.run import bank_indices          # noqa: E402

GRID_C = [0.5, 0.75, 1.0, 1.25, 1.5]
GRID_EPS = [0.1, 1.0, 10.0, 100.0]
ENCODERS = ["bge-small", "bge-large"]
BANK_SEED = 0


def main():
    ds = D.load("clinc150")
    lab = np.asarray(ds.val_label)
    keep = lab >= 0
    val_text = [t for t, k in zip(ds.val_text, keep) if k]
    gold = lab[keep]
    b = bank_indices(len(ds.train_text), 5000, BANK_SEED)
    bank_text = [ds.train_text[i] for i in b]
    cands = {
        **{f"inverted_softmax|c={c}": (lambda q, o, bk, c=c: C.inverted_softmax(q, o, bk, c=c)) for c in GRID_C},
        **{f"centring_inverted_softmax|c={c}": (lambda q, o, bk, c=c: C.centring_inverted_softmax(q, o, bk, c=c)) for c in GRID_C},
        **{f"sinkhorn|c={c}": (lambda q, o, bk, c=c: C.sinkhorn(q, o, bk, c=c)) for c in GRID_C},
        **{f"whitening|eps={e}": (lambda q, o, bk, e=e: C.whitening(q, o, bk, eps=e)) for e in GRID_EPS},
    }
    acc = {k: [] for k in cands}
    for enc in ENCODERS:
        Q = embed(enc, val_text, "query", "clinc150_val_in")
        O = embed(enc, option_texts("clinc150", ds.options, "name"), "option", "clinc150_opt_name")
        B = embed(enc, bank_text, "query", f"clinc150_bank5000s{BANK_SEED}")
        for k, fn in cands.items():
            acc[k].append(float((fn(Q, O, B).argmax(1) == gold).mean()))
    table = {k: {"per_encoder": dict(zip(ENCODERS, v)), "mean": float(np.mean(v))} for k, v in acc.items()}
    chosen = {}
    for corr in ["inverted_softmax", "centring_inverted_softmax", "sinkhorn", "whitening"]:
        rows = [(k, table[k]["mean"]) for k in table if k.startswith(corr + "|")]
        best = max(rows, key=lambda r: (round(r[1], 6), -float(r[0].split("=")[1])))
        chosen[corr] = best[0].split("|")[1]
    out = ROOT / "results" / "phase0_hparams"
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps({"rule": __doc__, "table": table, "chosen": chosen}, indent=1))
    for k, v in table.items():
        print(f"{k:38s} " + "  ".join(f"{e} {100*a:.1f}" for e, a in v["per_encoder"].items()) + f"  mean {100*v['mean']:.2f}")
    print("CHOSEN:", chosen)


if __name__ == "__main__":
    main()
