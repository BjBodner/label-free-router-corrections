"""EXPLORATORY robustness check: HWU64 <-> MASSIVE-en share a text source, so ~18-19% of one's
rehearsal-eval utterances occur verbatim in the other's bank (in-domain banks: ~0%). Re-run those
two transfer pairs with the verbatim duplicates (case/space-normalised) removed from the foreign
bank, and, as a size control, with the same number of random rows removed instead.

    python research_notes/transfer/run_dedup.py      -> results/dedup_rows.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as K
from hubharness import corrections as C
from predictors import norm_text
from run_matrix import CORRS, score


def main():
    rows = []
    pairs = [("massive_en", "hwu64"), ("hwu64", "massive_en")]
    for enc in K.OPEN_ENCODERS:
        for src, tgt in pairs:
            ev = {norm_text(t) for t in K.rehearsal_texts(tgt)}
            dup = np.array([norm_text(t) in ev for t in K.bank_texts(src)])
            Bk = K.bank(enc, src)
            _, (Q, y) = K.rehearsal_halves(enc, tgt)
            O = K.options(enc, tgt)
            rng = np.random.default_rng(K.POOL_SEED)
            rand_drop = np.zeros(len(Bk), bool)
            rand_drop[rng.choice(len(Bk), int(dup.sum()), replace=False)] = True
            for variant, B in [("full", Bk), ("dedup", Bk[~dup]), ("random_drop", Bk[~rand_drop])]:
                for cn in CORRS[1:]:
                    r, _ = score(C.CORRECTIONS[cn](Q, O, B), y, O.shape[0])
                    rows.append(dict(encoder=enc, source=src, target=tgt, variant=variant, n_bank=len(B),
                                     n_dup=int(dup.sum()), correction=cn, **r))
        print(enc, "done", flush=True)
    pd.DataFrame(rows).to_csv(K.OUT / "dedup_rows.csv", index=False)


if __name__ == "__main__":
    main()
