"""Which queries are scored, and which labelled queries are used for fitting.

mode="test"       the confirmatory setting: fit = labelled validation (temperature scaling
                  only), eval = test in-scope, oos = test OOS (CLINC150).
mode="rehearsal"  a dress rehearsal that never touches test data: the in-scope validation
                  queries are split in half with a fixed seed; fit = half A, eval = half B,
                  oos = validation OOS (CLINC150, 100 queries). Used to check the pipeline,
                  runtimes and analysis code before the pre-registration is frozen. Its
                  numbers are not results and are never reported as such.
"""
from __future__ import annotations

import numpy as np

from .encoders import embed

MODES = ("test", "rehearsal")
REHEARSAL_SEED = 20261201


def val_in(ds):
    t = [x for x, l in zip(ds.val_text, ds.val_label) if l >= 0]
    return t, np.asarray([l for l in ds.val_label if l >= 0])


def query_sets(enc: str, ds_name: str, ds, mode: str = "test") -> dict:
    """Returns dict(fit=(Q, labels), eval=(Q, labels), oos=Q or None)."""
    if mode not in MODES:
        raise ValueError(mode)
    vt, vl = val_in(ds)
    Qval = embed(enc, vt, "query", f"{ds_name}_val_in")
    if mode == "test":
        Qin = embed(enc, ds.test_in_text, "query", f"{ds_name}_test_in")
        Qoos = embed(enc, ds.test_oos_text, "query", f"{ds_name}_test_oos") if ds.test_oos_text else None
        return {"fit": (Qval, vl), "eval": (Qin, np.asarray(ds.test_in_label)), "oos": Qoos}
    perm = np.random.default_rng(REHEARSAL_SEED).permutation(len(vl))
    a, b = np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])
    voos = [x for x, l in zip(ds.val_text, ds.val_label) if l < 0]
    Qoos = embed(enc, voos, "query", f"{ds_name}_val_oos") if voos else None
    return {"fit": (Qval[a], vl[a]), "eval": (Qval[b], vl[b]), "oos": Qoos}
