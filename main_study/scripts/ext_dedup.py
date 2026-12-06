"""EXPLORATORY dedup check required by research_notes/extension/TEST_ADDENDUM.md ("Caveat to report").

kNN smoothing (and proto-refine) read the unlabelled bank. If the bank holds copies of test queries, the
gain overstates what fresh traffic would give. At K_max, name_def, 5 open encoders, test split:
  full         the frozen bank (must reproduce results/ext_test exactly)
  dedup        bank minus rows that are exact (case/space-normalised) copies of any test query, or whose
               max cosine to any test query is >= NEAR (near-duplicates; per encoder)
  random_drop  bank minus the same number of random rows (size control)

    python scripts/ext_dedup.py      -> results/ext_test/dedup_rows.csv, dedup_summary.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubharness import corrections as C, corrections_ext as X, data as D   # noqa: E402
from hubharness.encoders import embed                                      # noqa: E402
from hubharness.options import option_texts                                # noqa: E402
from hubharness.run import bank_indices, evaluate_subset                   # noqa: E402
from hubharness.splits import query_sets                                   # noqa: E402

OUT = ROOT / "results" / "ext_test"
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
CORRS = ["raw", "centring_inverted_softmax", "x_knn_smooth", "x_proto_refine"]
NEAR = 0.95
SEED = 20261203


def norm(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "phase1.yaml").read_text())
    X.register({"knn_smooth": 0.5, "proto_refine": 2.0})
    rows = []
    for ds_name in cfg["datasets"]:
        ds = D.load(ds_name)
        bt = [ds.train_text[i] for i in bank_indices(len(ds.train_text), cfg["bank_size"], cfg["bank_seed"])]
        test_norm = {norm(t) for t in list(ds.test_in_text) + list(ds.test_oos_text or [])}
        exact = np.array([norm(t) in test_norm for t in bt])
        idx = np.arange(len(ds.options))
        for enc in OPEN:
            qs = query_sets(enc, ds_name, ds, "test")
            (Qin, gold), Qoos = qs["eval"], qs["oos"]
            O = embed(enc, option_texts(ds_name, ds.options, "name_def"), "option", f"{ds_name}_opt_name_def")
            B = embed(enc, bt, "query", f"{ds_name}_bank{cfg['bank_size']}s{cfg['bank_seed']}")
            Qall = np.vstack([Qin, Qoos]) if Qoos is not None else Qin
            maxcos = np.max(B.astype(np.float32) @ Qall.astype(np.float32).T, axis=1)
            near = maxcos >= NEAR
            drop = exact | near
            rnd = np.zeros(len(B), bool)
            rnd[np.random.default_rng(SEED).choice(len(B), int(drop.sum()), replace=False)] = True
            for variant, Bv in [("full", B), ("dedup", B[~drop]), ("random_drop", B[~rnd])]:
                for c in CORRS:
                    r, _, _ = evaluate_subset(Qin, gold, Qoos, O, Bv, idx, C.CORRECTIONS[c])
                    rows.append(dict(dataset=ds_name, encoder=enc, variant=variant, correction=c,
                                     n_bank=len(Bv), n_exact=int(exact.sum()), n_near=int(near.sum()),
                                     n_drop=int(drop.sum()), accuracy=r["accuracy"], oos_auroc=r.get("oos_auroc")))
            print(f"[{ds_name} {enc}] exact {exact.sum()} near {near.sum()} drop {drop.sum()}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dedup_rows.csv", index=False)

    # check: full reproduces the frozen test run
    ref = pd.read_csv(OUT / "rows_merged.csv")
    ref = ref[(ref.option_text == "name_def") & ref.encoder.isin(OPEN) & ref.correction.isin(CORRS)]
    ref = ref[ref.K == ref.groupby("dataset").K.transform("max")]
    chk = df[df.variant == "full"].merge(ref, on=["dataset", "encoder", "correction"], suffixes=("", "_ref"))
    max_diff = float((chk.accuracy - chk.accuracy_ref).abs().max())

    acc = df.pivot_table(index=["dataset", "encoder", "variant"], columns="correction", values="accuracy")
    out = {"near_threshold": NEAR, "full_reproduces_test_max_diff": max_diff,
           "dropped_rows_per_dataset_mean": df[df.variant == "full"].groupby("dataset").n_drop.mean().to_dict(),
           "exact_rows_per_dataset": df[df.variant == "full"].groupby("dataset").n_exact.first().astype(int).to_dict()}
    for c in ["x_knn_smooth", "x_proto_refine"]:
        out[c] = {}
        for v in ["full", "dedup", "random_drop"]:
            a = acc.xs(v, level="variant")
            out[c][v] = {"gain_vs_raw_pts": round(float((a[c] - a["raw"]).mean()) * 100, 2),
                         "gain_vs_cIS_pts": round(float((a[c] - a["centring_inverted_softmax"]).mean()) * 100, 2),
                         "cells_ge_cIS": int(((a[c] - a["centring_inverted_softmax"]) >= 0).sum()),
                         "per_dataset_gain_vs_raw_pts": {d: round(float(x) * 100, 2) for d, x in
                                                         (a[c] - a["raw"]).groupby(level="dataset").mean().items()}}
    (OUT / "dedup_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
