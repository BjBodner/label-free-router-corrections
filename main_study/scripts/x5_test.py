"""EXPLORATORY X5 (research_notes/x5_baselines/DESIGN.md): kNN smoothing against LAME, label spreading and T3A
on the frozen test grid at K_max, name_def, 5 open encoders x 4 datasets. Embeddings are cached; no API calls.
Also the dedup check (bank minus exact and near-duplicate copies of test queries, as scripts/ext_dedup.py).

    python scripts/x5_test.py   ->  results/x5/rows.csv, correct/*.npy, summary.json
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubharness import corrections as C, corrections_ext as X, corrections_x5 as X5, data as D   # noqa: E402
from hubharness.encoders import embed                                                            # noqa: E402
from hubharness.options import option_texts                                                      # noqa: E402
from hubharness.run import bank_indices, evaluate_subset                                         # noqa: E402
from hubharness.splits import query_sets                                                         # noqa: E402
from hubharness.stats import holm                                                                # noqa: E402

OUT = ROOT / "results" / "x5"
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
NEAR = 0.95
PRIMARY = ["x5_lame", "x5_label_spreading", "x5_t3a"]
REF = "x_knn_smooth"


def norm(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def run():
    cfg = yaml.safe_load((ROOT / "configs" / "phase1.yaml").read_text())
    sel = json.loads((OUT / "selection.json").read_text())["chosen"]
    X.register({"knn_smooth": 0.5})
    base = X5.register(sel)
    corrs = ["raw", "centring_inverted_softmax", REF] + base
    (OUT / "correct").mkdir(parents=True, exist_ok=True)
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
            Qall = np.vstack([Qin, Qoos]) if Qoos is not None and len(Qoos) else Qin
            drop = exact | (np.max(B.astype(np.float32) @ Qall.astype(np.float32).T, axis=1) >= NEAR)
            for variant, Bv in [("full", B), ("dedup", B[~drop])]:
                for c in corrs if variant == "full" else ["raw", REF] + PRIMARY:
                    t0 = time.time()
                    r, keep, correct = evaluate_subset(Qin, gold, Qoos, O, Bv, idx, C.CORRECTIONS[c])
                    rows.append(dict(dataset=ds_name, encoder=enc, variant=variant, correction=c, K=len(idx),
                                     n_in=r["n_in"], n_bank=len(Bv), n_drop=int(drop.sum()), accuracy=r["accuracy"],
                                     oos_auroc=r.get("oos_auroc"), seconds=round(time.time() - t0, 2)))
                    if variant == "full":
                        np.save(OUT / "correct" / f"correct__{enc}__{ds_name}__name_def__{c}.npy", correct)
            print(f"[{ds_name} {enc}] done (dropped {int(drop.sum())} bank rows for dedup)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rows.csv", index=False)


def summary():
    df = pd.read_csv(OUT / "rows.csv")
    full = df[df.variant == "full"]
    # validity: raw equals Phase 1, kNN smoothing equals results/ext_test
    p1 = pd.read_csv(ROOT / "results" / "phase1" / "rows.csv")
    p1 = p1[(p1.option_text == "name_def") & (p1.K == p1.groupby("dataset").K.transform("max"))]
    et = pd.read_csv(ROOT / "results" / "ext_test" / "rows_merged.csv")
    et = et[(et.option_text == "name_def") & (et.K == et.groupby("dataset").K.transform("max"))]
    checks = {}
    for c, ref in [("raw", p1), ("centring_inverted_softmax", p1), (REF, et)]:
        m = full[full.correction == c].merge(ref[ref.correction == c], on=["dataset", "encoder"], suffixes=("", "_ref"))
        assert len(m) == 20, (c, len(m))
        checks[c] = float((m.accuracy - m.accuracy_ref).abs().max())
        assert checks[c] < 1e-12, f"{c} differs from the frozen run by {checks[c]}: run invalid"
    acc = full.pivot_table(index=["dataset", "encoder"], columns="correction", values="accuracy")
    res = {"validity_max_abs_diff": checks, "selection": json.loads((OUT / "selection.json").read_text())["chosen"],
           "n_pairs": int(len(acc))}
    for c in [c for c in acc.columns if c.startswith("x5_")] + [REF, "centring_inverted_softmax"]:
        d_raw, d_ref = acc[c] - acc["raw"], acc[c] - acc[REF]
        r = {"mean_gain_vs_raw_pts": round(float(d_raw.mean()) * 100, 2),
             "min_gain_vs_raw_pts": round(float(d_raw.min()) * 100, 2),
             "max_gain_vs_raw_pts": round(float(d_raw.max()) * 100, 2),
             "pairs_below_raw": int((d_raw < 0).sum()),
             "mean_diff_vs_knn_pts": round(float(d_ref.mean()) * 100, 2),
             "pairs_knn_ge": int((d_ref <= 0).sum()),
             "per_dataset_gain_vs_raw_pts": {k: round(float(v) * 100, 2) for k, v in d_raw.groupby(level=0).mean().items()},
             "massive_encoders_above_raw": int((d_raw.xs("massive_en", level=0) > 0).sum())}
        if c != REF:
            ps, signs = {}, {}
            for (ds, enc) in acc.index:
                a = np.load(OUT / "correct" / f"correct__{enc}__{ds}__name_def__{c}.npy")
                b = np.load(OUT / "correct" / f"correct__{enc}__{ds}__name_def__{REF}.npy")
                n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
                ps[(ds, enc)] = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                signs[(ds, enc)] = np.sign(n10 - n01)
            ph = holm(ps)
            r["vs_knn_sig_better"] = int(sum(ph[k] < 0.05 and signs[k] > 0 for k in ps))
            r["vs_knn_sig_worse"] = int(sum(ph[k] < 0.05 and signs[k] < 0 for k in ps))
        if "oos_auroc" in full and c in full.correction.values:
            r["clinc_oos_auroc_open"] = round(float(full[(full.dataset == "clinc150") & (full.correction == c)].oos_auroc.mean()), 4)
        res[c] = r
    dd = df[df.variant == "dedup"].pivot_table(index=["dataset", "encoder"], columns="correction", values="accuracy")
    res["dedup"] = {c: {"gain_vs_raw_pts": round(float((dd[c] - dd["raw"]).mean()) * 100, 2),
                        "share_of_full_gain_pct": round(100 * float((dd[c] - dd["raw"]).mean()) /
                                                        float((acc[c] - acc["raw"]).mean()), 0)}
                    for c in [REF] + PRIMARY}
    p = {c: res[c]["mean_gain_vs_raw_pts"] for c in [REF] + PRIMARY}
    res["predictions"] = {
        "X5-P1_knn_exceeds_t3a_by_ge1": bool(p[REF] - p["x5_t3a"] >= 1.0),
        "X5-P2_label_spreading_within_1": bool(abs(p["x5_label_spreading"] - p[REF]) <= 1.0),
        "X5-P3_lame_within_1.5": bool(abs(p["x5_lame"] - p[REF]) <= 1.5),
        "X5-P4_each_baseline_gains": bool(all(p[c] > 0 for c in PRIMARY)),
        "X5-P5_no_baseline_sig_better_gt5": bool(all(res[c]["vs_knn_sig_better"] <= 5 for c in PRIMARY)),
    }
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "run":
        run()
    summary()
