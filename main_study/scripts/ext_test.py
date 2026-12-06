"""EXPLORATORY follow-up: the two screened corrections on the frozen Phase 1 test grid
(research_notes/extension/TEST_ADDENDUM.md). Embeddings are all cached; no API calls.

    python scripts/ext_test.py run <encoder>
    python scripts/ext_test.py summary
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import corrections_ext as X      # noqa: E402

OUT = ROOT / "results" / "ext_test"
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
NEW = {"knn_smooth": 0.5, "proto_refine": 2.0}


def config():
    cfg = yaml.safe_load((ROOT / "configs" / "phase1.yaml").read_text())
    sel = json.loads((ROOT / "results" / "ext" / "selection.json").read_text())["chosen"]
    assert all(sel[k] == v for k, v in NEW.items()), sel
    new = X.register({k: sel[k] for k in NEW})
    cfg.update(mode="test", run_name="ext_test", option_text=["name_def"], corrections=["raw"] + new)
    return cfg


def run(enc):
    from hubharness.run import run as run_grid
    d = OUT / "parts" / enc
    if (d / "rows.csv").exists():
        print(f"{enc}: done earlier", flush=True)
        return
    run_grid({**config(), "encoders": [enc]}, d)


def summary():
    from hubharness.stats import holm
    from scipy.stats import binomtest
    new = pd.concat([pd.read_csv(p) for p in sorted((OUT / "parts").glob("*/rows.csv"))])
    p1 = pd.read_csv(ROOT / "results" / "phase1" / "rows.csv")
    p1 = p1[p1.option_text == "name_def"]
    key = ["dataset", "encoder", "option_text", "K", "subset"]
    chk = new[new.correction == "raw"].merge(p1[p1.correction == "raw"], on=key, suffixes=("", "_p1"))
    max_diff = float((chk.accuracy - chk.accuracy_p1).abs().max())
    assert max_diff < 1e-12, f"raw differs from Phase 1 by {max_diff}: run invalid"
    df = pd.concat([p1, new[new.correction != "raw"]])
    df.to_csv(OUT / "rows_merged.csv", index=False)
    kmax = df.groupby("dataset").K.transform("max")
    acc = df[df.K == kmax].pivot_table(index=["dataset", "encoder"], columns="correction", values="accuracy")
    res = {"raw_identical_to_phase1": True, "max_raw_diff": max_diff}
    ph1 = ROOT / "results" / "phase1"
    for c in ["x_" + k for k in NEW]:
        o = acc.loc[acc.index.get_level_values(1).isin(OPEN)]
        d_cis, d_raw = o[c] - o["centring_inverted_softmax"], o[c] - o["raw"]
        tests = {}
        for ref in ["centring_inverted_softmax", "raw"]:
            ps = []
            for (ds, enc) in o.index:
                a = np.load(OUT / "parts" / enc / f"correct__{enc}__{ds}__name_def__{c}.npy")
                b = np.load(ph1 / f"correct__{enc}__{ds}__name_def__{ref}.npy")
                n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
                ps.append(binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
            hd = holm(dict(enumerate(ps)))
            ph = np.array([hd[i] for i in range(len(ps))])
            tests[ref] = {"sig_better": int(((ph < 0.05) & (np.sign(d_cis if ref != "raw" else d_raw).values > 0)).sum()),
                          "sig_worse": int(((ph < 0.05) & (np.sign(d_cis if ref != "raw" else d_raw).values < 0)).sum())}
        mass = d_raw[d_raw.index.get_level_values(0) == "massive_en"]
        res[c] = {
            "R1_mean_gain_vs_cIS_pts": round(float(d_cis.mean()) * 100, 2), "R1_cells_ge_cIS": int((d_cis >= 0).sum()),
            "R1_met": bool(d_cis.mean() > 0 and (d_cis >= 0).sum() >= 12),
            "mean_gain_vs_raw_pts": round(float(d_raw.mean()) * 100, 2), "cells_below_raw": int((d_raw < 0).sum()),
            "R2_massive_encoders_above_raw": int((mass > 0).sum()), "R2_met": bool((mass > 0).sum() >= 3),
            "mcnemar_holm": tests,
            "per_dataset_gain_vs_raw_pts": (d_raw.groupby(level=0).mean() * 100).round(2).to_dict(),
            "api_mean_gain_vs_raw_pts": round(float((acc[c] - acc["raw"])[~acc.index.get_level_values(1).isin(OPEN)].mean()) * 100, 2),
        }
    if "oos_auroc" in df:
        oo = df[(df.K == kmax) & (df.dataset == "clinc150") & df.encoder.isin(OPEN)].groupby("correction").oos_auroc.mean()
        res["R3_clinc_oos_auroc_open"] = oo.round(4).to_dict()
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else summary()
