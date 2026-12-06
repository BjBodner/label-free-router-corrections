"""EXPLORATORY screen of the new corrections on the REHEARSAL split (validation; never test).
See research_notes/extension/DESIGN.md section 4 for the pre-declared bar.

    python scripts/ext_screen.py run [encoder ...]   # one encoder per call is resumable
    python scripts/ext_screen.py summary             # -> results/ext_rehearsal/screen.json + screen.csv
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

OUT = ROOT / "results" / "ext_rehearsal"
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
REF = "centring_inverted_softmax"


def config():
    cfg = yaml.safe_load((ROOT / "configs" / "phase1.yaml").read_text())
    sel = json.loads((ROOT / "results" / "ext" / "selection.json").read_text())["chosen"]
    new = X.register(sel)
    cfg.update(mode="rehearsal", run_name="ext_rehearsal", option_text=["name_def"], ks=[8, 32],
               corrections=list(cfg["corrections"]) + new)
    return cfg


def run(encoders):
    from hubharness.run import run as run_grid
    cfg = config()
    for enc in encoders:
        d = OUT / "parts" / enc
        if (d / "rows.csv").exists():
            print(f"{enc}: done earlier", flush=True)
            continue
        run_grid({**cfg, "encoders": [enc]}, d)


def summary():
    df = pd.concat([pd.read_csv(p) for p in sorted((OUT / "parts").glob("*/rows.csv"))])
    kmax = df.groupby("dataset").K.transform("max")
    m = df[df.K == kmax].groupby(["dataset", "encoder", "correction"]).agg(
        accuracy=("accuracy", "mean"), oos_auroc=("oos_auroc", "mean") if "oos_auroc" in df else ("accuracy", "size")
    ).reset_index()
    piv = m.pivot_table(index=["dataset", "encoder"], columns="correction", values="accuracy")
    n_cells = len(piv)
    res = {}
    for c in piv.columns:
        d_ref, d_raw = piv[c] - piv[REF], piv[c] - piv["raw"]
        oos = m[(m.dataset == "clinc150") & (m.correction == c)].oos_auroc.mean() if "oos_auroc" in m else np.nan
        oos_ref = m[(m.dataset == "clinc150") & (m.correction == REF)].oos_auroc.mean() if "oos_auroc" in m else np.nan
        res[c] = {"mean_gain_vs_raw": float(d_raw.mean()), "mean_gain_vs_cIS": float(d_ref.mean()),
                  "cells_ge_cIS": int((d_ref >= 0).sum()), "cells_below_raw": int((d_raw < 0).sum()),
                  "clinc_oos_auroc": float(oos), "n_cells": n_cells,
                  "promising": bool(c.startswith("x_") and n_cells == 20 and d_ref.mean() >= 0.005
                                    and (d_ref >= 0).sum() >= 12 and oos >= oos_ref - 0.01)}
    sk = res.get("sinkhorn")
    for c, r in res.items():
        if c.startswith("x_") and sk and not r["promising"]:
            r["promising_vs_sinkhorn"] = bool(r["mean_gain_vs_raw"] >= sk["mean_gain_vs_raw"]
                                              and r["cells_below_raw"] < sk["cells_below_raw"])
    tab = pd.DataFrame(res).T.sort_values("mean_gain_vs_raw", ascending=False)
    tab.to_csv(OUT / "screen.csv")
    (OUT / "screen.json").write_text(json.dumps({"bar": "DESIGN.md section 4", "split": "rehearsal (validation)",
                                                 "results": res}, indent=1, default=float))
    print(tab.round(4).to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "summary"
    run(sys.argv[2:] or OPEN) if what == "run" else summary()
