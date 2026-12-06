"""EXPLORATORY: the K-grid on the extension datasets (research_notes/extension/DESIGN.md section 8).

Runs the frozen grid runner (hubharness.run.run) unchanged, with the extension datasets installed
(hubharness/data_ext.py) and all frozen + new corrections (values from results/ext/selection.json).
Test split; hyperparameters were chosen on CLINC150 validation only; predictions P1-P3 were written
before any run. One (dataset, encoder) per part, resumable.

    python scripts/ext_datasets.py run <dataset> <encoder>
    python scripts/ext_datasets.py summary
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
from hubharness import data_ext as DX            # noqa: E402

OUT = ROOT / "results" / "ext_datasets"
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
BANK = {"mtop_en": 5000, "jobbert_esco": 3000, "jobbert_esco_bal": 3000}
TEXTS = ["name", "name_def"]
BALANCE_ASSUMING = ["inverted_softmax", "centring_inverted_softmax", "sinkhorn"]


def config(ds):
    cfg = yaml.safe_load((ROOT / "configs" / "phase1.yaml").read_text())
    sel = json.loads((ROOT / "results" / "ext" / "selection.json").read_text())["chosen"]
    new = X.register(sel)
    cfg.update(mode="test", run_name="ext_datasets", datasets=[ds], bank_size=BANK[ds], bank_seed=0,
               option_text=TEXTS, corrections=list(cfg["corrections"]) + new)
    cfg.pop("ks", None)
    return cfg


def run(ds, enc):
    DX.install()
    from hubharness.run import run as run_grid
    d = OUT / "parts" / ds / enc
    if (d / "rows.csv").exists():
        print(f"{ds} {enc}: done earlier", flush=True)
        return
    run_grid({**config(ds), "encoders": [enc]}, d)


def summary():
    df = pd.concat([pd.read_csv(p) for p in sorted((OUT / "parts").glob("*/*/rows.csv"))])
    df.to_csv(OUT / "rows.csv", index=False)
    s = df.groupby(["dataset", "encoder", "option_text", "correction", "K"]).accuracy.mean().reset_index()
    raw = s[s.correction == "raw"].rename(columns={"accuracy": "raw"}).drop(columns="correction")
    s = s.merge(raw, on=["dataset", "encoder", "option_text", "K"])
    s["gain"] = s.accuracy - s.raw
    s.to_csv(OUT / "gains.csv", index=False)
    out = {}
    for ds, g in s[s.option_text == "name_def"].groupby("dataset"):
        kmax = g.K.max()
        at = g[g.K == kmax].pivot_table(index="encoder", columns="correction", values="gain")
        best_by_k = g[g.correction != "raw"].groupby(["encoder", "K"]).gain.max().unstack()
        out[ds] = {
            "K_max": int(kmax),
            "mean_gain_at_kmax": (at.mean() * 100).round(2).sort_values(ascending=False).to_dict(),
            "best_gain_by_K_mean_over_encoders": (best_by_k.mean() * 100).round(2).to_dict(),
            "P1_best_gain_grows_with_K_encoders": int(((best_by_k.diff(axis=1).iloc[:, 1:] > -0.003).all(axis=1)
                                                       & (best_by_k.iloc[:, -1] > best_by_k.iloc[:, 0])).sum()),
            "P2_balance_assuming_below_raw": {c: int((at[c] < 0).sum()) for c in BALANCE_ASSUMING if c in at},
            "P2_centring_above_raw": int((at["centring"] > 0).sum()) if "centring" in at else None,
            "n_encoders": int(len(at)),
        }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        summary()
