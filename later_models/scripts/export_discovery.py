"""Write the discovery partition: dev queries, dev labels, options and bank ONLY.

    python scripts/export_discovery.py discovery/discovery.yaml          # real data
    python scripts/export_discovery.py discovery/discovery.yaml --synthetic

Test splits, OOS sets and held-out datasets/encoders are never written to discovery/data/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "discovery" / "data"


def synthetic():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_core import make_fixture
    for seed in (1, 2):
        Q, O, B, y = make_fixture(K=40, d=64, n_per=30, m=3000, seed=seed, noise=1.6, pull=0.9)
        np.savez_compressed(OUT / f"synthetic{seed}__fixture.npz", Q_dev=Q, y_dev=y, O=O, B=B)


def real(cfg):
    from hubopt import data, encoders
    for dname in cfg["partition"]["datasets"]:
        ds = data.load(dname)
        for enc in cfg["partition"]["encoders"]:
            E = {p: encoders.encode(enc, ds.parts[p].texts, "query", f"{dname}__{p}") for p in ("dev", "bank")}
            O = encoders.encode(enc, data.option_texts(ds, "name"), "option", f"{dname}__options_name")
            np.savez_compressed(OUT / f"{dname}__{enc}.npz", Q_dev=E["dev"], y_dev=ds.parts["dev"].labels, O=O, B=E["bank"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.npz"):
        f.unlink()
    synthetic() if a.synthetic else real(yaml.safe_load(a.config.read_text()))
    print(sorted(p.name for p in OUT.glob("*.npz")))
