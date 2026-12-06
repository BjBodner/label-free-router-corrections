"""An6 (imbalance index from training labels) and An9 (MASSIVE accuracy gains reweighted to an even test prior).

Reads cached datasets only (HF_HUB_OFFLINE=1) and the stored per-query correctness arrays in results/phase1/.
Writes paper/data_an6_an9.json, which make_paper_numbers.py folds into numbers.json. Run from the repo root:

    set HF_HUB_OFFLINE=1 & C:/Users/user/.venvs/hubness/Scripts/python.exe paper/scripts/an6_an9.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from hubharness.data import load  # noqa: E402

OPEN5 = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
CORR = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "centring_inverted_softmax", "sinkhorn"]
out = {}
for name in ["clinc150", "banking77", "hwu64", "massive_en"]:
    d = load(name)
    K = len(d.options)
    tr = np.bincount([l for l in d.train_label if l >= 0], minlength=K)
    te = np.bincount(d.test_in_label, minlength=K)
    out[name] = {
        "train_max_over_mean": float(tr.max() / tr.mean()),
        "train_cv": float(tr.std() / tr.mean()),
        "test_max_over_mean": float(te.max() / te[te > 0].mean()),
        "test_cv": float(te[te > 0].std() / te[te > 0].mean()),
    }

# An9: MASSIVE, reweight each test query so that every intent with test queries carries equal total weight
d = load("massive_en")
y = np.asarray(d.test_in_label)
cnt = np.bincount(y)
w = 1.0 / cnt[y]
w = w / w.sum()
an9 = {}
for e in OPEN5:
    raw = np.load(ROOT / f"results/phase1/correct__{e}__massive_en__name_def__raw.npy").astype(float)
    assert len(raw) == len(y), (e, len(raw), len(y))
    for c in CORR:
        a = np.load(ROOT / f"results/phase1/correct__{e}__massive_en__name_def__{c}.npy").astype(float)
        an9.setdefault(c, {})[e] = {"natural": float((a - raw).mean() * 100), "even": float(((a - raw) * w).sum() * 100)}
out["an9_massive"] = an9
(ROOT / "paper" / "data_an6_an9.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "an9_massive"}, indent=1))
for c in CORR:
    nat = np.mean([an9[c][e]["natural"] for e in OPEN5])
    ev = np.mean([an9[c][e]["even"] for e in OPEN5])
    print(f"{c:28s} natural {nat:+.2f}  even-prior {ev:+.2f}")
