"""Synthetic full-grid smoke tests for the pre-registered verdict code (no embeddings needed)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
DS = {"clinc150": 150, "banking77": 77, "hwu64": 64, "massive_en": 60}
CORR = ["raw", "centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn",
        "centring_inverted_softmax"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_phase1_analysis_full_grid(tmp_path):
    A = _load("analyse")
    rng = np.random.default_rng(0)
    rows = []
    for d, kmax in DS.items():
        ks = [k for k in (8, 16, 32, 64) if k < kmax] + [kmax]
        for e in OPEN:
            for t in ("name", "name_def", "name_long"):
                for c in CORR:
                    for K in ks:
                        gain = 0 if c == "raw" else 0.002 * np.log(K) * (1 + CORR.index(c))
                        for s in range(1 if K == kmax else 3):
                            rows.append(dict(dataset=d, encoder=e, option_text=t, correction=c, K=K, subset=s,
                                             accuracy=0.8 - 0.02 * np.log(K) + gain,
                                             busiest_ratio=2.0 - 0.3 * (t != "name"), max_vs_true=2.0 - 0.3 * (t != "name")))
                    n = 300
                    np.save(tmp_path / f"correct__{e}__{d}__{t}__{c}.npy", rng.random(n) < 0.8 + 0.03 * (c != "raw"))
    pd.DataFrame(rows).to_csv(tmp_path / "rows.csv", index=False)
    A.main(tmp_path)
    import json
    v = json.loads((tmp_path / "analysis" / "verdicts.json").read_text())
    assert v["H1"]["supported"] is True and v["phase1_gate"]["GO"] is True
    assert v["H2"]["supported"] is True and v["H3"]["supported"] is True
    s = v["sensitivity_excluding_bge-large_clinc150"]
    assert "status" not in s and s["H1"]["supported"] is True

    # an incomplete grid withholds verdicts
    pd.DataFrame(rows).query("encoder != 'gte-large'").to_csv(tmp_path / "rows.csv", index=False)
    A.main(tmp_path)
    v = json.loads((tmp_path / "analysis" / "verdicts.json").read_text())
    assert v["H1"]["supported"] is None and "INCOMPLETE" in v["status"]


def test_phase2_and_phase3_verdicts_full_grid():
    P2, P3 = _load("phase2_harm"), _load("phase3")
    rows = []
    for d in DS:
        for e in OPEN:
            for c in CORR:
                r = dict(dataset=d, encoder=e, option_text="name_def", correction=c, K=DS[d],
                         accuracy=0.8 + 0.01 * CORR.index(c) * (c != "sinkhorn"), busiest_ratio=2 - 0.1 * CORR.index(c),
                         ece_ts=0.05, n_hub_err=50, conf_ratio=0.95, auroc_correct_vs_hub_err=0.6,
                         h4_auroc_lo=0.55, h4_auroc_hi=0.65)
                if d == "clinc150":
                    r.update(oos_auroc=0.9 + 0.01 * (c == "csls"), oos_absorbed=0.12, oos_absorbed_lo=0.1,
                             oos_absorbed_hi=0.14, auroc_gain=0.01, auroc_gain_p_holm=0.01 if c == "csls" else 0.5)
                rows.append(r)
    df = pd.DataFrame(rows)
    v = P2.verdicts(df)
    assert v["H4"]["supported"] is True and v["H5"]["supported"] is True and "status" not in v
    assert v["H6"]["per_encoder"]["bge-small"]["no_single_winner"] is True
    assert P2.verdicts(df[df.encoder != "e5-large"])["H4"]["supported"] is None
    sv = P2.verdicts(df, exclude=("bge-large", "clinc150"))
    assert "bge-large" not in sv["H5"]["per_encoder"] and sv["H5"]["n_required"] == 4

    pool = []
    for d in DS:
        for e in OPEN:
            for c in CORR[1:]:
                for size in (100, 300, 1000, 3000, 10000):
                    pool.append(dict(dataset=d, encoder=e, correction=c, pool=size, seed=0,
                                     gain=0.03 if c == "sinkhorn" else 0.03 * min(1, size / 1000)))
    vp = P3.verdict_pool(pd.DataFrame(pool))
    assert vp["supported"] is True
    only_ot = pd.DataFrame([r for r in pool if r["correction"] == "sinkhorn" or r["pool"] > 1000])
    assert P3.verdict_pool(only_ot)["supported"] is False     # Sinkhorn alone cannot satisfy H7a
