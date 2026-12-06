"""Confirmatory test of the two Web of Science results R1 and R2 (docs/wos_test_prereg.md).

C1: kNN smoothing + prior beats the prior alone (raw + prior).   C2: CSLS beats raw.
Each is a paired comparison on the same queries, pooled over Jev 1.14, OpenAI Decisions and gemini-decision-1
(each query-API pair counted once; refused queries dropped from both arms). Supported = the paired-bootstrap 95% CI
lies above 0 AND the exact McNemar p, Holm-adjusted over {C1, C2}, is below 0.05. No API calls: reads cached scores.

    python scripts/wos_test_confirm.py --part dev    # rehearsal on dev 600-1199; must reproduce R1/R2 exactly
    python scripts/wos_test_confirm.py --part test   # refuses unless the pre-registration is signed off and committed

The test run also refuses if any frozen file differs from the SHA-256 recorded in the pre-registration.
"""
import argparse
import hashlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections as C, corrections_ext as X, data, stats  # noqa: E402

PREREG = "docs/wos_test_prereg.md"
FROZEN = ["scripts/wos_test_confirm.py", "scripts/analyze_decision.py", "scripts/arm_b_imbalance.py",
          "hubopt/corrections.py", "hubopt/corrections_ext.py", "hubopt/stats.py", "hubopt/data.py", "splits/wos.json"]
MODELS = ["jev-1.14", "openai-decisions", "gemini-decision-1"]
CONTRASTS = [("C1", "raw+prior", "knn_smooth+prior"), ("C2", "raw", "csls")]
METHODS = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY, **X.PRIOR_REGISTRY}
SEED = 20261119
TEST_N = 1000          # first 1000 of the seeded test permutation, as run_decision.py --test-n 1000 selects them
OUT = ROOT / "results" / "wos_test"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(rel):
    return hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def require_signoff():
    """Test may be read only after Benjy signs the pre-registration, it is committed unchanged, and the frozen code
    still matches the hashes it records."""
    try:
        committed = subprocess.run(["git", "show", f"HEAD:{PREREG}"], cwd=ROOT, capture_output=True, text=True,
                                   check=True, encoding="utf-8").stdout
    except subprocess.CalledProcessError:
        sys.exit(f"[refuse] {PREREG} is not committed")
    dirty = subprocess.run(["git", "status", "--porcelain", "--", PREREG, *FROZEN], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        sys.exit(f"[refuse] uncommitted changes to the pre-registration or frozen files:\n{dirty}")
    if not re.search(r"^Signed off: Benjy Bodner, 20\d\d-\d\d-\d\d\s*$", committed, re.M):
        sys.exit("[refuse] the committed pre-registration has no 'Signed off: Benjy Bodner, <date>' line")
    for rel in FROZEN:
        m = re.search(rf"`{re.escape(rel)}`\s*\|\s*`([0-9a-f]{{64}})`", committed)
        if not m:
            sys.exit(f"[refuse] no hash recorded for {rel}")
        if m.group(1) != sha256(rel):
            sys.exit(f"[refuse] {rel} changed since the pre-registration")


def query_ids(part, n_part, start, stop):
    return np.random.default_rng(SEED).permutation(n_part)[start:stop]


def correctness(part, start, stop):
    AD, IMB = _load("analyze_decision"), _load("arm_b_imbalance")
    ds = data.load("wos")
    pi = IMB.train_prior("wos", ds)
    want = query_ids(part, len(ds.parts[part].texts), start, stop)
    out = {}
    for m in MODELS:
        L = {p: AD.load_part(m, p, "wos") for p in (part, "bank")}
        sel = np.isin(L[part]["idx"], want)
        idx, z = L[part]["idx"][sel], L[part]["z"][sel]
        if len(idx) < len(want):
            sys.exit(f"[stop] {m}: only {len(idx)} of {len(want)} {part} queries cached")
        gold = ds.parts[part].labels[idx].astype(int)
        ok = np.isfinite(z).all(1) & (gold >= 0)
        T = float(L[part]["T"])
        Pq = softmax(z[ok] / T, axis=1)
        okb = np.isfinite(L["bank"]["z"]).all(1)
        Pb = softmax(L["bank"]["z"][okb] / T, axis=1)
        out[m] = {"n": int(ok.sum()), "refused": int((~ok).sum())}
        for c in ("raw", "raw+prior", "csls", "knn_smooth+prior"):
            S = METHODS[c](Pq, Pb, pi=pi) if c in X.NEEDS_PRIOR else METHODS[c](Pq, Pb)
            out[m][c] = np.asarray(S).argmax(1) == gold[ok]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["dev", "test"], required=True)
    a = ap.parse_args()
    if a.part == "test":
        require_signoff()
        start, stop = 0, TEST_N
    else:
        start, stop = 600, 1200      # the R1/R2 replication queries; a rehearsal that must match replication.csv
    R = correctness(a.part, start, stop)
    rows, pv = [], {}
    for cid, base, meth in CONTRASTS:
        x = np.concatenate([R[m][base] for m in MODELS]).astype(float)
        y = np.concatenate([R[m][meth] for m in MODELS]).astype(float)
        bs = stats.paired_bootstrap(lambda v: v.mean(), x, y)
        mc = stats.mcnemar(x.astype(bool), y.astype(bool))
        row = {"id": cid, "part": a.part, "baseline": base, "method": meth, "n_pairs": len(x),
               "acc_base": x.mean(), "acc_method": y.mean(), "diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"],
               "a_only": mc["a_only"], "b_only": mc["b_only"], "p_mcnemar": mc["p"]}
        for m in MODELS:  # secondary, descriptive
            d = stats.paired_bootstrap(lambda v: v.mean(), R[m][base].astype(float), R[m][meth].astype(float))
            row.update({f"{m}_diff": d["diff"], f"{m}_lo": d["lo"], f"{m}_hi": d["hi"], f"{m}_n": R[m]["n"],
                        f"{m}_refused": R[m]["refused"], f"{m}_acc_raw": R[m]["raw"].mean()})
        rows.append(row)
        pv[cid] = mc["p"]
    adj = stats.holm(pv)
    for r in rows:
        r["p_holm"] = adj[r["id"]]
        r["supported"] = bool(r["lo"] > 0 and r["p_holm"] < 0.05)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ("confirm_test.csv" if a.part == "test" else "rehearsal_dev.csv")
    pd.DataFrame(rows).to_csv(f, index=False)
    for r in rows:
        per = "  ".join(f"{m.split('-')[0]} {100 * r[f'{m}_diff']:+.1f}" for m in MODELS)
        print(f"{r['id']} {r['method']} vs {r['baseline']}: {100 * r['diff']:+.2f} [{100 * r['lo']:+.2f}, "
              f"{100 * r['hi']:+.2f}] n={r['n_pairs']} p_holm={r['p_holm']:.2g} -> "
              f"{'SUPPORTED' if r['supported'] else 'not supported'}   ({per})")
    print(f"-> {f}")


if __name__ == "__main__":
    main()
