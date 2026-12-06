"""Pre-registered re-score of the WoS test confirmation (docs/wos_rescore_prereg.md).

The same 1,000 WoS test queries and the same 300 bank queries, re-sent to the same three APIs at least two weeks after
the original call (2026-12-03), with fresh API responses (HUBOPT_CACHE_EPOCH=rescore1) written to a separate decision
cache (HUBOPT_DECISION_CACHE=cache/decision_rescore1). Then C1 and C2 are recomputed exactly as in
scripts/wos_test_confirm.py.

  S1  the pooled C1 difference on the re-score is within +/-1.0 point of the original (+2.20)
Secondary (descriptive): C2 against its original (+2.30); whether C1 and C2 still meet the original decision rule;
per API, the share of queries whose raw pick changed, and raw accuracy then and now.

    python scripts/wos_rescore.py            # refuses unless signed off, committed, unchanged and on/after 2026-12-17
"""
import datetime as dt
import hashlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import stats  # noqa: E402

PREREG = "docs/wos_rescore_prereg.md"
FROZEN = ["scripts/wos_rescore.py", "scripts/ledgar_test_confirm.py", "scripts/wos_test_confirm.py",
          "scripts/run_decision.py", "scripts/analyze_decision.py", "scripts/arm_b_imbalance.py",
          "hubopt/corrections.py", "hubopt/corrections_ext.py", "hubopt/stats.py", "hubopt/data.py", "hubopt/apis.py",
          "splits/wos.json"]
NOT_BEFORE = dt.date(2026, 12, 17)
EPOCH = "rescore1"
RESCORE_CACHE = ROOT / "cache" / "decision_rescore1"
ORIGINAL = {"C1": 0.02203, "C2": 0.02303}     # results/wos_test/confirm_test.csv, rounded to 1e-5 (checked at run time)
TOL = 0.01
OUT = ROOT / "results" / "wos_rescore"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(rel):
    return hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def require_ready():
    """Calls and analysis only after Benjy signs the pre-registration, it is committed unchanged, the frozen code
    matches its hashes, and the date is on or after NOT_BEFORE."""
    if dt.date.today() < NOT_BEFORE:
        sys.exit(f"[refuse] the re-score may not run before {NOT_BEFORE} (today {dt.date.today()})")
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


def main():
    require_ready()
    LTC = _load("ledgar_test_confirm")
    orig = pd.read_csv(ROOT / "results/wos_test/confirm_test.csv").set_index("id")
    for k, v in ORIGINAL.items():
        assert abs(orig.loc[k, "diff"] - v) < 1e-5, (k, orig.loc[k, "diff"])
    old = LTC.scored("wos", "test", 0, 1000)
    new = LTC.scored("wos", "test", 0, 1000, cache=RESCORE_CACHE)
    rows = []
    for cid, base, meth in (("C1", "raw+prior", "knn_smooth+prior"), ("C2", "raw", "csls")):
        r = LTC.contrast(new, base, meth)
        r.update(id=cid, original_diff=orig.loc[cid, "diff"], original_lo=orig.loc[cid, "lo"],
                 original_hi=orig.loc[cid, "hi"], change=r["diff"] - orig.loc[cid, "diff"])
        rows.append(r)
    adj = stats.holm({r["id"]: r["p_mcnemar"] for r in rows})
    for r in rows:
        r["p_holm"] = adj[r["id"]]
        r["meets_original_rule"] = bool(r["lo"] > 0 and r["p_holm"] < 0.05)
    c1 = rows[0]
    s1 = abs(c1["change"]) <= TOL
    drift = []
    for m in LTC.MODELS:
        # align on query: both caches hold the same selection; compare raw picks where both answered
        o, n = old[m], new[m]
        common, io, inn = np.intersect1d(o["qidx"], n["qidx"], return_indices=True)
        drift.append({"model": m, "n_common": len(common), "raw_pick_changed": float((o["pred"][io] != n["pred"][inn]).mean()),
                      "acc_raw_original": float(o["raw"].mean()), "acc_raw_rescore": float(n["raw"].mean()),
                      "n_original": o["n"], "n_rescore": n["n"], "refused_rescore": n["refused"]})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(S1_supported=s1).to_csv(OUT / "rescore.csv", index=False)
    pd.DataFrame(drift).to_csv(OUT / "drift.csv", index=False)
    for r in rows:
        print(f"{r['id']}: re-score {100 * r['diff']:+.2f} [{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] vs original "
              f"{100 * r['original_diff']:+.2f} (change {100 * r['change']:+.2f}); meets original rule: {r['meets_original_rule']}")
    print(f"S1 (|C1 change| <= 1.0 point) -> {'SUPPORTED' if s1 else 'not supported'}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
