"""Pre-registered BOUNDARY test on LEDGAR test (docs/ledgar_test_prereg.md).

The two bank-based contrasts that held on Web of Science test, predicted from LEDGAR dev NOT to help there:
  C1  kNN smoothing + prior vs the prior alone (raw + prior): equivalent to 0, i.e. the 95% CI lies inside (-2, +2) points
  C2  CSLS (k = 10) vs raw: below 0, i.e. the 95% CI lies below 0 and the exact McNemar p < 0.05
  M1  mechanism: for each API, the share of raw errors that land on the 10 most-picked options is lower on LEDGAR
      test than on WoS test (the same first 1,000 test queries of each)
Pooled over Jev 1.14, OpenAI Decisions and gemini-decision-1 (each query-API pair once; refusals dropped from both
arms). No API calls: reads cached scores.

    python scripts/ledgar_test_confirm.py --part dev    # rehearsal on the 600 LEDGAR dev queries (and WoS dev 0-1199 for M1)
    python scripts/ledgar_test_confirm.py --part test   # refuses unless the pre-registration is signed off and committed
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

PREREG = "docs/ledgar_test_prereg.md"
FROZEN = ["scripts/ledgar_test_confirm.py", "scripts/run_decision.py", "scripts/analyze_decision.py",
          "scripts/arm_b_imbalance.py", "hubopt/corrections.py", "hubopt/corrections_ext.py", "hubopt/stats.py",
          "hubopt/data.py", "hubopt/apis.py", "splits/ledgar.json", "splits/wos.json"]
MODELS = ["jev-1.14", "openai-decisions", "gemini-decision-1"]
METHODS = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY, **X.PRIOR_REGISTRY}
SEED = 20261119
TEST_N = 1000
EQ_MARGIN = 0.02       # C1 "approximately 0": the 95% CI inside (-2, +2) points
TOP_N = 10
OUT = ROOT / "results" / "ledgar_test"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(rel):
    return hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def require_signoff():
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


def scored(dataset, part, start, stop, cache=None):
    """Per API: correctness of each method and the raw picks, on queries [start, stop) of the seeded permutation."""
    AD, IMB = _load("analyze_decision"), _load("arm_b_imbalance")
    if cache is not None:
        AD.CACHE = Path(cache)
    ds = data.load(dataset)
    pi = IMB.train_prior(dataset, ds)
    want = np.random.default_rng(SEED).permutation(len(ds.parts[part].texts))[start:stop]
    out = {}
    for m in MODELS:
        L = {p: AD.load_part(m, p, dataset) for p in (part, "bank")}
        sel = np.isin(L[part]["idx"], want)
        idx, z = L[part]["idx"][sel], L[part]["z"][sel]
        if len(idx) < len(want):
            sys.exit(f"[stop] {m} {dataset}: only {len(idx)} of {len(want)} {part} queries cached")
        gold = ds.parts[part].labels[idx].astype(int)
        ok = np.isfinite(z).all(1) & (gold >= 0)
        T = float(L[part]["T"])
        Pq = softmax(z[ok] / T, axis=1)
        Pb = softmax(L["bank"]["z"][np.isfinite(L["bank"]["z"]).all(1)] / T, axis=1)
        r = {"n": int(ok.sum()), "refused": int((~ok).sum()), "gold": gold[ok], "K": z.shape[1], "qidx": idx[ok]}
        for c in ("raw", "raw+prior", "csls", "knn_smooth+prior"):
            S = METHODS[c](Pq, Pb, pi=pi) if c in X.NEEDS_PRIOR else METHODS[c](Pq, Pb)
            r[c] = np.asarray(S).argmax(1) == gold[ok]
            if c == "raw":
                r["pred"] = np.asarray(S).argmax(1)
        out[m] = r
    return out


def concentration(r):
    pred, gold, K = r["pred"], r["gold"], r["K"]
    err = pred != gold
    picks, true = np.bincount(pred, minlength=K), np.bincount(gold, minlength=K)
    top = np.argsort(-picks, kind="stable")[:TOP_N]
    over = np.flatnonzero(picks >= 2 * np.maximum(true, 1))
    return {"top10_err_share": float(np.isin(pred[err], top).mean()),
            "err_on_overpicked_share": float(np.isin(pred[err], over).mean()),
            "busiest_vs_true": float(picks.max() / max(true[picks.argmax()], 1)), "acc_raw": float(1 - err.mean())}


def contrast(R, base, meth):
    x = np.concatenate([R[m][base] for m in MODELS]).astype(float)
    y = np.concatenate([R[m][meth] for m in MODELS]).astype(float)
    bs = stats.paired_bootstrap(lambda v: v.mean(), x, y)
    mc = stats.mcnemar(x.astype(bool), y.astype(bool))
    row = {"baseline": base, "method": meth, "n_pairs": len(x), "acc_base": x.mean(), "acc_method": y.mean(),
           "diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"], "a_only": mc["a_only"], "b_only": mc["b_only"],
           "p_mcnemar": mc["p"]}
    for m in MODELS:
        d = stats.paired_bootstrap(lambda v: v.mean(), R[m][base].astype(float), R[m][meth].astype(float))
        row.update({f"{m}_diff": d["diff"], f"{m}_lo": d["lo"], f"{m}_hi": d["hi"], f"{m}_n": R[m]["n"],
                    f"{m}_refused": R[m]["refused"]})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["dev", "test"], required=True)
    a = ap.parse_args()
    if a.part == "test":
        require_signoff()
        led, wos = scored("ledgar", "test", 0, TEST_N), scored("wos", "test", 0, TEST_N)
    else:
        led, wos = scored("ledgar", "dev", 0, 600), scored("wos", "dev", 0, 1200)
    c1, c2 = contrast(led, "raw+prior", "knn_smooth+prior"), contrast(led, "raw", "csls")
    c1.update(id="C1", prediction="equivalent to 0 within +/-2 points",
              supported=bool(c1["lo"] > -EQ_MARGIN and c1["hi"] < EQ_MARGIN))
    c2.update(id="C2", prediction="below 0", supported=bool(c2["hi"] < 0 and c2["p_mcnemar"] < 0.05))
    mech = []
    for m in MODELS:
        cl, cw = concentration(led[m]), concentration(wos[m])
        mech.append({"model": m, **{f"ledgar_{k}": v for k, v in cl.items()}, **{f"wos_{k}": v for k, v in cw.items()}})
    mech = pd.DataFrame(mech)
    m1 = bool((mech.ledgar_top10_err_share < mech.wos_top10_err_share).all())
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "test" if a.part == "test" else "rehearsal_dev"
    pd.DataFrame([c1, c2]).to_csv(OUT / f"contrasts_{tag}.csv", index=False)
    mech.assign(M1_supported=m1).to_csv(OUT / f"mechanism_{tag}.csv", index=False)
    for r in (c1, c2):
        per = "  ".join(f"{m.split('-')[0]} {100 * r[f'{m}_diff']:+.1f}" for m in MODELS)
        print(f"{r['id']} {r['method']} vs {r['baseline']}: {100 * r['diff']:+.2f} [{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] "
              f"n={r['n_pairs']} p={r['p_mcnemar']:.2g}  predicted {r['prediction']} -> "
              f"{'SUPPORTED' if r['supported'] else 'not supported'}   ({per})")
    for r in mech.itertuples():
        print(f"M1 {r.model}: top-10 error share LEDGAR {r.ledgar_top10_err_share:.3f} vs WoS {r.wos_top10_err_share:.3f}")
    print(f"M1 -> {'SUPPORTED' if m1 else 'not supported'}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
