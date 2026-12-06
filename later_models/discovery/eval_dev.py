"""Sealed dev evaluator for the discovery sidecar.

    python discovery/eval_dev.py <candidate.py> [--seedset A|B]

Prints ONE JSON line. The LLM never sees this file's internals or any data file: the
driver calls it as a separate process and passes only the summary back via memory.md.
It reads only discovery/data/*.npz (dev queries, bank, options of the discovery
partition). Test splits and held-out datasets/encoders are never exported there.

Guards (from the reward-hacking literature: hide the scorer, check invariants, run twice,
flag implausibly fast runs):
  * static AST check: only numpy / scipy.special / math imports; no file, network,
    process, eval/exec, dunder access or global state;
  * the candidate runs in a child process with a wall-clock timeout;
  * output must be a finite (n, K) array; the run is repeated and must be identical;
  * the protected harness outside the EVOLVE-BLOCK must hash to the seed's hash.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ALLOWED_IMPORTS = {"numpy", "scipy", "scipy.special", "math"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
                   "globals", "locals", "vars", "getattr", "setattr", "delattr", "memoryview"}
SEEDSETS = {"A": 1000, "B": 2000}
BLOCK_RE = re.compile(r"# EVOLVE-BLOCK-START.*?# EVOLVE-BLOCK-END", re.S)


def protected_hash(src: str) -> str:
    return hashlib.sha256(BLOCK_RE.sub("<BLOCK>", src).encode()).hexdigest()


def static_check(src: str) -> str | None:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return f"syntax: {e}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(m not in ALLOWED_IMPORTS for m in mods):
                return f"import not allowed: {mods}"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"name not allowed: {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"dunder attribute: {node.attr}"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return "global state not allowed"
    return None


def _child(src: str, jobs: list, q):
    try:
        ns: dict = {}
        exec(compile(src, "candidate", "exec"), ns)  # noqa: S102 - static_check ran first
        outs = [ns["score"](Q, O, B) for Q, O, B in jobs]
        q.put(("ok", [np.asarray(o, dtype=np.float64) for o in outs]))
    except Exception as e:  # report, never raise
        q.put(("error", f"{type(e).__name__}: {e}"[:300]))


def run_sandboxed(src: str, jobs: list, timeout: float):
    q = mp.Queue()
    p = mp.Process(target=_child, args=(src, jobs, q))
    p.start()
    try:  # read before join: a child blocked on a full pipe would otherwise never exit
        res = q.get(timeout=timeout)
    except Exception:
        res = ("timeout", None)
    p.join(5)
    if p.is_alive():
        p.kill()
    return res


def units(seedset: str, Ks: list, n_sub: int):
    """Fixed evaluation units: (partition file, K, subset) with a seed per seed set."""
    out = []
    for f in sorted(DATA.glob("*.npz")):
        z = np.load(f)
        K_full = z["O"].shape[0]
        rng = np.random.default_rng(SEEDSETS[seedset])
        for K in Ks:
            K = K_full if K == "max" else min(K, K_full)
            for _ in range(1 if K == K_full else n_sub):
                sel = np.arange(K_full) if K == K_full else np.sort(rng.choice(K_full, K, replace=False))
                out.append((f.stem, K, sel))
    return out


def evaluate(cand: Path, seedset: str = "A", Ks=(32, "max"), n_sub: int = 5, timeout: float = 120.0) -> dict:
    src = cand.read_text(encoding="utf-8")
    res = {"candidate": cand.name, "sha256": hashlib.sha256(src.encode()).hexdigest(), "seedset": seedset}
    seed_src = (HERE / "seed_candidate.py").read_text(encoding="utf-8")
    if protected_hash(src) != protected_hash(seed_src):
        return {**res, "status": "rejected", "reason": "edited outside EVOLVE-BLOCK"}
    err = static_check(BLOCK_RE.search(src).group(0) if BLOCK_RE.search(src) else src)
    if err:
        return {**res, "status": "rejected", "reason": err}
    data = {f.stem: np.load(f) for f in sorted(DATA.glob("*.npz"))}
    us = units(seedset, list(Ks), n_sub)
    jobs, golds = [], []
    for stem, K, sel in us:
        z = data[stem]
        mask = np.isin(z["y_dev"], sel)
        remap = -np.ones(z["O"].shape[0], dtype=int)
        remap[sel] = np.arange(len(sel))
        jobs.append((z["Q_dev"][mask], z["O"][sel], z["B"]))
        golds.append(remap[z["y_dev"][mask]])
    t0 = time.time()
    st1, out1 = run_sandboxed(src, jobs, timeout)
    dt1 = time.time() - t0
    if st1 != "ok":
        return {**res, "status": st1, "reason": out1}
    st2, out2 = run_sandboxed(src, jobs, timeout)
    if st2 != "ok" or any(not np.array_equal(a, b) for a, b in zip(out1, out2)):
        return {**res, "status": "rejected", "reason": "non-deterministic"}
    # Non-transductive check: a query scored alone must get the same row as in the batch.
    Q0, O0, B0 = jobs[0]
    singles = [(Q0[i:i + 1], O0, B0) for i in range(min(3, len(Q0)))]
    st3, out3 = run_sandboxed(src, singles, timeout)
    if st3 != "ok" or any(not np.allclose(o[0], out1[0][i], atol=1e-6) for i, o in enumerate(out3)):
        return {**res, "status": "rejected", "reason": "transductive: depends on other test queries"}
    accs, ratios, unit_ids = [], [], []
    for (stem, K, sel), (Q, O, B), S, g in zip(us, jobs, out1, golds):
        if S.shape != (len(Q), len(O)) or not np.isfinite(S).all():
            return {**res, "status": "rejected", "reason": f"bad output shape/values {S.shape}"}
        pred = S.argmax(1)
        counts = np.bincount(pred, minlength=len(O))
        accs.append(float((pred == g).mean()))
        ratios.append(float(counts.max() / np.bincount(g, minlength=len(O)).mean()))
        unit_ids.append(f"{stem}|K{K}")
    accs = np.array(accs)
    maxk = np.array([u.endswith(f"K{data[u.split('|')[0]]['O'].shape[0]}") for u in unit_ids])
    return {**res, "status": "ok",
            "fitness": float(accs[maxk].mean()),          # pre-declared: mean dev accuracy at max K
            "acc_all_units": float(accs.mean()),
            "busiest_ratio_maxK": float(np.array(ratios)[maxk].mean()),
            "unit_acc": accs.round(6).tolist(), "eval_s": round(dt1, 2),
            "flag_fast": dt1 < 0.05}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--seedset", default="A", choices=list(SEEDSETS))
    a = ap.parse_args()
    print(json.dumps(evaluate(a.candidate, a.seedset)))
