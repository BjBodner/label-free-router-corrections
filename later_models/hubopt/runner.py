"""Deterministic, config-driven grid runner. No LLM anywhere in this path.

grid = encoder x dataset x option_text x K x correction. Results go to
results/<name>/<config_sha12>/ with a manifest that records the config hash, split
hashes, embedding provenance, git commit and package versions.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import corrections as C
from . import data, encoders, metrics as M, stats

ROOT = Path(__file__).resolve().parents[1]


def config_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def subsets(K_full: int, K: int, n: int, seed: int) -> list[np.ndarray]:
    """Fixed option subsets per K. Seed list = seed + K, so adding K values never changes others."""
    if K >= K_full:
        return [np.arange(K_full)]
    rng = np.random.default_rng(seed + K)
    return [np.sort(rng.choice(K_full, K, replace=False)) for _ in range(n)]


def embed_dataset(cfg: dict, enc: str, ds: data.Dataset, variant: str) -> dict:
    tag = f"{ds.name}"
    # exploratory dev runs never encode test or test-OOS
    keep = set(ds.parts) if cfg.get("eval_part", "test") == "test" else {"bank", "dev", "dev_oos"}
    E = {p: encoders.encode(enc, part.texts, "query", f"{tag}__{p}") for p, part in ds.parts.items() if p in keep}
    E["options"] = encoders.encode(enc, data.option_texts(ds, variant), "option", f"{tag}__options_{variant}")
    return E


def run_cell(cfg: dict, enc: str, ds: data.Dataset, variant: str, E: dict, out_dir: Path) -> list[dict]:
    rows = []
    K_full = len(ds.option_names)
    part = cfg.get("eval_part", "test")            # "dev" for exploratory runs that must not touch test
    gold_all = ds.parts[part].labels
    corr_cfg = cfg["corrections"]
    for K in sorted(set(min(k, K_full) if k != "max" else K_full for k in cfg["K"])):
        subs = subsets(K_full, K, cfg["subsets_per_K"], cfg["seed"])
        per = {c: [] for c in corr_cfg}
        for sel in subs:
            mask = np.isin(gold_all, sel)
            remap = -np.ones(K_full, dtype=int)
            remap[sel] = np.arange(K)
            Q, gold = E[part][mask], remap[gold_all[mask]]
            O = E["options"][sel]
            for c, params in corr_cfg.items():
                S = C.apply(c, Q, O, E["bank"], **dict(params or {}))
                pred = S.argmax(1)
                hm = M.hub_metrics(pred, gold, K, cfg.get("hub_top", 10))
                per[c].append({"acc": M.accuracy(pred, gold), **{k: v for k, v in hm.items() if k != "hubs"}})
        for c, lst in per.items():
            df = pd.DataFrame(lst)
            row = {"encoder": enc, "dataset": ds.name, "option_text": variant, "K": K, "correction": c,
                   "n_subsets": len(lst), "acc": df.acc.mean(), "acc_sd": df.acc.std(ddof=1) if len(lst) > 1 else 0.0}
            for k in ["busiest_picks", "busiest_ratio", "max_pick_over_true", "top10_pick_over_true", "top_err_share", "pick_skew"]:
                row[k] = df[k].mean()
            rows.append(row)
        if K == K_full:
            rows_full = [r for r in rows if r["K"] == K_full and r["encoder"] == enc
                         and r["dataset"] == ds.name and r["option_text"] == variant]
            _full_k_extras(cfg, ds, E, variant, rows_full, out_dir, enc)
    rows += _pool_size_curve(cfg, enc, ds, variant, E)
    return rows


def _pool_size_curve(cfg, enc, ds, variant, E) -> list[dict]:
    """Phase 3 / H7: accuracy at max K when only the first n bank queries are available.

    Banks are nested prefixes of one fixed permutation (seeded), so each size contains
    the smaller ones. Each row carries gain_share = gain(n) / gain(full bank).
    """
    sizes = cfg.get("bank_sizes")
    if not sizes:
        return []
    part = cfg.get("eval_part", "test")
    gold = ds.parts[part].labels
    perm = np.random.default_rng(cfg["seed"] + 1).permutation(len(E["bank"]))
    raw_acc = M.accuracy((E[part] @ E["options"].T).argmax(1), gold)
    out = []
    for c, params in cfg["corrections"].items():
        full = M.accuracy(C.apply(c, E[part], E["options"], E["bank"], **dict(params or {})).argmax(1), gold)
        for n in sorted(sizes):
            B = E["bank"][perm[: min(n, len(perm))]]
            acc = M.accuracy(C.apply(c, E[part], E["options"], B, **dict(params or {})).argmax(1), gold)
            out.append({"encoder": enc, "dataset": ds.name, "option_text": variant, "K": len(ds.option_names),
                        "correction": c, "bank_size": len(B), "acc": acc,
                        "gain_share": (acc - raw_acc) / (full - raw_acc) if full != raw_acc else np.nan})
    return out


def _full_k_extras(cfg, ds, E, variant, rows_full, out_dir: Path, enc: str):
    """At K = max: OOS, calibration, H4, and paired tests against the baseline."""
    part = cfg.get("eval_part", "test")
    oos_part = "oos" if part == "test" else f"{part}_oos"
    O, B, gold = E["options"], E["bank"], ds.parts[part].labels
    dev_gold = ds.parts["dev"].labels
    correct, tests = {}, []
    for row in rows_full:
        c = row["correction"]
        params = dict(cfg["corrections"][c] or {})
        S = C.apply(c, E[part], O, B, **dict(params))
        pred = S.argmax(1)
        correct[c] = pred == gold
        hubs = M.hub_metrics(pred, gold, O.shape[0], cfg.get("hub_top", 10))["hubs"]
        if oos_part in E:
            row.update(M.oos_metrics(S, C.apply(c, E[oos_part], O, B, **dict(params)), hubs))
        # temperature is fitted on dev; when dev IS the evaluation part the ECE would be in-sample, so skip it
        T = M.fit_temperature(C.apply(c, E["dev"], O, B, **dict(params)), dev_gold) if part != "dev" else 1.0
        P = M.calibrated_probs(S, T)
        row.update({"temperature": T, "ece": M.ece(P, gold) if part != "dev" else float("nan"),
                    **M.hub_error_confidence(P, gold, hubs)})
    base = cfg.get("baseline", "raw")
    pv = {}
    for c in correct:
        if c == base:
            continue
        mc = stats.mcnemar(correct[base], correct[c])
        bs = stats.paired_bootstrap(lambda x: x.mean(), correct[base].astype(float), correct[c].astype(float),
                                    n=cfg.get("bootstrap", 1000), seed=cfg.get("statistic_seed", 0))
        pv[c] = mc["p"]
        tests.append({"encoder": enc, "dataset": ds.name, "option_text": variant, "K": O.shape[0],
                      "correction": c, "baseline": base, **mc, "gain": bs["diff"], "gain_lo": bs["lo"], "gain_hi": bs["hi"]})
    adj = stats.holm(pv) if pv else {}
    for t in tests:
        t["p_holm"] = adj[t["correction"]]
    np.savez_compressed(out_dir / f"correct__{enc}__{ds.name}__{variant}.npz", **correct)
    pd.DataFrame(tests).to_csv(out_dir / f"tests__{enc}__{ds.name}__{variant}.csv", index=False)


def _report_cell(cfg, rows, cell, enc, dname, variant, secs):
    """One progress line per finished cell: raw vs best correction at each K, and best so far."""
    from .progress import report
    df = pd.DataFrame([r for r in cell if "bank_size" not in r])
    parts = []
    for K, g in df.groupby("K"):
        raw = g[g.correction == cfg.get("baseline", "raw")].acc.iloc[0]
        b = g.loc[g.acc.idxmax()]
        parts.append(f"K={K}: raw {raw:.1%} -> {b.correction} {b.acc:.1%} ({(b.acc - raw) * 100:+.1f})")
    allr = pd.DataFrame([r for r in rows if "bank_size" not in r])
    mx = allr[allr.K == allr.groupby(["encoder", "dataset"]).K.transform("max")]
    best = mx.loc[mx.acc.idxmax()]
    report(cfg["name"], f"{enc} | {dname} | {variant} ({secs:.0f}s): " + "; ".join(parts)
           + f" || best so far at max K: {best.correction} {best.acc:.1%} ({best.encoder}, {best.dataset}, {best.option_text})")


def slopes(df: pd.DataFrame) -> pd.DataFrame:
    """Scaling slope: OLS of accuracy on log K per cell and correction (primary metric 2)."""
    out = []
    keys = ["encoder", "dataset", "option_text", "correction"]
    for k, g in df.groupby(keys):
        if g.K.nunique() > 1:
            b = np.polyfit(np.log(g.K.values), g.acc.values, 1)[0]
            out.append(dict(zip(keys, k), slope_per_logK=b))
    return pd.DataFrame(out)


def run(config_path: str | Path) -> Path:
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text())
    # Run id = config bytes + the encoder specs it uses, so a change to encoder defaults
    # (e.g. a query prefix) can never overwrite an earlier run's folder.
    enc_spec = json.dumps({e: encoders.ENCODERS[e] for e in cfg["encoders"]}, sort_keys=True)
    h = hashlib.sha256(config_path.read_bytes() + enc_spec.encode()).hexdigest()
    out_dir = ROOT / "results" / cfg["name"] / h[:12]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, split_hashes, emb_meta = [], {}, []
    for dname in cfg["datasets"]:
        ds = data.load(dname, bank_size=cfg["bank_size"], seed=cfg["seed"])
        split_hashes[dname] = json.loads((data.SPLITS / f"{dname}.json").read_text())["sha256"]
        for enc in cfg["encoders"]:
            for variant in cfg["option_text"]:
                E = embed_dataset(cfg, enc, ds, variant)
                cell = run_cell(cfg, enc, ds, variant, E, out_dir)
                rows += cell
                _report_cell(cfg, rows, cell, enc, dname, variant, time.time() - t0)
        emb_meta += [json.loads(p.read_text()) for p in sorted((encoders.CACHE).glob(f"*/{dname}__*.json"))]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cells.csv", index=False)
    slopes(df).to_csv(out_dir / "slopes.csv", index=False)
    import importlib.metadata as md
    (out_dir / "manifest.json").write_text(json.dumps({
        "config": str(config_path.relative_to(ROOT)), "config_sha256": config_hash(config_path), "run_sha256": h, "encoder_specs": json.loads(enc_spec), "git_commit": _git_commit(),
        "split_sha256": split_hashes, "embeddings": emb_meta, "finished": dt.datetime.now().isoformat(timespec="seconds"),
        "runtime_s": round(time.time() - t0, 1), "python": platform.python_version(),
        "packages": {p: md.version(p) for p in ["numpy", "scipy", "scikit-learn", "torch", "sentence-transformers"]},
    }, indent=1))
    (out_dir / config_path.name).write_bytes(config_path.read_bytes())
    return out_dir
