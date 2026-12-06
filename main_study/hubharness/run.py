"""Config-driven grid runner: encoder x dataset x option text x K x correction.

    python -m hubharness.run configs/phase1.yaml [--rehearsal] [--encoders=a,b]

Writes results/<run_name>/rows.csv (one row per encoder, dataset, option text, K,
subset, correction) and results/<run_name>/perquery_<...>.npz with per-query
correctness at K_max (for McNemar / bootstrap in the analysis script).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import corrections as C
from . import data as D
from . import metrics as M
from .encoders import ENCODERS, embed
from .options import option_texts
from .splits import query_sets
from .subsets import load_subsets, make_subsets

ROOT = Path(__file__).resolve().parents[1]


def bank_indices(n_train: int, size: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(n_train, size, replace=False))


def train_pool(enc: str, ds_name: str, ds, bank_size: int = 5000, bank_seed: int = 0) -> np.ndarray:
    """Embeddings of every training utterance (the Phase 3 pool), in train order. Reuses the
    cached bank rows and embeds only the rest (tag <ds>_train_rest)."""
    b = bank_indices(len(ds.train_text), bank_size, bank_seed)
    rest = np.setdiff1d(np.arange(len(ds.train_text)), b)
    Bk = embed(enc, [ds.train_text[i] for i in b], "query", f"{ds_name}_bank{bank_size}s{bank_seed}")
    R = embed(enc, [ds.train_text[i] for i in rest], "query", f"{ds_name}_train_rest")
    P = np.empty((len(ds.train_text), Bk.shape[1]), dtype=np.float32)
    P[b], P[rest] = Bk, R
    return P


def evaluate_subset(Qin, gold_in, Qoos, O_all, bank, idx, corr_fn):
    """Score one option subset. idx: indices into O_all. Returns metrics, per-query arrays."""
    K = len(idx)
    remap = -np.ones(O_all.shape[0], dtype=int)
    remap[idx] = np.arange(K)
    keep = remap[gold_in] >= 0
    q, g = Qin[keep], remap[gold_in[keep]]
    O = O_all[idx]
    # In-scope and OOS queries are decided in ONE batch (matters only for the transductive
    # Sinkhorn correction; the others score each query against the bank alone).
    has_oos = Qoos is not None and len(Qoos)
    s_all = corr_fn(np.vstack([q, Qoos]) if has_oos else q, O, bank)
    s_in, s_oos = s_all[: len(q)], s_all[len(q):]
    pred = s_in.argmax(axis=1)
    row = {"K": K, "n_in": int(len(g)), "accuracy": M.accuracy(pred, g)}
    conc = M.concentration(pred, g, K)
    row.update({k: v for k, v in conc.items() if k != "top_options"})
    if has_oos:
        row.update(M.oos_metrics(s_in, s_oos, conc["top_options"]))
    return row, keep, pred == g


def run(cfg: dict, out_dir: Path, subsets_override=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    corrs = cfg["corrections"]
    for ds_name in cfg["datasets"]:
        ds = D.load(ds_name)
        bidx = bank_indices(len(ds.train_text), cfg["bank_size"], cfg["bank_seed"])
        bank_texts = [ds.train_text[i] for i in bidx]
        if subsets_override is not None:
            subsets = subsets_override(ds)
        else:
            subsets = load_subsets(ds_name)
        ks = cfg.get("ks")
        for enc in cfg["encoders"]:
            qs = query_sets(enc, ds_name, ds, cfg.get("mode", "test"))
            (Qin, gold), Qoos = qs["eval"], qs["oos"]
            B = embed(enc, bank_texts, "query", f"{ds_name}_bank{cfg['bank_size']}s{cfg['bank_seed']}")
            for cond in cfg["option_text"]:
                texts = option_texts(ds_name, ds.options, cond)
                O = embed(enc, texts, "option", f"{ds_name}_opt_{cond}")
                name_to_i = {n: i for i, n in enumerate(ds.options)}
                for K, sets in sorted(subsets.items()):
                    if ks and K not in ks and K != len(ds.options):
                        continue
                    for si, names in enumerate(sets):
                        idx = np.array([name_to_i[n] for n in names])
                        for cname in corrs:
                            t0 = time.time()
                            row, keep, correct = evaluate_subset(Qin, gold, Qoos, O, B, idx, C.CORRECTIONS[cname])
                            row.update(encoder=enc, dataset=ds_name, option_text=cond, subset=si,
                                       correction=cname, seconds=round(time.time() - t0, 3))
                            rows.append(row)
                            if K == len(ds.options):
                                np.save(out_dir / f"correct__{enc}__{ds_name}__{cond}__{cname}.npy", correct)
                print(f"[{ds_name} {enc} {cond}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "rows.csv", index=False)
    (out_dir / "run_meta.json").write_text(json.dumps({
        "config": cfg, "python": sys.version, "platform": platform.platform(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "encoder", "option_text", "correction", "K"]
    num = [c for c in df.columns if c not in keys + ["subset"] and df[c].dtype != object]
    return df.groupby(keys)[num].mean().reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rehearsal", action="store_true",
                    help="score half of the validation split instead of test (see hubharness/splits.py)")
    ap.add_argument("--encoders", default=None, help="comma-separated subset of the config's encoders")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.rehearsal:
        cfg["mode"], cfg["run_name"] = "rehearsal", cfg["run_name"] + "_rehearsal"
    if a.encoders:
        cfg["encoders"] = [e for e in cfg["encoders"] if e in a.encoders.split(",")]
    out = Path(a.out) if a.out else ROOT / "results" / cfg["run_name"]
    df = run(cfg, out)
    s = summarise(df)
    s.to_csv(out / "summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
