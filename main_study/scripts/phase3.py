"""Pre-registered Phase 3: fixes under deployment constraints (K_max, name_def options).

    python scripts/phase3.py configs/phase3.yaml [pool|online|coldstart|all] [--rehearsal] [--encoders=a,b]

pool       H7a  pool-size curve: banks of 100, 300, 1,000, 3,000, 10,000 unlabelled training
                utterances (capped at the training pool), 5 seeded draws per size below the cap.
online     H7b  EMA corrections (hubharness/online.py) against the static bank on a stationary
                and a drifting query-mix stream (8,000 queries, 5 stream seeds).
coldstart       10 options get no traffic: their training utterances are dropped from the bank
                (labels are used only to simulate this). Descriptive; reports the new options'
                recall, their pick share against their true share, and the old options' accuracy.
Writes results/phase3[_rehearsal]/{pool,online,coldstart}.csv and verdicts.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import corrections as C          # noqa: E402
from hubharness import data as D                 # noqa: E402
from hubharness import online as ON              # noqa: E402
from hubharness.encoders import embed            # noqa: E402
from hubharness.options import option_texts      # noqa: E402
from hubharness.run import bank_indices, train_pool  # noqa: E402
from hubharness.splits import query_sets         # noqa: E402
from hubharness.subsets import MASTER_SEED       # noqa: E402

OPEN_ENCODERS = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
H7_FRACTION, H7_MAX_POOL = 0.8, 1000
H7B_TOL = 0.005
TIE = 1e-12
# Sinkhorn is transductive: its batch is the pool plus every query being decided, so its gain
# barely depends on the pool size. It is reported in the pool curve but cannot satisfy H7a.
H7A_EXCLUDED = {"sinkhorn"}
SENSITIVITY_CELL = ("bge-large", "clinc150")


def _grid(df, exclude):
    need = {(e, d) for e in OPEN_ENCODERS for d in DATASETS} - ({exclude} if exclude else set())
    if exclude:
        df = df[~((df.encoder == exclude[0]) & (df.dataset == exclude[1]))]
    return df, need, sorted(need - set(zip(df.encoder, df.dataset)))


def _str_seed(s: str) -> int:   # stable across processes (Python's hash() is salted)
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def cells(cfg, mode):
    for ds_name in cfg["datasets"]:
        ds = D.load(ds_name)
        for enc in cfg["encoders"]:
            qs = query_sets(enc, ds_name, ds, mode)
            Q, y = qs["eval"]
            O = embed(enc, option_texts(ds_name, ds.options, cfg["option_text"]), "option",
                      f"{ds_name}_opt_{cfg['option_text']}")
            yield ds_name, ds, enc, Q, y, O


def static_bank(cfg, enc, ds_name, ds):
    b = bank_indices(len(ds.train_text), cfg["bank_size"], cfg["bank_seed"])
    return b, embed(enc, [ds.train_text[i] for i in b], "query", f"{ds_name}_bank{cfg['bank_size']}s{cfg['bank_seed']}")


def run_pool(cfg, mode):
    rows = []
    for ds_name, ds, enc, Q, y, O in cells(cfg, mode):
        t0 = time.time()
        P = train_pool(enc, ds_name, ds, cfg["bank_size"], cfg["bank_seed"])
        n = len(P)
        raw = float((C.raw(Q, O, None).argmax(1) == y).mean())
        for size in cfg["pool_sizes"]:
            full = size >= n
            for seed in range(1 if full else cfg["pool_seeds"]):
                idx = np.arange(n) if full else np.sort(
                    np.random.default_rng([MASTER_SEED, _str_seed(ds_name), size, seed]).choice(n, size, replace=False))
                B = P[idx]
                for c in cfg["corrections"]:
                    acc = float((C.CORRECTIONS[c](Q, O, B).argmax(1) == y).mean())
                    rows.append(dict(dataset=ds_name, encoder=enc, correction=c, pool=min(size, n),
                                     pool_requested=size, seed=seed, accuracy=acc, raw=raw, gain=acc - raw))
        print(f"[pool {ds_name} {enc}] {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def run_online(cfg, mode):
    rows = []
    for ds_name, ds, enc, Q, y, O in cells(cfg, mode):
        t0 = time.time()
        _, B = static_bank(cfg, enc, ds_name, ds)
        K = len(ds.options)
        static_pred = {c: C.CORRECTIONS[c](Q, O, B).argmax(1) for c in ON.ONLINE}
        raw_pred = C.raw(Q, O, B).argmax(1)
        for kind in ("stationary", "drift"):
            for seed in range(cfg["stream_seeds"]):
                idx, seg = ON.make_stream(y, K, kind, int(np.random.default_rng(
                    [MASTER_SEED, _str_seed(ds_name), _str_seed(kind), seed]).integers(2**31)))
                yy = y[idx]
                base = dict(dataset=ds_name, encoder=enc, stream=kind, seed=seed)
                rows.append(dict(base, correction="raw", variant="static", accuracy=float((raw_pred[idx] == yy).mean())))
                for c in ON.ONLINE:
                    rows.append(dict(base, correction=c, variant="static",
                                     accuracy=float((static_pred[c][idx] == yy).mean())))
                    p = ON.online_predict(Q[idx], O, B, c)
                    rows.append(dict(base, correction=c, variant="ema", accuracy=float((p == yy).mean()),
                                     last_segment=float((p[seg == seg.max()] == yy[seg == seg.max()]).mean())))
        print(f"[online {ds_name} {enc}] {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def run_coldstart(cfg, mode):
    rows = []
    for ds_name, ds, enc, Q, y, O in cells(cfg, mode):
        t0 = time.time()
        bidx, B = static_bank(cfg, enc, ds_name, ds)
        lab = np.asarray(ds.train_label)[bidx]
        K = len(ds.options)
        present = np.unique(y)
        for seed in range(cfg["cold_seeds"]):
            new = np.random.default_rng([MASTER_SEED, _str_seed(ds_name), 7, seed]).choice(
                present, cfg["cold_new_options"], replace=False)
            Bc = B[~np.isin(lab, new)]
            is_new = np.isin(y, new)
            for c in cfg["corrections"] + ["raw"]:
                for variant, bank in (("warm", B), ("cold", Bc)):
                    if c == "raw" and variant == "cold":
                        continue
                    pred = C.CORRECTIONS[c](Q, O, bank).argmax(1)
                    rows.append(dict(dataset=ds_name, encoder=enc, correction=c, variant=variant, seed=seed,
                                     bank_size=len(bank),
                                     new_recall=float((pred[is_new] == y[is_new]).mean()),
                                     old_accuracy=float((pred[~is_new] == y[~is_new]).mean()),
                                     new_pick_share=float(np.isin(pred, new).mean()),
                                     new_true_share=float(is_new.mean()),
                                     new_precision=float((y[np.isin(pred, new)] == pred[np.isin(pred, new)]).mean())
                                     if np.isin(pred, new).any() else np.nan))
        print(f"[coldstart {ds_name} {enc}] {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def verdict_pool(df, exclude=None):
    df, need, missing = _grid(df, exclude)
    g = df.groupby(["encoder", "dataset", "correction", "pool"]).gain.mean().reset_index()
    per = {}
    for (enc, ds, c), h in g.groupby(["encoder", "dataset", "correction"]):
        full = h.loc[h.pool.idxmax(), "gain"]
        small = h[h.pool <= H7_MAX_POOL].gain.max()
        per[(enc, ds, c)] = bool(full > 0 and small >= H7_FRACTION * full - TIE)
    out = {}
    for enc in sorted(df.encoder.unique()):
        by_c = {c: sum(per.get((enc, d, c), False) for d in DATASETS) for c in sorted(df.correction.unique())}
        eligible = [v for c, v in by_c.items() if c not in H7A_EXCLUDED]
        out[enc] = {"datasets_passing_by_correction": by_c, "pass": bool(eligible) and max(eligible) >= 3}
    n_enc = len({e for e, _ in need})
    return {"rule": "the same non-transductive correction has max mean gain over pools <= 1,000 >= 0.8 x its gain at the largest pool (gain > 0) on >= 3 of 4 datasets; supported if a majority of open encoders pass (Sinkhorn reported, not eligible)",
            "per_encoder": out, "n_required": n_enc,
            "supported": None if missing else sum(out[e]["pass"] for e in OPEN_ENCODERS if e in out) > n_enc / 2,
            **({"status": f"INCOMPLETE GRID: missing {missing}"} if missing else {})}


def verdict_online(df, exclude=None):
    df, need, missing = _grid(df, exclude)
    d = df[df.stream == "drift"].groupby(["encoder", "dataset", "correction", "variant"]).accuracy.mean()
    out = {}
    for enc in sorted(df.encoder.unique()):
        by_c = {}
        for c in ON.ONLINE:
            n = 0
            for ds in DATASETS:
                try:
                    ema, st, raw = d[(enc, ds, c, "ema")], d[(enc, ds, c, "static")], d[(enc, ds, "raw", "static")]
                except KeyError:
                    continue
                n += bool(ema >= st - H7B_TOL - TIE and ema > raw + TIE)
            by_c[c] = n
        out[enc] = {"datasets_passing_by_correction": by_c, "pass": max(by_c.values()) >= 3}
    n_enc = len({e for e, _ in need})
    return {"rule": "drift stream: EMA accuracy >= static-bank accuracy - 0.5 pt and > raw, for the same correction on >= 3 of 4 datasets; supported if a majority of open encoders pass",
            "per_encoder": out, "n_required": n_enc,
            "supported": None if missing else sum(out[e]["pass"] for e in OPEN_ENCODERS if e in out) > n_enc / 2,
            **({"status": f"INCOMPLETE GRID: missing {missing}"} if missing else {})}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("what", nargs="?", default="all", choices=["pool", "online", "coldstart", "all"])
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--encoders", default=None)
    ap.add_argument("--datasets", default=None)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.encoders:
        cfg["encoders"] = [e for e in cfg["encoders"] if e in a.encoders.split(",")]
    if a.datasets:
        cfg["datasets"] = [d for d in cfg["datasets"] if d in a.datasets.split(",")]
    mode = "rehearsal" if a.rehearsal else "test"
    partial = "_partial" if (a.encoders or a.datasets) else ""
    out = ROOT / "results" / (cfg["run_name"] + ("_rehearsal" if a.rehearsal else "") + partial)
    out.mkdir(parents=True, exist_ok=True)
    vf = out / "verdicts.json"
    verdicts = json.loads(vf.read_text()) if vf.exists() else {}
    todo = ["pool", "online", "coldstart"] if a.what == "all" else [a.what]
    for w in todo:
        df = {"pool": run_pool, "online": run_online, "coldstart": run_coldstart}[w](cfg, mode)
        df.to_csv(out / f"{w}.csv", index=False)
        sens = "_excluding_" + "_".join(SENSITIVITY_CELL)
        if w == "pool":
            verdicts["H7a_pool"] = verdict_pool(df)
            verdicts["H7a_pool" + sens] = verdict_pool(df, SENSITIVITY_CELL)
        elif w == "online":
            verdicts["H7b_ema_drift"] = verdict_online(df)
            verdicts["H7b_ema_drift" + sens] = verdict_online(df, SENSITIVITY_CELL)
        else:
            verdicts["coldstart_summary"] = (df.groupby(["correction", "variant"])
                                             [["new_recall", "new_precision", "old_accuracy", "new_pick_share", "new_true_share"]]
                                             .mean().round(4).reset_index().to_dict("records"))
    vf.write_text(json.dumps(verdicts, indent=1, default=float))
    print(json.dumps({k: v.get("supported", "descriptive") if isinstance(v, dict) else "descriptive"
                      for k, v in verdicts.items()}, indent=1))


if __name__ == "__main__":
    main()
