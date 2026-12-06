"""Run the confirmatory chain one encoder per process, resumably, then merge.

Execution logistics only; no analysis choice lives here. The frozen scripts
(hubharness/run.py, scripts/phase2_harm.py, scripts/phase3.py, scripts/analyse.py) are
called unchanged through their own --encoders/--out flags, and the merged verdicts come
from their own verdict functions. Why: the first single-process Phase 1 attempt
(2026-12-01 12:03) died with a MemoryError while other jobs shared the machine, and it
kept its rows only in memory. Per-encoder parts survive a crash; a failed encoder is
retried. Each step is deterministic (fixed subsets, fixed bootstrap seeds, string-hashed
stream seeds), so a retried or merged run equals a single run.

    python scripts/run_confirmatory.py phase1|phase2|online|coldstart|pool|all
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RES = ROOT / "results"
TRIES = 4


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _call(args, log):
    for attempt in range(1, TRIES + 1):
        with log.open("a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%H:%M:%S')} attempt {attempt}: {' '.join(args)}\n")
            f.flush()
            r = subprocess.run([PY, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode == 0:
            return
        print(f"  failed (exit {r.returncode}), attempt {attempt}/{TRIES}", flush=True)
        time.sleep(120)
    raise SystemExit(f"giving up after {TRIES} attempts: {args}")


def _order(df, cfg):
    """Reproduce the single-process row order (dataset outer, then encoder)."""
    df = df.copy()
    df["_d"] = df.dataset.map({d: i for i, d in enumerate(cfg["datasets"])})
    df["_e"] = df.encoder.map({e: i for i, e in enumerate(cfg["encoders"])})
    return df.sort_values(["_d", "_e"], kind="stable").drop(columns=["_d", "_e"]).reset_index(drop=True)


def phase1():
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    parts, out = RES / "phase1_parts", RES / cfg["run_name"]
    for enc in cfg["encoders"]:
        d = parts / enc
        if (d / "rows.csv").exists():
            print(f"phase1 {enc}: done earlier", flush=True)
            continue
        print(f"phase1 {enc} ...", flush=True)
        _call(["-m", "hubharness.run", "configs/phase1.yaml", "--encoders", enc, "--out", str(d)],
              RES / "phase1_run.log")
    out.mkdir(parents=True, exist_ok=True)
    df = _order(pd.concat([pd.read_csv(parts / e / "rows.csv") for e in cfg["encoders"]]), cfg)
    df.to_csv(out / "rows.csv", index=False)
    for e in cfg["encoders"]:
        for f in (parts / e).glob("correct__*.npy"):
            shutil.copy2(f, out / f.name)
    R = _load_run()
    R.summarise(df).to_csv(out / "summary.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({
        "config": cfg, "merged_from": str(parts.relative_to(ROOT)), "python": sys.version,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    _call(["scripts/analyse.py", str(out)], RES / "phase1_run.log")
    print("PHASE1_DONE ANALYSIS_DONE", flush=True)


def _load_run():
    sys.path.insert(0, str(ROOT))
    import hubharness.run as R
    return R


def phase2():
    P2 = _load("phase2_harm")
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    parts, out = RES / "phase2_parts", RES / "phase2"
    parts.mkdir(parents=True, exist_ok=True)
    for enc in cfg["encoders"]:
        p = parts / f"{enc}.csv"
        if p.exists():
            print(f"phase2 {enc}: done earlier", flush=True)
            continue
        print(f"phase2 {enc} ...", flush=True)
        _call(["scripts/phase2_harm.py", "configs/phase1.yaml", "--encoders", enc], RES / "phase2_run.log")
        shutil.copy2(RES / "phase2_partial" / "cells.csv", p)
    out.mkdir(parents=True, exist_ok=True)
    df = _order(pd.concat([pd.read_csv(parts / f"{e}.csv") for e in cfg["encoders"]]), cfg)
    df.to_csv(out / "cells.csv", index=False)
    v = P2.verdicts(df)
    v["sensitivity_excluding_" + "_".join(P2.SENSITIVITY_CELL)] = P2.verdicts(df, exclude=P2.SENSITIVITY_CELL)
    (out / "verdicts.json").write_text(json.dumps(v, indent=1, default=float))
    print("PHASE2_DONE", flush=True)


def phase3(what):
    P3 = _load("phase3")
    cfg = yaml.safe_load((ROOT / "configs/phase3.yaml").read_text())
    parts, out = RES / "phase3_parts", RES / cfg["run_name"]
    parts.mkdir(parents=True, exist_ok=True)
    for enc in cfg["encoders"]:
        p = parts / f"{what}__{enc}.csv"
        if p.exists():
            print(f"phase3 {what} {enc}: done earlier", flush=True)
            continue
        print(f"phase3 {what} {enc} ...", flush=True)
        _call(["scripts/phase3.py", "configs/phase3.yaml", what, "--encoders", enc], RES / "phase3_run.log")
        shutil.copy2(RES / (cfg["run_name"] + "_partial") / f"{what}.csv", p)
    out.mkdir(parents=True, exist_ok=True)
    df = _order(pd.concat([pd.read_csv(parts / f"{what}__{e}.csv") for e in cfg["encoders"]]), cfg)
    df.to_csv(out / f"{what}.csv", index=False)
    vf = out / "verdicts.json"
    v = json.loads(vf.read_text()) if vf.exists() else {}
    sens = "_excluding_" + "_".join(P3.SENSITIVITY_CELL)
    if what == "pool":
        v["H7a_pool"], v["H7a_pool" + sens] = P3.verdict_pool(df), P3.verdict_pool(df, P3.SENSITIVITY_CELL)
    elif what == "online":
        v["H7b_ema_drift"], v["H7b_ema_drift" + sens] = P3.verdict_online(df), P3.verdict_online(df, P3.SENSITIVITY_CELL)
    else:
        v["coldstart_summary"] = (df.groupby(["correction", "variant"])
                                  [["new_recall", "new_precision", "old_accuracy", "new_pick_share", "new_true_share"]]
                                  .mean().round(4).reset_index().to_dict("records"))
    vf.write_text(json.dumps(v, indent=1, default=float))
    print(f"PHASE3_{what.upper()}_DONE", flush=True)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["all"]
    if steps == ["all"]:
        steps = ["phase1", "phase2", "online", "coldstart"]
    for s in steps:
        {"phase1": phase1, "phase2": phase2}.get(s, lambda s=s: phase3(s))()
