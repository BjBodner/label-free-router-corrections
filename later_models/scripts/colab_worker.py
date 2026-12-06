"""Colab CPU worker loop (v2). Run from a hub_cpu_v2_worker notebook with BASE and W defined.

Dynamic queue, no fixed shares: before every job the worker re-reads MyDrive/hubness_colab/payload/jobs.json (so the
queue can be re-prioritised from the laptop while workers run) and takes the highest-priority job that is not done and
not held by a live worker. Liveness: each worker writes a heartbeat every 60 s to out/workers/<id>; a job whose owner
has no fresh heartbeat (crashed, disconnected, or an old v1 worker) is free again. Worker W takes the W-th free job so
workers that start together do not all grab the same one; after its first job every worker takes the top free job. Duplicate work is harmless (same files, same bytes).
"""
import gc
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback

import torch

torch.set_num_threads(os.cpu_count())
sys.path.insert(0, "/content/hub-options")
from hubopt import data, encoders, runner  # noqa: E402

BASE, W = globals()["BASE"], globals()["W"]
MARK, BEAT = f"{BASE}/out/jobs", f"{BASE}/out/workers"
os.makedirs(MARK, exist_ok=True)
os.makedirs(BEAT, exist_ok=True)
me = f"worker{W}@{socket.gethostname()}"


def _beat():
    while True:
        with open(f"{BEAT}/{me}", "w") as f:
            f.write(str(time.time()))
        time.sleep(60)


threading.Thread(target=_beat, daemon=True).start()
mark = lambda j, s: f"{MARK}/{j['id']}.{s}"  # noqa: E731


def alive(owner: str) -> bool:
    try:
        return time.time() - float(open(f"{BEAT}/{owner}").read()) < 600
    except (OSError, ValueError):
        return False


def free(j: dict) -> bool:
    if os.path.exists(mark(j, "done")):
        return False
    if not os.path.exists(mark(j, "started")):
        return True
    owner = open(mark(j, "started")).read().split()[0]
    return owner == me or not alive(owner)


def run_job(j: dict, ds) -> None:
    kind = j.get("kind", "embed")
    if kind == "embed":
        for v in j["variants"]:
            runner.embed_dataset({"eval_part": j["mode"]}, j["enc"], ds, v)
    elif kind == "part":                       # same cache names as runner.embed_dataset
        for p in j["part"].split("+"):
            if p == "options":
                encoders.encode(j["enc"], data.option_texts(ds, "name"), "option", f"{ds.name}__options_name")
            else:
                encoders.encode(j["enc"], ds.parts[p].texts, "query", f"{ds.name}__{p}")
    else:                                      # open decision model, one resumable query shard
        r = subprocess.run(["python", "scripts/run_decision.py", "--model", j["model"], "--dataset", j["ds"],
                            "--parts", "dev", "dev_oos", "bank", "--dev-n", str(j.get("dev_n", 600)),
                            "--bank-n", str(j.get("bank_n", 300)), "--shard", str(j["shard"]),
                            "--nshards", str(j["nshards"])], cwd="/content/hub-options", capture_output=True, text=True)
        print(r.stdout[-400:], flush=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-3000:])


tried, loaded, dsets = set(), None, {}
print(me, os.cpu_count(), "CPUs", f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9:.0f} GB RAM", flush=True)
while True:
    jobs = json.load(open(f"{BASE}/payload/jobs.json"))
    cand = [j for j in jobs if j["id"] not in tried and free(j)]
    if not cand:
        break
    j = cand[min(W - 1, len(cand) - 1)] if not tried else cand[0]
    tried.add(j["id"])
    with open(mark(j, "started"), "w") as f:
        f.write(f"{me} {time.ctime()}")
    t = time.time()
    try:
        if loaded and loaded != j.get("enc"):
            encoders._models.clear()
            gc.collect()
        loaded = j.get("enc")
        ds = dsets.setdefault(j["ds"], data.load(j["ds"]))
        run_job(j, ds)
        with open(mark(j, "done"), "w") as f:
            f.write(f"{me} {time.time() - t:.0f}s")
        print(f"{time.strftime('%H:%M')} {j['id']}: {time.time() - t:.0f}s", flush=True)
    except Exception:
        with open(mark(j, "failed"), "w") as f:
            f.write(f"{me}\n" + traceback.format_exc())
        print(f"{j['id']}: FAILED ({traceback.format_exc().splitlines()[-1]})", flush=True)
        os.remove(mark(j, "started"))      # let a better-suited worker (e.g. High-RAM) take it
print(me, "finished: nothing left that this worker can take", flush=True)
