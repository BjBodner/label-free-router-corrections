"""Score one dataset with an open decision model (Arm B, open weights) and cache the raw logits.

    python scripts/run_decision.py --model kev-0.8b --dataset clinc150 --parts dev dev_oos bank --bank-n 1000

Every query sees ALL K options (K = max) in a seeded per-query shuffled order (undone before saving).
Writes cache/decision/<model>/<dataset>__<part>__<option_text>.npz with z (n, K), T, revision and the seeds.
Resumable: an existing file is extended, never overwritten (checkpoint every 10 queries).
CPU workers: --dev-n takes a seeded sample of dev; --shard i --nshards n scores every n-th query of that selection and
writes <...>__s<i>of<n>.npz, which analyze_decision.py merges. Per-query seeds depend only on the query, so sharded and
unsharded runs give identical logits.

Closed decision APIs (Arm B, hubopt/decision_api.py) use the same command and file format:
    python scripts/run_decision.py --model gemini-decision-1 --dataset clinc150 --dev-n 600 --bank-n 300 --dry-run
    python scripts/run_decision.py --model gemini-decision-1 --dataset clinc150 --dev-n 600 --bank-n 300 --max-usd 1
--max-usd is a hard cap for the run (default 0: nothing is bought). Responses are cached under cache/api/, so a rerun
or a raised cap never pays twice. --dry-run counts the uncached calls and estimates their cost without a key.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import data  # noqa: E402
from hubopt import apis  # noqa: E402
from hubopt.decision import MODELS, PointerModel  # noqa: E402
from hubopt.decision_api import APIDecisionModel, Refusal  # noqa: E402

OUT = Path(os.environ.get("HUBOPT_DECISION_CACHE", ROOT / "cache" / "decision"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--parts", nargs="+", default=["dev", "dev_oos", "bank"])
    ap.add_argument("--option-text", default="name")
    ap.add_argument("--bank-n", type=int, default=1000, help="bank queries scored (first n of a seeded permutation)")
    ap.add_argument("--dev-n", type=int, default=0, help="dev queries scored (first n of a seeded permutation; 0 = all)")
    ap.add_argument("--test-n", type=int, default=0, help="test queries scored (first n of a seeded permutation; 0 = all)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-usd", type=float, default=0.0, help="API models: hard spend cap for this run")
    ap.add_argument("--dry-run", action="store_true", help="API models: count uncached calls and estimate cost")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if "test" in a.parts and a.dataset == "wos" and not a.dry_run:  # docs/wos_test_prereg.md: no test call before sign-off
        __import__("wos_test_confirm").require_signoff()
        if apis.CACHE_EPOCH:                                         # docs/wos_rescore_prereg.md: signed and not before its date
            __import__("wos_rescore").require_ready()
    if "test" in a.parts and a.dataset == "ledgar" and not a.dry_run:  # docs/ledgar_test_prereg.md
        __import__("ledgar_test_confirm").require_signoff()
    ds = data.load(a.dataset)
    opts = data.option_texts(ds, a.option_text)
    ledger, stopped = None, False
    if a.model in MODELS:
        m = PointerModel(a.model, threads=a.threads, device=a.device)
    else:
        ledger = apis.Ledger(a.max_usd, label=f"{a.model} {a.dataset}", dry_run=a.dry_run)
        m = APIDecisionModel(a.model, ledger)
    (OUT / a.model).mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        if stopped:
            break
        texts = ds.parts[part].texts
        idx = np.arange(len(texts))
        take = {"bank": a.bank_n, "dev": a.dev_n, "test": a.test_n}.get(part, 0)
        if take:
            idx = np.sort(np.random.default_rng(20261119).permutation(len(texts))[:take])
        idx = idx[a.shard::a.nshards]
        if a.limit:
            idx = idx[: a.limit]
        sfx = f"__s{a.shard}of{a.nshards}" if a.nshards > 1 else ""
        f = OUT / a.model / f"{a.dataset}__{part}__{a.option_text}{sfx}.npz"
        done = dict(np.load(f)) if f.exists() else {"idx": np.array([], int), "z": np.zeros((0, len(opts)))}
        todo = [i for i in idx if i not in set(done["idx"].tolist())]
        Z, I, t0 = [], [], time.time()
        for k, i in enumerate(todo):
            try:
                z = m.score_shuffled(texts[i], opts, seed=int(i) * 100003 + zlib.crc32(part.encode()))  # stable across runs
            except apis.BudgetExceeded as e:
                print(f"[stop] {e}", flush=True)
                stopped = True
                break
            except Refusal as e:             # abstention: kept as a NaN row, see hubopt.decision_api.Refusal
                print(f"[refusal] {part} query {i}: {e}", flush=True)
                z = np.full(len(opts), np.nan)
            if z is None:                    # dry run: nothing to save
                continue
            Z.append(z)
            I.append(i)
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                allI = np.concatenate([done["idx"], np.array(I, int)])
                allZ = np.concatenate([done["z"], np.array(Z)])
                np.savez_compressed(f, idx=allI, z=allZ, T=m.T, revision=m.revision, model=a.model,
                                    option_text=a.option_text, saved=dt.datetime.now().isoformat(timespec="seconds"))
                el = time.time() - t0
                print(f"[iter] {a.model} {a.dataset} {part}: {len(allI)}/{len(idx)} scored, "
                      f"{el / (k + 1):.2f}s/query, ETA {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min", flush=True)
        if stopped and len(I) % 10:          # flush the partial checkpoint left by a budget stop
            np.savez_compressed(f, idx=np.concatenate([done["idx"], np.array(I, int)]),
                                z=np.concatenate([done["z"], np.array(Z)]), T=m.T, revision=m.revision, model=a.model,
                                option_text=a.option_text, saved=dt.datetime.now().isoformat(timespec="seconds"))
    if ledger:
        print(ledger.summary(), f"| all-time API spend ${apis.Ledger.total_all_time():.4f}", flush=True)
    print(json.dumps({"model": a.model, "revision": m.revision, "T": m.T}))


if __name__ == "__main__":
    main()
