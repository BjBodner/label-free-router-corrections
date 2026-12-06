"""Unsaturated-dataset pilot for the closed decision APIs (EXPLORATORY, dev + bank only; test is never scored).

Plan (reports/Unsaturated datasets for decision models.md, OneDrive; agreed 2026-12-02, cap $3 in all):
  stage screen: 200 dev queries per (dataset, API)  -> is raw accuracy in the 40-85% band? is there hub skew?
  stage bank:   300 bank queries, for datasets that pass the screen -> the corrections can then be run
  stage extend: dev up to 600 for datasets that pass, so the paired CIs match the earlier Arm B runs

dev-n / bank-n take the first n of a fixed seeded permutation, so a later stage only extends earlier ones and every
response is cached (cache/api/): a rerun never pays twice. The cap is for the whole pilot: each run gets the
remaining budget, computed from the all-time spend log against the spend recorded when the pilot first started.

    python scripts/run_unsat_pilot.py --stage screen --dry-run
    python scripts/run_unsat_pilot.py --stage screen --cap 3
    python scripts/run_unsat_pilot.py --stage bank --datasets ledgar wos --cap 3
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import apis  # noqa: E402

DATASETS = ["ledgar", "massive_sw", "massive_am", "mtop_en", "wos", "empathetic"]
MODELS = ["jev-1.14", "openai-decisions", "gemini-decision-1"]
STAGES = {"screen": dict(parts=["dev"], dev_n=200, bank_n=0),
          "bank": dict(parts=["bank"], dev_n=200, bank_n=300),
          "extend": dict(parts=["dev"], dev_n=600, bank_n=300),
          "replicate": dict(parts=["dev"], dev_n=1200, bank_n=300)}  # docs/unsat_replication_prereg.md
STATE = ROOT / "results" / "unsat_pilot" / "budget.json"


def spent_since_start() -> float:
    total = apis.Ledger.total_all_time()
    if not STATE.exists():
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({"spend_at_start": total}))
    return total - json.loads(STATE.read_text())["spend_at_start"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--cap", type=float, default=0.0, help="USD for the whole pilot (default 0: nothing is bought)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    st = STAGES[a.stage]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    for d in a.datasets:
        for m in a.models:
            left = 0.0 if a.dry_run else max(0.0, a.cap - spent_since_start())
            if not a.dry_run and left <= 0:
                print(f"[stop] pilot cap ${a.cap:.2f} reached", flush=True)
                return
            cmd = [sys.executable, str(ROOT / "scripts" / "run_decision.py"), "--model", m, "--dataset", d,
                   "--parts", *st["parts"], "--dev-n", str(st["dev_n"]), "--bank-n", str(st["bank_n"]),
                   "--max-usd", f"{left:.4f}"] + (["--dry-run"] if a.dry_run else [])
            print(f"\n=== {a.stage} {d} {m} (budget left ${left:.3f})", flush=True)
            r = subprocess.run(cmd, env=env, cwd=ROOT)
            if r.returncode:
                print(f"[error] {d} {m} exited {r.returncode}; continuing", flush=True)
    if not a.dry_run:
        print(f"\npilot spend so far ${spent_since_start():.4f} of ${a.cap:.2f}", flush=True)


if __name__ == "__main__":
    main()
