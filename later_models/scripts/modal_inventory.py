"""What the GPU waves have produced so far, in one table. Run after scripts/pull_modal.py. No Modal call, no scoring.

    python scripts/modal_inventory.py            # prints the tables, writes results/modal/inventory_*.csv

1. jobs: one row per manifest job (modal_app/manifest.py) with its marker status from cache/_modal_staging/jobs/
   (done / failed / not run), seconds, GPU, dtype, git commit and model revisions.
2. parts: one row per (encoder or decision model, dataset) with the parts present in cache/ (laptop, Colab and
   Modal files together), so a missing part shows up before any scoring run looks for it.
3. revisions: model revisions recorded by Modal jobs that are not yet in docs/model_downloads.json. Copy them there
   before scoring.
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "modal_app"), str(ROOT)]
import manifest  # noqa: E402

STAGE = ROOT / "cache" / "_modal_staging" / "jobs"
OUT = ROOT / "results" / "modal"
OUT.mkdir(parents=True, exist_ok=True)


def job_rows():
    rows = []
    for j in manifest.jobs():
        done, failed = STAGE / f"{j['id']}.done", STAGE / f"{j['id']}.failed"
        rec = json.loads(done.read_text()) if done.exists() else {}
        status = "done" if done.exists() else "failed" if failed.exists() else "blocked" if j["kind"] == "blocked" \
            else "not run"
        rows.append(dict(wave=j["wave"], id=j["id"], kind=j["kind"], gpu=j["gpu"], status=status,
                         est_usd=round(manifest.cost(j), 2) if j["kind"] != "blocked" else "",
                         seconds=rec.get("seconds", ""), gpu_name=rec.get("gpu", rec.get("gpu_name", "")),
                         dtype=rec.get("dtype", ""), git=str(rec.get("git", ""))[:12],
                         revisions=json.dumps(rec.get("revisions", {})) if rec.get("revisions") else "",
                         error=failed.read_text().strip().splitlines()[-1][:120] if failed.exists() else ""))
    return rows


def part_rows():
    rows = []
    for kind, base, pat in [("emb", ROOT / "cache" / "emb", re.compile(r"^(?P<d>[^_]+(?:_[a-z]+)?)__(?P<p>.+?)__[0-9a-f]{16}\.npy$")),
                            ("decision", ROOT / "cache" / "decision", re.compile(r"^(?P<d>[^_]+(?:_[a-z]+)?)__(?P<p>[^_]+(?:_[a-z]+)?)__(?P<v>[a-z_]+?)(?:__s(?P<i>\d+)of(?P<n>\d+))?\.npz$"))]:
        if not base.exists():
            continue
        for mdir in sorted(x for x in base.iterdir() if x.is_dir()):
            got = defaultdict(set)
            shards = defaultdict(lambda: defaultdict(set))
            for f in mdir.iterdir():
                m = pat.match(f.name)
                if not m:
                    continue
                part = m.group("p") if kind == "emb" else f"{m.group('p')}[{m.group('v')}]"
                if kind == "decision" and m.group("n"):
                    shards[m.group("d")][part].add(int(m.group("i")))
                    part = f"{part}x{m.group('n')}"
                got[m.group("d")].add(part)
            for d, parts in sorted(got.items()):
                rows.append(dict(kind=kind, model=mdir.name, dataset=d, n_parts=len(parts),
                                 parts=" ".join(sorted(parts))))
    return rows


def new_revisions(jobs):
    known = json.dumps(json.loads((ROOT / "docs" / "model_downloads.json").read_text()))
    out = []
    for r in jobs:
        for repo, rev in (json.loads(r["revisions"]) if r["revisions"] else {}).items():
            if rev and rev != "cached" and rev not in known:
                out.append(dict(job=r["id"], repo=repo, revision=rev))
    return out


def write(name, rows):
    if not rows:                                   # nothing left: drop a stale table from an earlier run
        (OUT / f"inventory_{name}.csv").unlink(missing_ok=True)
        return
    with open(OUT / f"inventory_{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    J, P = job_rows(), part_rows()
    R = new_revisions(J)
    for name, rows in [("jobs", J), ("parts", P), ("revisions", R)]:
        write(name, rows)
    by = defaultdict(lambda: defaultdict(int))
    for r in J:
        by[r["wave"]][r["status"]] += 1
    print("Jobs by wave:")
    for w in sorted(by):
        print(f"  {w:4s} " + ", ".join(f"{k} {v}" for k, v in sorted(by[w].items())))
    for r in J:
        if r["status"] == "failed":
            print(f"  FAILED {r['id']}: {r['error']}")
    print(f"Parts: {len(P)} (model, dataset) rows -> results/modal/inventory_parts.csv")
    print(f"Revisions not yet in docs/model_downloads.json: {len(R)}" + ("" if not R else " (see inventory_revisions.csv)"))
