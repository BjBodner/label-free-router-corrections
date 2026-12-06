"""Arm B runner: send every cell's queries to each decision model, resumably.

    python -m armb.run --dry-run                 # calls, tokens and cost per model; no network
    python -m armb.run --probe                   # 5 paid calls per model (CLINC150 K=150): keys, schema, usage
    python -m armb.run --all [--models gemini openai jev msd] [--workers 8]
    python -m armb.run --drift                   # re-score the 200-query drift probe (after --all)

Outputs: results/arm_b/<model>/<cell>.jsonl, one line per decided item (probabilities keyed by intent name),
results/arm_b/<model>/drift_<start|end>.jsonl, results/arm_b/run_log.jsonl (one line per batch with spend).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from armb.cells import Cell, build_cells, call_order, drift_cell, option_ids
from armb.client import MODELS, ModelSpec, api_key, decide

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "arm_b"
_lock = threading.Lock()


def est_tokens(text: str) -> int:
    return max(1, round(1.3 * len(text.split())))


def cell_tokens(cell: Cell) -> int:
    opts = sum(est_tokens(d) + 4 for d in cell.descriptions) + 30   # + IDs and instructions
    return sum(opts + est_tokens(it.text) for it in cell.items)


def options_for(cell: Cell, key: str) -> list[tuple[str, str]]:
    ids = option_ids(cell, key)
    return [(ids[j], cell.descriptions[j]) for j in call_order(cell, key)]


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    with open(path, encoding="utf-8") as fh:   # streamed: files hold up to ~2,300 lines of K probabilities
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("probs") is not None:
                out.add(r["key"])
    return out


def run_items(spec: ModelSpec, cell: Cell, items, path: Path, workers: int, fake=None) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)

    def one(it):
        opts = options_for(cell, it.key)
        res = decide(spec, it.text, opts, fake=fake)
        id2name = dict(zip(option_ids(cell, it.key), cell.options))
        probs = None if res.probs is None else {id2name[k]: v for k, v in res.probs.items() if k in id2name}
        if probs is not None and len(probs) != cell.K:
            res.error, probs = f"returned {len(probs)} of {cell.K} options", None
        return {"key": it.key, "role": it.role, "gold": it.gold, "probs": probs, "error": res.error,
                "input_tokens": res.input_tokens, "cost_usd": res.cost_usd, "model": res.model_reported,
                "choice_conf": res.raw_answer.get("confidence"),
                "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}

    stats = {"n": 0, "ok": 0, "tokens": 0, "cost": 0.0, "errors": []}
    with ThreadPoolExecutor(max_workers=workers) as ex, open(path, "a", encoding="utf-8") as fh:
        futs = [ex.submit(one, it) for it in items]
        for f in as_completed(futs):
            r = f.result()
            with _lock:
                fh.write(json.dumps(r) + "\n")
                fh.flush()
            stats["n"] += 1
            stats["ok"] += r["probs"] is not None
            stats["tokens"] += r["input_tokens"] or 0
            stats["cost"] += r["cost_usd"] or 0.0
            if r["error"] and len(stats["errors"]) < 5:
                stats["errors"].append(r["error"])
    return stats


def log(entry: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "run_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **entry}) + "\n")


def main(argv=None, fake=None, out_dir: Path | None = None):
    global OUT
    if out_dir is not None:
        OUT = out_dir
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--probe", action="store_true")
    g.add_argument("--all", action="store_true")
    g.add_argument("--drift", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--datasets", nargs="+", default=["clinc150", "massive_en"])
    a = ap.parse_args(argv)
    specs = [MODELS[m] if m in MODELS else fake.spec for m in a.models]
    cells = build_cells(tuple(a.datasets))

    if a.dry_run:
        n = sum(len(c.items) for c in cells)
        tok = sum(cell_tokens(c) for c in cells)
        dr = drift_cell(cells) if "clinc150" in a.datasets else None
        n_d = 2 * len(dr.items) if dr else 0
        tok_d = 2 * cell_tokens(dr) if dr else 0
        print(f"cells: {len(cells)}; calls per model: {n} + {n_d} drift = {n + n_d}; "
              f"estimated input tokens per model: {(tok + tok_d) / 1e6:.1f}M")
        for c in cells:
            roles = {r: sum(it.role == r for it in c.items) for r in ("in", "oos", "bank")}
            print(f"  {c.name}: {roles}, ~{cell_tokens(c) / 1e6:.2f}M tokens")
        total = 0.0
        for s in specs:
            cost = (tok + tok_d) * s.usd_per_m_input / 1e6
            total += cost
            have = "key set" if api_key(s.env) else f"MISSING {s.env}"
            print(f"  {s.key:7s} {s.model:34s} ~${cost:6.2f}  ({have})")
        print(f"estimated total: ~${total:.2f} (estimate: 1.3 tokens per word; the probe measures real usage)")
        return

    if a.probe:
        c = next(c for c in cells if c.dataset == "clinc150" and c.K == 150)
        items = [it for it in c.items if it.role == "in"][:5]
        for s in specs:
            st = run_items(s, c, items, OUT / s.key / "probe.jsonl", workers=1, fake=fake)
            log({"step": "probe", "model": s.key, **st})
            print(f"{s.key}: {st['ok']}/{st['n']} ok, {st['tokens']} input tokens, ${st['cost']:.4f}; "
                  f"errors: {st['errors']}")
        return

    if a.drift:
        dr = drift_cell(cells)
        for s in specs:
            st = run_items(s, dr, dr.items, OUT / s.key / "drift_end.jsonl", a.workers, fake=fake)
            log({"step": "drift_end", "model": s.key, **st})
            print(f"{s.key} drift_end: {st['ok']}/{st['n']} ok, ${st['cost']:.3f}")
        return

    dr = drift_cell(cells) if "clinc150" in a.datasets else None
    for s in specs:
        if dr is not None:
            p = OUT / s.key / "drift_start.jsonl"
            done = done_keys(p)
            todo = [it for it in dr.items if it.key not in done]
            if todo:
                st = run_items(s, dr, todo, p, a.workers, fake=fake)
                log({"step": "drift_start", "model": s.key, **st})
        for c in cells:
            p = OUT / s.key / f"{c.name}.jsonl"
            done = done_keys(p)
            todo = [it for it in c.items if it.key not in done]
            if not todo:
                continue
            st = run_items(s, c, todo, p, a.workers, fake=fake)
            log({"step": "cell", "model": s.key, "cell": c.name, **st})
            print(f"{s.key} {c.name}: {st['ok']}/{st['n']} ok, {st['tokens']} tok, ${st['cost']:.3f}"
                  + (f"; errors e.g. {st['errors'][:2]}" if st["errors"] else ""), flush=True)


if __name__ == "__main__":
    sys.exit(main())
