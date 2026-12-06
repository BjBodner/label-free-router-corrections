"""Phase 0: draft option definitions once with an LLM, then freeze them.

    python scripts/draft_definitions.py [--model sonnet] [--datasets clinc150 banking77 hwu64 massive_en]

The model sees ONLY the intent names and a one-line description of the product domain:
no utterances from any split, so no test information can leak into option text.
Writes definitions/<dataset>.json ({option name: {"short": ..., "long": ...}}),
definitions/provenance.json (prompt sha256, model, date, cost) and
definitions/check_sample.md (a seeded 10% sample for the manual check).
An existing definitions file is never overwritten: delete it explicitly to redraft.
"""
import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import data  # noqa: E402
from hubopt.llm import claude_call  # noqa: E402

OUT = ROOT / "definitions"
DOMAIN = {
    "clinc150": "a general-purpose virtual assistant covering banking, credit cards, travel, kitchen and dining, home, auto and commute, work, utility, small talk and meta-requests to the assistant",
    "banking77": "the customer-support assistant of a digital bank that offers cards, top-ups, transfers, currency exchange and identity verification",
    "hwu64": "a home voice assistant covering alarms, audio, calendar, cooking, datetime, email, IoT devices, lists, music, news, play, questions, recommendations, social media, takeaway, transport and weather",
    "massive_en": "a voice assistant covering alarms, audio, calendar, cooking, datetime, email, IoT devices, lists, music, news, play, questions, recommendations, social media, takeaway, transport and weather",
}
SYSTEM = "You write precise, neutral label definitions for an intent classifier. Reply with JSON only."
PROMPT = """The intents below belong to {domain}.
For EACH intent name, write:
- "short": one line, at most 15 words, saying what user requests belong to this intent;
- "long": 2-3 sentences, at most 50 words, saying what belongs to it and what it should not be confused with.
Write definitions, not example utterances. Do not invent intents. Keep the names exactly as given.
Return one JSON object mapping each name to {{"short": ..., "long": ...}}.

Intent names:
{names}"""
BATCH = 40


def call(prompt: str, model: str) -> tuple[dict, float]:
    r = claude_call(prompt, model, SYSTEM, max_budget_usd=0.5)
    m = re.search(r"\{.*\}", r["text"], re.S)
    if not m:
        raise RuntimeError(f"no JSON in reply: {r.get('error') or r['text'][:200]}")
    return json.loads(m.group(0)), r["cost_usd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--datasets", nargs="+", default=list(DOMAIN))
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    prov_path = OUT / "provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    for name in a.datasets:
        path = OUT / f"{name}.json"
        if path.exists():
            print(f"{name}: exists, skipped (frozen)")
            continue
        ds = data.load(name)
        defs, cost = {}, 0.0
        for i in range(0, len(ds.option_names), BATCH):
            chunk = ds.option_names[i:i + BATCH]
            prompt = PROMPT.format(domain=DOMAIN[name], names="\n".join(f"- {n}" for n in chunk))
            for attempt in range(3):
                got, c = call(prompt, a.model)
                cost += c
                missing = [n for n in chunk if n not in got or not {"short", "long"} <= set(got[n])]
                if not missing:
                    break
                print(f"{name}: retry, missing {missing[:3]}")
            if missing:
                raise SystemExit(f"{name}: model left out {missing}")
            defs.update({n: {"short": got[n]["short"].strip(), "long": got[n]["long"].strip()} for n in chunk})
        path.write_text(json.dumps(defs, indent=1, ensure_ascii=False), encoding="utf-8")
        prov[name] = {"model": a.model, "date": dt.date.today().isoformat(), "cost_usd": round(cost, 4),
                      "prompt_template_sha256": hashlib.sha256((SYSTEM + PROMPT).encode()).hexdigest(),
                      "domain": DOMAIN[name], "n_options": len(defs),
                      "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        prov_path.write_text(json.dumps(prov, indent=1))
        print(f"{name}: {len(defs)} definitions, ${cost:.3f}")
    write_check_sample()


def write_check_sample(frac: float = 0.10, seed: int = 20261201):
    rng = random.Random(seed)
    lines = ["# Manual check: seeded 10% sample of the LLM-drafted definitions", "",
             "For each one, tick it if the definition is correct and unambiguous, or write the fix. Fixes go into the",
             "JSON by hand BEFORE the definitions are hashed into docs/preregistration.md.", ""]
    for f in sorted(OUT.glob("*.json")):
        if f.name == "provenance.json":
            continue
        defs = json.loads(f.read_text(encoding="utf-8"))
        names = sorted(defs)
        pick = sorted(rng.sample(names, max(1, round(frac * len(names)))))
        lines += [f"## {f.stem} ({len(pick)} of {len(names)})", ""]
        for n in pick:
            lines += [f"- [ ] **{n}**", f"  - short: {defs[n]['short']}", f"  - long: {defs[n]['long']}"]
        lines.append("")
    (OUT / "check_sample.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
