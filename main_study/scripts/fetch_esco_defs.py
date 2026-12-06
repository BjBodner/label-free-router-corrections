"""EXPLORATORY: freeze ESCO occupation descriptions as option definitions for jobbert_esco.

name_def uses the first sentence of the official English ESCO description (short), and name_long
uses the description cut to at most 80 words (long). Fetched once from the public ESCO API
(no key, no user data sent) and written to definitions/jobbert_esco.json with the fetch date.

    python scripts/fetch_esco_defs.py
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubharness import data_ext as X  # noqa: E402

API = "https://ec.europa.eu/esco/api/resource/occupation?uri={u}&language=en"
OUT = ROOT / "definitions" / "jobbert_esco.json"


def fetch(uri, tries=4):
    url = API.format(u=urllib.parse.quote(uri, safe=":/"))
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(2 ** a)
    raise RuntimeError(uri)


def main():
    frames = [pd.read_csv(X._get("TechWolf/JobBERT-evaluation-dataset", f)) for f in ("jobbert_ds_val.csv", "jobbert_ds_test.csv")]
    uri = pd.concat(frames).drop_duplicates("esco_job_title").set_index("esco_job_title").esco_URI.to_dict()
    old = json.loads(OUT.read_text(encoding="utf-8"))["definitions"] if OUT.exists() else {}
    defs, versions = dict(old), set()
    for i, (title, u) in enumerate(sorted(uri.items())):
        if title in defs:
            continue
        try:
            d = fetch(u)
        except RuntimeError:          # e.g. HTTP 500 for an occupation missing from the current ESCO version
            d = {}
        desc = re.sub(r"\s+", " ", (d.get("description", {}).get("en", {}) or {}).get("literal", "")).strip()
        missing = not desc
        if missing:
            desc = title
        first = re.split(r"(?<=[.!?])\s+", desc)[0]
        words = desc.split()
        defs[title] = {"short": first, "long": " ".join(words[:80]) + ("" if len(words) <= 80 else " ..."), "uri": u,
                       **({"no_description": True} if missing else {})}
        if i % 100 == 0:
            print(i, title, "|", first[:90], flush=True)
            OUT.write_text(json.dumps({"dataset": "jobbert_esco", "definitions": defs}, ensure_ascii=False, indent=1), encoding="utf-8")
        time.sleep(0.15)
    OUT.write_text(json.dumps({
        "dataset": "jobbert_esco",
        "status": f"EXPLORATORY extension; fetched {time.strftime('%Y-%m-%d')} from the public ESCO API; frozen before any run",
        "writer": "official ESCO occupation descriptions (European Commission, ESCO); short = first sentence, long = first 80 words",
        "definitions": defs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", len(defs), "definitions;", sum(1 for v in defs.values() if v.get("no_description")), "without a description (title used)")


if __name__ == "__main__":
    main()
