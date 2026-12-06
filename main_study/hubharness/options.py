"""Option-text conditions.

  name      bare intent name, lower-cased, underscores -> spaces ("pto_request" -> "pto request")
  name_def  "<name>: <one-line definition>"
  name_long "<name>: <long definition>"

Definitions are written once per intent by an LLM, frozen in definitions/<dataset>.json
(with sha256 recorded in prereg/FROZEN.sha256), and 10% are checked by hand.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEF_DIR = ROOT / "definitions"
CONDITIONS = ("name", "name_def", "name_long")


def render_name(intent: str) -> str:
    """Lower-case, underscores -> spaces, drop stray punctuation ('reverted_card_payment?')."""
    return re.sub(r"[^a-z0-9 ]", "", intent.lower().replace("_", " ")).strip()


def load_definitions(dataset: str) -> dict:
    return json.loads((DEF_DIR / f"{dataset}.json").read_text(encoding="utf-8"))["definitions"]


def option_texts(dataset: str, options: list[str], cond: str) -> list[str]:
    if cond == "name":
        return [render_name(o) for o in options]
    defs = load_definitions(dataset)
    missing = [o for o in options if o not in defs]
    if missing:
        raise KeyError(f"{dataset}: no definition for {missing[:5]}...")
    field = {"name_def": "short", "name_long": "long"}[cond]
    return [f"{render_name(o)}: {defs[o][field]}" for o in options]
