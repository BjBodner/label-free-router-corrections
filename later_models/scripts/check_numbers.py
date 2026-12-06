"""Every number in the paper must come from a captured results file.

    python scripts/check_numbers.py docs/numbers.yaml paper/draft.md

numbers.yaml entries:
  - id: pilot_raw_acc_bge_large
    file: results/pilot/<sha12>/cells.csv
    where: "encoder == 'bge-large' and K == 150 and correction == 'raw'"
    column: acc
    scale: 100          # optional: 0.719 -> 71.9
    decimals: 1
The draft refers to a number as {{id}} or writes the rendered value next to an
<!--num:id--> marker; the check fails if the rendered value is not in the draft or if
the results file disagrees.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def render(e):
    df = pd.read_csv(ROOT / e["file"])
    rows = df.query(e["where"]) if e.get("where") else df
    if len(rows) != 1:
        raise ValueError(f"{e['id']}: {len(rows)} rows match")
    v = float(rows.iloc[0][e["column"]]) * e.get("scale", 1)
    return f"{v:.{e.get('decimals', 1)}f}"


def main(ledger, draft=None):
    entries = yaml.safe_load(Path(ledger).read_text())
    text = Path(draft).read_text(encoding="utf-8") if draft else ""
    bad = 0
    for e in entries:
        try:
            val = render(e)
        except Exception as ex:
            print(f"FAIL {e['id']}: {ex}")
            bad += 1
            continue
        if draft:
            ok = (f"{{{{{e['id']}}}}}" in text) or re.search(rf"{re.escape(val)}\s*<!--num:{e['id']}-->", text)
            if not ok:
                print(f"FAIL {e['id']}: expected {val} next to <!--num:{e['id']}-->")
                bad += 1
                continue
        print(f"ok   {e['id']} = {val}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
