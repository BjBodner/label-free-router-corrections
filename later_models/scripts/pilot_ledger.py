"""Phase 0 iteration ledger: the full metric suite for every reproduction iteration.

    python scripts/pilot_ledger.py

Each iteration is one setting of the original pilot's unknown details. Scores are
recomputed from cached embeddings through the same `runner.run_cell` code path as the
grid, so ledger numbers and grid numbers can't drift apart. Writes
results/progress/pilot_ledger.csv (one row per iteration x encoder x K x correction).
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import data, encoders, runner  # noqa: E402

BGE_Q = encoders.BGE_Q
# iteration -> (label, query prefix, option text form, encoders)
ITERATIONS = {
    1: ("rebuild: spaced names, no query prefix", "", "spaces", ["bge-large", "bge-small"]),
    2: ("option names with underscores", "", "underscores", ["bge-large"]),
    3: ("BGE query instruction on queries + bank", BGE_Q, "spaces", ["bge-large"]),
    4: ("full pilot grid, instruction as default", BGE_Q, "spaces", ["bge-large", "bge-small"]),
}
TARGET = {"raw": 0.719, "centring": 0.741, "option_prior": 0.734, "csls": 0.746, "inverted_softmax": 0.760}
TARGET_BUSIEST = {"raw": 89, "centring": 70, "option_prior": 69, "csls": 83, "inverted_softmax": 58}


def main(upto: int | None = None):
    cfg = yaml.safe_load((ROOT / "configs" / "pilot.yaml").read_text())
    ds = data.load("clinc150", bank_size=cfg["bank_size"], seed=cfg["seed"])
    raw_names = [n.replace(" ", "_") for n in ds.option_names]
    out_dir = ROOT / "results" / "progress"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for it, (label, prefix, form, encs) in ITERATIONS.items():
        if upto and it > upto:
            break
        for enc in encs:
            E = {p: encoders.encode(enc, ds.parts[p].texts, "query", f"clinc150__{p}", prefix_override=prefix)
                 for p in ds.parts}
            opts = ds.option_names if form == "spaces" else raw_names
            E["options"] = encoders.encode(enc, opts, "option", f"clinc150__options_{form}", prefix_override="")
            d = out_dir / f"pilot_iter{it}"
            d.mkdir(exist_ok=True)
            for r in runner.run_cell(cfg, enc, ds, "name", E, d):
                rows.append({"iteration": it, "label": label, **r})
            print(f"iteration {it} {enc} done", flush=True)
    df = pd.DataFrame(rows)
    df["target"] = df.correction.map(TARGET)
    df.loc[(df.encoder != "bge-large") | (df.K != 150), "target"] = None
    df["dev_from_target_pts"] = (df.acc - df.target) * 100
    df.to_csv(out_dir / "pilot_ledger.csv", index=False)
    return df


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
