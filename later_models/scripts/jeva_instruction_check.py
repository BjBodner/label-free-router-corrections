"""W10 instruction ablation for Jeva-4B on WoS/LEDGAR (EXPLORATORY, dev only).

Compares, on the same 1,000 dev rows (first 1,000 of the seeded permutation), Jeva's raw pick under the intent
question every decision model is asked (hubopt.decision.INSTRUCTIONS; the W7 "name" files) with its pick under a
question that fits the dataset (the W10 "name__instr" files). Paired bootstrap CI and McNemar, as elsewhere.

    python scripts/jeva_instruction_check.py -> results/decision/w10_jeva_instruction.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import data, metrics as M, stats  # noqa: E402

spec = importlib.util.spec_from_file_location("ad", ROOT / "scripts" / "analyze_decision.py")
AD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AD)
QUESTIONS = {"wos": "Which research area is this paper abstract about?",
             "ledgar": "Which type of contract provision is this clause?"}


def main():
    rows = []
    for name, q in QUESTIONS.items():
        ds = data.load(name)
        K = len(ds.option_names)
        A = dict(np.load(AD.CACHE / "jeva-4b" / f"{name}__dev__name__instr.npz"))
        B = AD.load_part("jeva-4b", "dev", name)
        pos = np.searchsorted(B["idx"], A["idx"])
        assert (B["idx"][pos] == A["idx"]).all()
        g = ds.parts["dev"].labels[A["idx"]].astype(int)
        ok = g >= 0
        pa, pb, g = A["z"][ok].argmax(1), B["z"][pos][ok].argmax(1), g[ok]
        ca, cb = pa == g, pb == g
        bs = stats.paired_bootstrap(lambda x: x.mean(), cb.astype(float), ca.astype(float))
        mc = stats.mcnemar(cb, ca)
        rows.append({"dataset": name, "n_dev": int(ok.sum()), "question": q, "acc_intent_q": float(cb.mean()),
                     "acc_dataset_q": float(ca.mean()), "gain": bs["diff"], "gain_lo": bs["lo"], "gain_hi": bs["hi"],
                     "p": mc["p"], "max_pick_over_true_intent_q": M.hub_metrics(pb, g, K)["max_pick_over_true"],
                     "max_pick_over_true_dataset_q": M.hub_metrics(pa, g, K)["max_pick_over_true"]})
        print(rows[-1], flush=True)
    out = ROOT / "results" / "decision" / "w10_jeva_instruction.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
