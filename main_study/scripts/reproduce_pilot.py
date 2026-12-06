"""Phase 0 gate: reproduce the CLINC150 pilot from cached embeddings.

Pilot targets (proposal p. 2-3; BGE-large-en-v1.5, bare intent names, bank = 5,000 unlabelled
training utterances). The pilot script (laptop_testbed/hub_options_pilot.py) was not available,
so the harness was rebuilt from the proposal's description. Deterministic quantities (raw cosine)
must match within +/-0.5 points. Correction rows depend on two unknowns of the pilot (its bank
sample and its correction hyperparameters), so they are reported against the pilot with the
harness's frozen settings, and the gate for them is the qualitative pattern (which correction
wins on which metric), not the decimal.

    python scripts/reproduce_pilot.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import corrections as C          # noqa: E402
from hubharness import data as D                 # noqa: E402
from hubharness.encoders import embed            # noqa: E402
from hubharness.options import option_texts      # noqa: E402
from hubharness.run import bank_indices, evaluate_subset  # noqa: E402
from hubharness.subsets import load_subsets      # noqa: E402

PILOT = {  # correction: (acc %, busiest picks, top-10 error share %, OOS absorbed %, OOS AUROC)
    "raw": (71.9, 89, 28.8, 15.6, 0.911),
    "centring": (74.1, 70, 25.7, 9.2, 0.921),
    "option_prior": (73.4, 69, 24.7, 10.3, 0.914),
    "csls": (74.6, 83, 31.0, 13.1, 0.898),
    "inverted_softmax": (76.0, 58, 21.4, 12.2, 0.907),
}
PILOT_SMALL = {"raw_busiest": 81, "is_gain_k150": 3.3}
PILOT_GAIN_BY_K = {8: 1.6, 32: 3.1, 75: 3.7, 150: 4.1}
EXTRA = ["pilot_inverted_softmax", "whitening", "sinkhorn", "centring_inverted_softmax", "centring_bank_mean"]
# The pilot's inverted softmax used a fixed beta = 20; the harness uses the scale-free,
# validation-selected c (row "inverted_softmax"). The exact-reproduction check uses the former.
PILOT_ALIAS = {"inverted_softmax": "pilot_inverted_softmax"}
BANK_SEED = 0


def cell(enc, ds, gold, bank_text):
    Qin = embed(enc, ds.test_in_text, "query", "clinc150_test_in")
    Qoos = embed(enc, ds.test_oos_text, "query", "clinc150_test_oos")
    O = embed(enc, option_texts("clinc150", ds.options, "name"), "option", "clinc150_opt_name")
    B = embed(enc, bank_text, "query", f"clinc150_bank5000s{BANK_SEED}")
    return Qin, Qoos, O, B


def main():
    ds = D.load("clinc150")
    gold = np.asarray(ds.test_in_label)
    b = bank_indices(len(ds.train_text), 5000, BANK_SEED)
    bank_text = [ds.train_text[i] for i in b]
    full = np.arange(len(ds.options))
    out = ROOT / "results" / "phase0_pilot_repro"
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    # 1. K = 150 table, BGE-large
    Qin, Qoos, O, B = cell("bge-large", ds, gold, bank_text)
    rows = []
    for c in list(PILOT) + EXTRA:
        r, _, _ = evaluate_subset(Qin, gold, Qoos, O, B, full, C.CORRECTIONS[c])
        p = PILOT.get(c, (np.nan,) * 5)
        rows.append(dict(correction=c, acc=100 * r["accuracy"], acc_pilot=p[0],
                         busiest=r["busiest_picks"], busiest_pilot=p[1],
                         top10_err=100 * r["top_err_share"], top10_err_pilot=p[2],
                         oos_abs=100 * r["oos_absorbed"], oos_abs_pilot=p[3],
                         auroc=r["oos_auroc"], auroc_pilot=p[4]))
    t = pd.DataFrame(rows)
    t["acc_diff"] = t.acc - t.acc_pilot
    t.to_csv(out / "k150_bge_large.csv", index=False)
    pd.set_option("display.width", 220)
    print("K = 150, BGE-large, name options\n", t.round(3).to_string(index=False))
    raw = t[t.correction == "raw"].iloc[0]
    report["raw_reproduces_within_0.5pt"] = bool(abs(raw.acc_diff) <= 0.5)
    report["raw_busiest_matches"] = bool(raw.busiest == raw.busiest_pilot)
    exact = {}
    for c, p in PILOT.items():
        r = t[t.correction == PILOT_ALIAS.get(c, c)].iloc[0]
        exact[c] = {"acc_diff": round(r.acc - p[0], 3), "busiest_diff": int(r.busiest - p[1]),
                    "within_0.5pt": bool(abs(r.acc - p[0]) <= 0.5)}
    report["pilot_settings_reproduce"] = exact
    report["GATE_PASS"] = all(v["within_0.5pt"] for v in exact.values())
    ranked = t[t.correction.isin(PILOT)].set_index("correction")
    report["pattern"] = {
        "every_correction_beats_raw_on_accuracy": bool((ranked.acc.drop("raw") > ranked.acc["raw"]).all()),
        "inverted_softmax_best_accuracy_among_pilot_set": ranked.acc.idxmax() == "inverted_softmax",
        "inverted_softmax_lowest_busiest_among_pilot_set": ranked.busiest.idxmin() == "inverted_softmax",
        "csls_auroc_below_raw": bool(ranked.auroc["csls"] < ranked.auroc["raw"]),
        "best_auroc_correction": ranked.auroc.idxmax(),
    }

    # 2. BGE-small
    Qs, Qso, Os, Bs = cell("bge-small", ds, gold, bank_text)
    r0, _, _ = evaluate_subset(Qs, gold, Qso, Os, Bs, full, C.raw)
    r1, _, _ = evaluate_subset(Qs, gold, Qso, Os, Bs, full, C.inverted_softmax)
    report["bge_small"] = {"raw_busiest": r0["busiest_picks"], "raw_busiest_pilot": PILOT_SMALL["raw_busiest"],
                           "is_gain_k150": round(100 * (r1["accuracy"] - r0["accuracy"]), 2),
                           "is_gain_k150_pilot": PILOT_SMALL["is_gain_k150"]}

    # 3. Gain by K (frozen subsets; the pilot's own subsets are unknown)
    subsets = load_subsets("clinc150")
    gains = {}
    for K in PILOT_GAIN_BY_K:
        g = []
        for names in subsets[K]:
            idx = np.array([ds.options.index(n) for n in names])
            a, _, _ = evaluate_subset(Qin, gold, None, O, B, idx, C.raw)
            c, _, _ = evaluate_subset(Qin, gold, None, O, B, idx, C.inverted_softmax)
            g.append(c["accuracy"] - a["accuracy"])
        gains[K] = {"gain": round(100 * float(np.mean(g)), 2), "pilot": PILOT_GAIN_BY_K[K]}
    report["is_gain_by_K"] = gains
    report["is_gain_monotone_in_K"] = all(gains[a]["gain"] <= gains[b]["gain"]
                                          for a, b in zip(list(gains)[:-1], list(gains)[1:]))
    (out / "gate.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
