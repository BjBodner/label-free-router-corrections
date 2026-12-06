"""Score D5 test predictions T1-T5 (research_notes/reject_option/TEST_ADDENDUM.md).

    python scripts/reject_score.py [test|rehearsal]
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
BASES = ["raw", "centring", "centring_inverted_softmax", "sinkhorn", "x_knn_smooth", "x_proto_refine"]
HOLD = ["clinc150_holdout", "banking77_holdout", "hwu64_holdout", "massive_en_holdout"]
VARIANTS = ["clinc_real"] + HOLD


def main(mode="test"):
    d = ROOT / "results" / f"reject_{mode}"
    r = pd.read_csv(d / "rows.csv")
    r = r[r.encoder.isin(OPEN)]
    r = r[(r.pool_n.isin([0, 100])) & (r.pool_src.isin(["-", "gen"]))]

    def per_enc(variant, base, mech):
        x = r[(r.variant == variant) & (r.base == base) & (r.mech == mech)].set_index("encoder").oos_auroc
        assert len(x) == len(OPEN), (variant, base, mech, len(x))
        return x.loc[OPEN]

    m = lambda v, b, k: float(per_enc(v, b, k).mean())
    out = {}

    cis0 = per_enc("clinc_real", "centring_inverted_softmax", "M0")
    t1 = {b: {k: m("clinc_real", b, k) for k in ("M5", "M6")} for b in BASES}
    ok = all(t1[b][k] >= cis0.mean() for b in BASES for k in ("M5", "M6"))
    enc_ok = {b: {k: int((per_enc("clinc_real", b, k) >= cis0).sum()) for k in ("M5", "M6")}
              for b in ("sinkhorn", "x_knn_smooth")}
    ok &= all(v >= 4 for e in enc_ok.values() for v in e.values())
    out["T1"] = dict(supported=bool(ok), cis_M0=float(cis0.mean()), means=t1, encoders_ge_cis=enc_ok)

    m3p, m5, m6 = m("clinc_real", "sinkhorn", "M3p"), m("clinc_real", "sinkhorn", "M5"), m("clinc_real", "sinkhorn", "M6")
    out["T2"] = dict(supported=bool(m3p < 0.5 and abs(m5 - m6) <= 0.01), M3p=m3p, M5=m5, M6=m6)

    t3 = {v: {k: m(v, "raw", k) for k in ("M3", "M4", "M6")} for v in HOLD}
    out["T3"] = dict(supported=bool(all(t["M4"] > t["M3"] and t["M4"] > t["M6"] for t in t3.values())), means=t3)

    t4 = {v: {b: {"M0": m(v, b, "M0"), "M1": m(v, b, "M1")} for b in BASES} for v in VARIANTS}
    n_below = {v: sum(t4[v][b]["M1"] < t4[v][b]["M0"] for b in BASES) for v in VARIANTS}
    out["T4"] = dict(supported=bool(all(n >= 4 for n in n_below.values())), bases_M1_below_M0=n_below, means=t4)

    t5 = {b: {k: m("clinc_real", b, k) for k in ("M0", "M4")} for b in ("sinkhorn", "x_knn_smooth")}
    ok = all(t["M4"] >= t["M0"] for t in t5.values()) and t5["x_knn_smooth"]["M4"] - t5["x_knn_smooth"]["M0"] >= 0.03
    out["T5"] = dict(supported=bool(ok), means=t5)

    (d / "scores.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(k, "SUPPORTED" if v["supported"] else "NOT SUPPORTED")
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
