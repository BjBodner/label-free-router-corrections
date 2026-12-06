"""Score the pre-specified follow-up predictions P1-P3 exactly as research_notes/extension/SCORING.md says.

Test split, name_def, 5 open encoders, the 7 frozen corrections only (x_* reported elsewhere, no verdict).
    python scripts/ext_score.py        -> results/ext_datasets/scores.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubharness.stats import holm   # noqa: E402

OUT = ROOT / "results" / "ext_datasets"
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
FROZEN = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn", "centring_inverted_softmax"]
BAL = ["inverted_softmax", "centring_inverted_softmax", "sinkhorn"]


def verdict(flags):
    return "supported" if all(flags) else ("partly supported" if any(flags) else "not supported")


def main():
    parts = sorted((OUT / "parts").glob("*/*/rows.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts])
    df = df[(df.option_text == "name_def") & df.encoder.isin(OPEN) & df.correction.isin(["raw"] + FROZEN)]
    acc = df.groupby(["dataset", "encoder", "correction", "K"]).accuracy.mean().unstack("correction")
    gain = acc[FROZEN].sub(acc["raw"], axis=0)                 # index (dataset, encoder, K)
    res = {}
    for ds in sorted(df.dataset.unique()):
        g = gain.loc[ds]
        encs = sorted(g.index.get_level_values("encoder").unique())
        missing = [e for e in OPEN if e not in encs]
        Ks = sorted(g.index.get_level_values("K").unique())
        kmax = Ks[-1]
        at = g.xs(kmax, level="K").loc[[e for e in OPEN if e in encs]]
        best = g.max(axis=1).unstack("K")[Ks]                    # best frozen correction per (encoder, K)
        p1_pass = ((best.diff(axis=1).iloc[:, 1:] >= -0.003).all(axis=1) & (best[kmax] > best[Ks[0]]))
        # McNemar (exact) vs raw at K_max, Holm across the 7 frozen corrections, per encoder (secondary)
        mc = {}
        for e in at.index:
            d = OUT / "parts" / ds / e
            r = np.load(d / f"correct__{e}__{ds}__name_def__raw.npy")
            ps, signs = [], []
            for c in FROZEN:
                x = np.load(d / f"correct__{e}__{ds}__name_def__{c}.npy")
                n10, n01 = int((x & ~r).sum()), int((~x & r).sum())
                ps.append(binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
                signs.append(n10 - n01)
            h = holm(dict(enumerate(ps)))
            mc[e] = {c: {"net": signs[i], "p_holm": float(h[i])} for i, c in enumerate(FROZEN)}
        mean_acc_kmax = acc.loc[ds].xs(kmax, level="K").loc[at.index].mean()
        res[ds] = dict(
            K_grid=[int(k) for k in Ks], K_max=int(kmax), missing_encoders=missing,
            gain_at_kmax_pts={c: {e: round(float(at.loc[e, c]) * 100, 2) for e in at.index} for c in FROZEN},
            mean_gain_at_kmax_pts={c: round(float(at[c].mean()) * 100, 2) for c in FROZEN},
            mean_acc_at_kmax={c: round(float(v), 4) for c, v in mean_acc_kmax.items()},
            best_gain_by_K_mean_pts={int(k): round(float(best[k].mean()) * 100, 2) for k in Ks},
            P1_encoders_pass=int(p1_pass.sum()),
            below_raw_at_kmax={c: int((at[c] < 0).sum()) for c in FROZEN},
            above_raw_at_kmax={c: int((at[c] > 0).sum()) for c in FROZEN},
            mcnemar_holm_kmax=mc)
    v = {}
    complete = lambda *dss: all(d in res and not res[d]["missing_encoders"] for d in dss)
    # P1
    for ds in ("mtop_en", "jobbert_esco", "jobbert_esco_bal"):
        if ds in res:
            v[f"P1_{ds}"] = ("withheld (missing cells)" if res[ds]["missing_encoders"] else
                             ("supported" if res[ds]["P1_encoders_pass"] >= 3 else "not supported")
                             + (" (reported only)" if ds == "jobbert_esco_bal" else ""))
    # P2
    flags = {}
    for ds in ("mtop_en", "jobbert_esco"):
        if ds in res:
            for c in BAL:
                flags[f"{ds}:{c}<raw"] = res[ds]["below_raw_at_kmax"][c] >= 3
            flags[f"{ds}:centring>raw"] = res[ds]["above_raw_at_kmax"]["centring"] >= 3
    v["P2"] = verdict(flags.values()) if complete("mtop_en", "jobbert_esco") else "withheld (missing dataset/cells)"
    v["P2_flags"] = flags
    # P3
    if complete("jobbert_esco_bal"):
        b = res["jobbert_esco_bal"]
        f3 = {f"{c}>raw": b["above_raw_at_kmax"][c] >= 3 for c in BAL}
        f3["sinkhorn_highest_mean_acc"] = max(FROZEN, key=lambda c: b["mean_acc_at_kmax"][c]) == "sinkhorn"
        v["P3"] = "supported" if all(f3.values()) else "not supported"
        v["P3_flags"] = f3
        if complete("jobbert_esco"):
            n = res["jobbert_esco"]
            v["paired_bal_minus_nat_kmax"] = {
                c: {e: round(b["gain_at_kmax_pts"][c][e] - n["gain_at_kmax_pts"][c][e], 2) for e in OPEN} for c in BAL}
    else:
        v["P3"] = "withheld (missing dataset/cells)"
    out = dict(verdicts=v, datasets=res)
    (OUT / "scores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(v, indent=1))
    for ds, r in res.items():
        print(ds, "K_max", r["K_max"], "mean gain pts", r["mean_gain_at_kmax_pts"], "best by K", r["best_gain_by_K_mean_pts"])


if __name__ == "__main__":
    main()
