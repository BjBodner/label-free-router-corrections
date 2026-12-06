"""Pre-registered Phase 1 analysis: H1, H2, H3 (and H8 for Arm A encoders) + the go/no-go gate.

    python scripts/analyse.py results/phase1

Reads rows.csv and correct__*.npy written by hubharness.run, prints and saves:
  analysis/scaling.csv     mean accuracy per K, gap(K) to raw, slope vs log K
  analysis/kmax_tests.csv  McNemar (Holm-adjusted) + paired-bootstrap CI of the gain at K_max
  analysis/verdicts.json   H1/H2/H3/H8 and the Phase 1 gate, each with its rule
Rules are copied verbatim from PREREGISTRATION.md section 1 and 5.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubharness.stats import holm, mcnemar_exact, paired_bootstrap  # noqa: E402

OPEN_ENCODERS = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
ARM_A_ENCODERS = ["openai-large", "openai-small", "gemini"]   # closed embedding APIs (H8)
TOL = 0.003          # H1 monotonicity tolerance between adjacent K (0.3 points)
GATE_GAIN = 0.015    # Phase 1 gate: +1.5 points at K_max
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]


def scaling_table(df):
    keys = ["dataset", "encoder", "option_text", "correction", "K"]
    m = df.groupby(keys)["accuracy"].mean().reset_index()
    raw = m[m.correction == "raw"].set_index(["dataset", "encoder", "option_text", "K"])["accuracy"]
    m["gap"] = m.apply(lambda r: r.accuracy - raw.loc[(r.dataset, r.encoder, r.option_text, r.K)], axis=1)
    slopes = (m.groupby(["dataset", "encoder", "option_text", "correction"])
               .apply(lambda g: np.polyfit(np.log(g.K), g.accuracy, 1)[0], include_groups=False)
               .rename("slope_per_logK").reset_index())
    return m, slopes


def best_gap_by_K(m):
    """gap(K) of the best non-raw correction chosen ONCE at K_max per cell (no per-K cherry-pick)."""
    out = []
    for (ds, enc, txt), g in m.groupby(["dataset", "encoder", "option_text"]):
        kmax = g.K.max()
        nr = g[g.correction != "raw"]
        top = nr[nr.K == kmax]
        best = top.sort_values(["accuracy", "correction"], ascending=[False, True], kind="stable").iloc[0].correction
        gb = nr[nr.correction == best].sort_values("K")
        out.append(dict(dataset=ds, encoder=enc, option_text=txt, best=best,
                        ks=gb.K.tolist(), gaps=gb.gap.tolist()))
    return pd.DataFrame(out)


def h1_cell(gaps):
    mono = all(b >= a - TOL for a, b in zip(gaps[:-1], gaps[1:]))
    return bool(mono and gaps[-1] > gaps[0])


def kmax_tests(df, run_dir):
    rows = []
    for (ds, enc, txt), g in df.groupby(["dataset", "encoder", "option_text"]):
        f_raw = run_dir / f"correct__{enc}__{ds}__{txt}__raw.npy"
        if not f_raw.exists():
            continue
        a = np.load(f_raw)
        ps, cell = {}, []
        for c in sorted(g.correction.unique()):
            if c == "raw":
                continue
            b = np.load(run_dir / f"correct__{enc}__{ds}__{txt}__{c}.npy")
            mc = mcnemar_exact(a, b)
            ci = paired_bootstrap(lambda i: b[i].mean() - a[i].mean(), len(a))
            ps[c] = mc["p"]
            cell.append(dict(dataset=ds, encoder=enc, option_text=txt, correction=c,
                             gain=ci["point"], gain_lo=ci["lo"], gain_hi=ci["hi"], p=mc["p"]))
        adj = holm(ps)
        for r in cell:
            r["p_holm"] = adj[r["correction"]]
        rows += cell
    return pd.DataFrame(rows)


def conc_kmax(df, metric):
    kmax = df.groupby("dataset").K.transform("max")
    return (df[(df.K == kmax) & (df.correction == "raw")]
            .groupby(["dataset", "encoder", "option_text"])[metric].mean())


SENSITIVITY_CELL = ("bge-large", "clinc150")   # scored on test during Phase 0 (PREREGISTRATION section 4)


def main(run_dir):
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / "rows.csv")
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    m, slopes = scaling_table(df)
    m.to_csv(out / "scaling.csv", index=False)
    slopes.to_csv(out / "slopes.csv", index=False)
    bg = best_gap_by_K(m)
    bg.to_csv(out / "best_gap_by_K.csv", index=False)
    kt = kmax_tests(df, run_dir)
    kt.to_csv(out / "kmax_tests.csv", index=False)
    verdicts = compute_verdicts(df, bg, kt)
    drop = lambda t: t[~((t.encoder == SENSITIVITY_CELL[0]) & (t.dataset == SENSITIVITY_CELL[1]))]
    verdicts["sensitivity_excluding_" + "_".join(SENSITIVITY_CELL)] = compute_verdicts(
        drop(df), drop(bg), drop(kt), exclude=SENSITIVITY_CELL)
    (out / "verdicts.json").write_text(json.dumps(verdicts, indent=1, default=float))
    print(json.dumps(verdicts, indent=1, default=float))


def compute_verdicts(df, bg, kt, exclude=None):
    """Denominators are the full pre-registered grid (5 open encoders x 4 datasets, minus the excluded
    cell). Verdicts are withheld (None) if a required cell is missing."""
    need = {(e, d) for e in OPEN_ENCODERS for d in DATASETS} - ({exclude} if exclude else set())
    missing = sorted(need - set(zip(df.encoder, df.dataset)))
    n_ds = {e: sum((e, d) in need for d in DATASETS) for e in OPEN_ENCODERS}
    verdicts = {"status": f"INCOMPLETE GRID: missing {missing}"} if missing else {}
    ok = lambda x: None if missing else x

    # Concentration metric: busiest_ratio on balanced sets, max_vs_true on imbalanced ones.
    conc = pd.concat([conc_kmax(df[df.dataset.isin(["clinc150", "banking77"])], "busiest_ratio"),
                      conc_kmax(df[df.dataset.isin(["hwu64", "massive_en"])], "max_vs_true")])

    # H1 (and H8 for API encoders): name_def, per encoder, count datasets
    for enc in sorted(df.encoder.unique()):
        sub = bg[(bg.encoder == enc) & (bg.option_text == "name_def")]
        if sub.empty:
            continue
        n_ok = int(sum(h1_cell(g) for g in sub.gaps))
        verdicts.setdefault("H1_per_encoder", {})[enc] = {"datasets_supporting": n_ok, "of": len(sub)}
    per = verdicts.get("H1_per_encoder", {})
    # an encoder with an excluded cell must pass on all of its remaining datasets (3 of 3)
    need_ok = lambda e: 3 if n_ds.get(e, 4) == 4 else n_ds[e]
    open_ok = [e for e in OPEN_ENCODERS if e in per and per[e]["datasets_supporting"] >= need_ok(e)]
    verdicts["H1"] = {"rule": "gap non-decreasing in K (0.3pt tol) and gap(Kmax) > gap(8) on >=3/4 datasets, for a majority of the 5 open encoders",
                      "encoders_passing": open_ok,
                      "supported": ok(len(open_ok) > len(OPEN_ENCODERS) / 2)}
    arm_a = {e: v["datasets_supporting"] >= 3 for e, v in per.items() if e in ARM_A_ENCODERS}
    if arm_a:
        verdicts["H8"] = {"rule": "H1 rule (>=3/4 datasets) holds for every one of the 3 Arm A encoders",
                          "per_encoder": arm_a,
                          "supported": all(arm_a.get(e, False) for e in ARM_A_ENCODERS) if len(arm_a) == len(ARM_A_ENCODERS) else None}

    # H2: definitions reduce but do not remove concentration
    h2 = {}
    for enc in sorted(df.encoder.unique()):
        dss = [d for d in DATASETS if (enc, d) in need or enc not in OPEN_ENCODERS]
        try:
            red = sum(conc.loc[(d, enc, "name_def")] < conc.loc[(d, enc, "name")] for d in dss)
            rem = sum(conc.loc[(d, enc, "name_def")] >= 1.5 for d in dss)
        except KeyError:
            continue
        k = 3 if len(dss) == 4 else len(dss)
        h2[enc] = {"reduced_on": int(red), "still_ge_1.5_on": int(rem), "of": len(dss), "pass": bool(red >= k and rem >= k)}
    verdicts["H2"] = {"rule": "per encoder: conc(name_def) < conc(name) on >=3/4 and conc(name_def) >= 1.5 on >=3/4 (K_max); supported if a majority of the 5 open encoders pass",
                      "per_encoder": h2,
                      "supported": ok(sum(h2.get(e, {}).get("pass", False) for e in OPEN_ENCODERS) > len(OPEN_ENCODERS) / 2)}

    # H3: bge-large not less concentrated than bge-small (0.1 tolerance)
    dss = [d for d in DATASETS if ("bge-large", d) in need]
    try:
        n3 = sum(conc.loc[(d, "bge-large", "name_def")] >= conc.loc[(d, "bge-small", "name_def")] - 0.1 for d in dss)
        verdicts["H3"] = {"rule": "conc(bge-large) >= conc(bge-small) - 0.1 on >=3/4 datasets (name_def, K_max)",
                          "datasets_supporting": int(n3), "of": len(dss),
                          "supported": ok(bool(n3 >= (3 if len(dss) == 4 else len(dss))))}
    except KeyError:
        verdicts["H3"] = {"status": "missing cells", "supported": None}

    # Phase 1 gate: best correction gains >= 1.5 pt at K_max on >= 3/4 datasets, name_def
    gate = {}
    for enc in sorted(kt.encoder.unique()):
        s = kt[(kt.encoder == enc) & (kt.option_text == "name_def")]
        best = s.groupby("dataset").gain.max()
        gate[enc] = {"best_gain_by_dataset": best.round(4).to_dict(),
                     "datasets_ge_1.5pt": int((best >= GATE_GAIN).sum())}
    go_enc = [e for e, g in gate.items() if g["datasets_ge_1.5pt"] >= need_ok(e)]
    verdicts["phase1_gate"] = {"rule": "best correction gains >= 1.5 pt at K_max on >= 3 of 4 datasets with name_def; GO if a majority of the 5 open encoders pass",
                               "per_encoder": gate,
                               "go_for_encoders": go_enc,
                               "GO": ok(len([e for e in go_enc if e in OPEN_ENCODERS]) > len(OPEN_ENCODERS) / 2)}
    return verdicts


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "phase1")
