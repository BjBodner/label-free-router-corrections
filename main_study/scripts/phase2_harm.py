"""Pre-registered Phase 2 analysis: H4 (confident hub errors), H5 (OOS absorption),
H6 (no single correction wins), and temperature-scaled ECE of every correction.

    python scripts/phase2_harm.py configs/phase1.yaml [--rehearsal] [--encoders=a,b] [--no-bootstrap]

Everything is at K_max, on the Phase 1 grid (datasets, encoders, option texts, corrections, bank).
Temperatures are fitted on labelled validation queries only (hubharness/splits.py).
Writes results/phase2[_rehearsal]/cells.csv and verdicts.json. Rules: PREREGISTRATION.md section 1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import corrections as C                     # noqa: E402
from hubharness import data as D                            # noqa: E402
from hubharness import metrics as M                         # noqa: E402
from hubharness.encoders import embed                       # noqa: E402
from hubharness.options import option_texts                 # noqa: E402
from hubharness.run import bank_indices                     # noqa: E402
from hubharness.splits import query_sets                    # noqa: E402
from hubharness.stats import auroc, holm, paired_bootstrap, stratified_bootstrap  # noqa: E402

OPEN_ENCODERS = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
PRIMARY_TEXT = "name_def"
H4_RATIO, H4_AUROC = 0.9, 0.65
H5_EVEN = 10 / 150
H6_ACC_TOL = 0.005
CIS = "centring_inverted_softmax"


def cell_metrics(S_fit, y_fit, S, y, S_oos, K):
    """All Phase 2 metrics for one correction's scores. Returns (row, arrays for bootstrap)."""
    T = M.fit_temperature(S_fit, y_fit)
    P = M.probs_from_scores(S, T)
    pred, conf = S.argmax(1), P.max(1)
    conc = M.concentration(pred, y, K)
    top = np.asarray(conc["top_options"])
    hub_err = (pred != y) & np.isin(pred, top)
    correct = pred == y
    row = {"accuracy": M.accuracy(pred, y), "busiest_ratio": conc["busiest_ratio"],
           "max_vs_true": conc["max_vs_true"], "temperature": T, "ece_ts": M.ece(P, y),
           "n_hub_err": int(hub_err.sum()), "n_correct": int(correct.sum()),
           "conf_hub_err_median": float(np.median(conf[hub_err])) if hub_err.any() else np.nan,
           "conf_correct_median": float(np.median(conf[correct])) if correct.any() else np.nan,
           "auroc_correct_vs_hub_err": auroc(conf[correct], conf[hub_err])}
    row["conf_ratio"] = row["conf_hub_err_median"] / row["conf_correct_median"]
    arrays = {"conf": conf, "correct": correct, "hub_err": hub_err, "conf_in_max": S.max(1)}
    if S_oos is not None:
        row.update(M.oos_metrics(S, S_oos, top))
        arrays.update(conf_oos_max=S_oos.max(1), oos_on_hub=np.isin(S_oos.argmax(1), top))
    return row, arrays


def run(cfg, mode, out, bootstrap=True):
    rows = []
    for ds_name in cfg["datasets"]:
        ds = D.load(ds_name)
        b = bank_indices(len(ds.train_text), cfg["bank_size"], cfg["bank_seed"])
        bank_texts = [ds.train_text[i] for i in b]
        K = len(ds.options)
        for enc in cfg["encoders"]:
            qs = query_sets(enc, ds_name, ds, mode)
            (Qf, yf), (Qe, ye), Qoos = qs["fit"], qs["eval"], qs["oos"]
            B = embed(enc, bank_texts, "query", f"{ds_name}_bank{cfg['bank_size']}s{cfg['bank_seed']}")
            for cond in cfg["option_text"]:
                O = embed(enc, option_texts(ds_name, ds.options, cond), "option", f"{ds_name}_opt_{cond}")
                t0, arr = time.time(), {}
                for cname in cfg["corrections"]:
                    f = C.CORRECTIONS[cname]
                    S_all = f(np.vstack([Qe, Qoos]) if Qoos is not None else Qe, O, B)  # one batch (see run.py)
                    row, arr[cname] = cell_metrics(f(Qf, O, B), yf, S_all[: len(Qe)], ye,
                                                   S_all[len(Qe):] if Qoos is not None else None, K)
                    row.update(dataset=ds_name, encoder=enc, option_text=cond, correction=cname, K=K)
                    rows.append(row)
                if bootstrap and cond == PRIMARY_TEXT:
                    _bootstrap_cell(rows, arr, ds_name, enc, cond)
                print(f"[{ds_name} {enc} {cond}] {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "cells.csv", index=False)
    return df


def _bootstrap_cell(rows, arr, ds_name, enc, cond):
    """CIs for the primary option text: H4 (raw), H5 (raw absorption; AUROC gain of each correction)."""
    find = lambda c: next(r for r in rows if (r["dataset"], r["encoder"], r["option_text"], r["correction"]) == (ds_name, enc, cond, c))
    a = arr["raw"]
    ci = paired_bootstrap(lambda i: auroc(a["conf"][i][a["correct"][i]], a["conf"][i][a["hub_err"][i]]), len(a["conf"]))
    find("raw").update(h4_auroc_lo=ci["lo"], h4_auroc_hi=ci["hi"])
    if "conf_oos_max" not in a:
        return
    ci = paired_bootstrap(lambda i: a["oos_on_hub"][i].mean(), len(a["oos_on_hub"]))
    find("raw").update(oos_absorbed_lo=ci["lo"], oos_absorbed_hi=ci["hi"])
    ps = {}
    for c, x in arr.items():
        if c == "raw":
            continue
        stat = lambda i, j: (auroc(x["conf_in_max"][i], x["conf_oos_max"][j])
                             - auroc(a["conf_in_max"][i], a["conf_oos_max"][j]))
        ci = stratified_bootstrap(stat, len(a["conf_in_max"]), len(a["conf_oos_max"]))
        ps[c] = ci["p"]
        find(c).update(auroc_gain=ci["point"], auroc_gain_lo=ci["lo"], auroc_gain_hi=ci["hi"], auroc_gain_p=ci["p"])
    for c, q in holm(ps).items():
        find(c).update(auroc_gain_p_holm=q)


def pareto(t):
    """Corrections not dominated on (accuracy max, busiest_ratio min, oos_auroc max)."""
    v = t[["accuracy", "busiest_ratio", "oos_auroc"]].to_numpy() * np.array([1, -1, 1])
    keep = []
    for i in range(len(v)):
        dom = ((v >= v[i]).all(1) & (v > v[i]).any(1)).any()
        keep.append(not dom)
    return t.correction[np.array(keep)].tolist()


DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
H4_MIN_HUB_ERR = 20
SENSITIVITY_CELL = ("bge-large", "clinc150")   # scored on test during Phase 0 (PREREGISTRATION section 4)
TIE = 1e-12


def _best(g, col, maximise=True):
    """Set of corrections tied for best on col (ties do not make a single winner)."""
    v = g[col].to_numpy()
    b = v.max() if maximise else v.min()
    return set(g.correction[np.abs(v - b) <= TIE])


def verdicts(df, exclude=None):
    """exclude: (encoder, dataset) cell left out (sensitivity analysis). Denominators are the
    full pre-registered grid; a verdict is only given when every required cell is present."""
    out = {}
    p = df[(df.option_text == PRIMARY_TEXT) & df.encoder.isin(OPEN_ENCODERS)]
    if exclude:
        p = p[~((p.encoder == exclude[0]) & (p.dataset == exclude[1]))]
    need = {(e, d) for e in OPEN_ENCODERS for d in DATASETS} - ({exclude} if exclude else set())
    have = set(zip(p.encoder, p.dataset))
    missing = sorted(need - have)
    clinc_enc = [e for e in OPEN_ENCODERS if (e, "clinc150") in need]

    # H4: raw, every (dataset, open encoder) cell
    h4 = p[p.correction == "raw"].copy()
    if "h4_auroc_lo" in h4:
        h4["pass"] = ((h4.n_hub_err >= H4_MIN_HUB_ERR) & (h4.conf_ratio >= H4_RATIO)
                      & (h4.auroc_correct_vs_hub_err <= H4_AUROC))
        out["H4"] = {"rule": "per (dataset, open encoder) cell: >= 20 hub errors, median conf(hub errors)/conf(correct) >= 0.9 and AUROC(correct vs hub errors) point estimate <= 0.65 (95% CI reported); supported if a majority of the required cells pass",
                     "cells": h4[["dataset", "encoder", "n_hub_err", "conf_ratio", "auroc_correct_vs_hub_err",
                                  "h4_auroc_lo", "h4_auroc_hi", "pass"]].round(4).to_dict("records"),
                     "n_required": len(need), "n_pass": int(h4["pass"].sum()),
                     "supported": None if missing else bool(h4["pass"].sum() > len(need) / 2)}
    # H5 and H6: CLINC150 only (the dataset with OOS)
    c = p[p.dataset == "clinc150"]
    if not c.empty and "oos_auroc" in c and c.oos_auroc.notna().any():
        h5 = {}
        for enc, g in c.groupby("encoder"):
            raw = g[g.correction == "raw"].iloc[0]
            if "oos_absorbed_lo" not in g or pd.isna(raw.get("oos_absorbed_lo")):
                continue
            nr = g[g.correction != "raw"]
            better = nr[(nr.auroc_gain > 0) & (nr.auroc_gain_p_holm < 0.05)].correction.tolist()
            h5[enc] = {"oos_absorbed": raw.oos_absorbed, "ci": [raw.oos_absorbed_lo, raw.oos_absorbed_hi],
                       "corrections_raising_auroc_holm": better,
                       "pass": bool(raw.oos_absorbed_lo > H5_EVEN and better)}
        out["H5"] = {"rule": "CLINC150: raw OOS absorbed by top-10 hubs has 95% CI lower bound > 10/150, and >= 1 correction raises OOS AUROC (bootstrap p, Holm-adjusted across the 7 corrections, < 0.05); supported if a majority of open encoders pass",
                     "per_encoder": h5, "n_required": len(clinc_enc),
                     "supported": None if missing else sum(v["pass"] for v in h5.values()) > len(clinc_enc) / 2}
        h6 = {}
        for enc, g in c.groupby("encoder"):
            g = g.reset_index(drop=True)
            best = {"accuracy": _best(g, "accuracy"), "busiest_ratio": _best(g, "busiest_ratio", False),
                    "oos_auroc": _best(g, "oos_auroc")}
            single = set.intersection(*best.values())
            front = pareto(g)
            cis = g[g.correction == CIS]
            near = bool(len(cis) and cis.accuracy.iloc[0] >= g.accuracy.max() - H6_ACC_TOL - TIE)
            h6[enc] = {"best": {k: sorted(v) for k, v in best.items()}, "pareto_front": front,
                       "no_single_winner": not single,
                       "cis_within_0.5pt_and_on_front": bool(near and CIS in front)}
            h6[enc]["pass"] = h6[enc]["no_single_winner"] and h6[enc]["cis_within_0.5pt_and_on_front"]
        out["H6"] = {"rule": "CLINC150, name_def, K_max: no correction is best (ties included) on accuracy, busiest_ratio and OOS AUROC together, and centring+IS is within 0.5 pt of the best accuracy and on the Pareto front; supported if a majority of open encoders pass",
                     "per_encoder": h6, "n_required": len(clinc_enc),
                     "supported": None if missing else sum(v["pass"] for v in h6.values()) > len(clinc_enc) / 2}
    out["ECE"] = (p.groupby("correction").ece_ts.median().round(4).to_dict())
    if missing:
        out["status"] = f"INCOMPLETE GRID: no verdicts; missing {missing}"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--encoders", default=None)
    ap.add_argument("--no-bootstrap", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.encoders:
        cfg["encoders"] = [e for e in cfg["encoders"] if e in a.encoders.split(",")]
    mode = "rehearsal" if a.rehearsal else "test"
    out = ROOT / "results" / ("phase2" + ("_rehearsal" if a.rehearsal else "") + ("_partial" if a.encoders else ""))
    out.mkdir(parents=True, exist_ok=True)
    df = run(cfg, mode, out, bootstrap=not a.no_bootstrap)
    v = verdicts(df)
    v["sensitivity_excluding_" + "_".join(SENSITIVITY_CELL)] = verdicts(df, exclude=SENSITIVITY_CELL)
    (out / "verdicts.json").write_text(json.dumps(v, indent=1, default=float))
    print(json.dumps({k: (x.get("supported", "-") if isinstance(x, dict) else x) for k, x in v.items()
                      if k != "ECE"}, indent=1, default=float))


if __name__ == "__main__":
    main()
