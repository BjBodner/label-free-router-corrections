"""Arm B analysis: score-only corrections + EM on the stored probabilities; H9 and B1-B4 verdicts.

    python -m armb.analyse            # -> results/arm_b/cells.csv, results/arm_b/verdicts.json

Rules are fixed in research_notes/arm_b/DESIGN.md section 6 (hashed in prereg/ARMB.sha256 before any call).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from armb.cells import Cell, build_cells, drift_cell
from armb.client import MODELS
from hubharness.corrections import SCORE_ONLY
from hubharness.metrics import concentration, oos_metrics
from hubharness.stats import holm, mcnemar_exact, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "arm_b"
FLOOR = 1e-6
H9_CORRS = ["option_prior", "csls", "inverted_softmax", "sinkhorn"]
TOL = 0.3


def em_prior(S, B, iters=100, tol=1e-6):
    """Saerens et al. (2002): estimate the traffic prior on the bank by EM (pi_old uniform), adjust S to it."""
    K = S.shape[1]
    PB = np.exp(B - logsumexp(B, axis=1, keepdims=True))
    pi = np.full(K, 1.0 / K)
    for _ in range(iters):
        adj = PB * (pi * K)
        adj /= adj.sum(axis=1, keepdims=True)
        new = adj.mean(axis=0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    L = S - logsumexp(S, axis=1, keepdims=True) + np.log(np.clip(pi * K, 1e-12, None))
    return L - logsumexp(L, axis=1, keepdims=True)


CORRECTIONS = {**SCORE_ONLY, "em_prior": em_prior}


def load_records(path: Path) -> dict:
    """Last successful record per key."""
    recs = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("probs") is not None:
                    recs[r["key"]] = r
    return recs


def matrices(cell: Cell, recs: dict):
    def mat(role):
        its = [it for it in cell.items if it.role == role and it.key in recs]
        M = np.array([[np.log(max(recs[it.key]["probs"][o], FLOOR)) for o in cell.options] for it in its]) \
            if its else np.zeros((0, cell.K))
        return M, np.array([it.gold for it in its], int)
    S_in, gold = mat("in")
    S_oos, _ = mat("oos")
    B, _ = mat("bank")
    n_exp = {r: sum(it.role == r for it in cell.items) for r in ("in", "oos", "bank")}
    return S_in, gold, S_oos, B, n_exp


def analyse_cell(cell: Cell, recs: dict) -> list[dict]:
    S_in, gold, S_oos, B, n_exp = matrices(cell, recs)
    if len(S_in) == 0 or len(B) == 0:
        return []
    n_in = len(S_in)
    S_all = np.vstack([S_in, S_oos]) if len(S_oos) else S_in
    scored = {c: f(S_all, B) for c, f in CORRECTIONS.items()}
    stat = "busiest_ratio" if cell.dataset == "clinc150" else "max_vs_true"
    raw_pred = scored["raw"][:n_in].argmax(1)
    raw_ok = raw_pred == gold
    rows, pvals = [], {}
    for c, sc in scored.items():
        pred = sc[:n_in].argmax(1)
        conc = concentration(pred, gold, cell.K)
        row = {"dataset": cell.dataset, "K": cell.K, "subset": cell.subset, "correction": c,
               "n_in": n_in, "n_in_expected": n_exp["in"], "n_bank": len(B), "n_bank_expected": n_exp["bank"],
               "accuracy": float((pred == gold).mean()), "gain": float((pred == gold).mean() - raw_ok.mean()),
               "busiest_ratio": conc["busiest_ratio"], "max_vs_true": conc["max_vs_true"],
               "top_err_share": conc["top_err_share"], "conc_stat": stat}
        if len(S_oos):
            row.update(oos_metrics(sc[:n_in], sc[n_in:], conc["top_options"]))
        if c != "raw":
            mc = mcnemar_exact(raw_ok, pred == gold)
            row["p"] = mc["p"]
            pvals[c] = mc["p"]

            def diff(idx, sc=sc):
                pr, pc = raw_pred[idx], sc[:n_in].argmax(1)[idx]
                return (concentration(pc, gold[idx], cell.K)["busiest_ratio"]
                        - concentration(pr, gold[idx], cell.K)["busiest_ratio"])
            if cell.dataset == "clinc150" and cell.K == 150:
                bs = paired_bootstrap(diff, n_in)
                row.update(conc_diff=bs["point"], conc_diff_lo=bs["lo"], conc_diff_hi=bs["hi"])
        rows.append(row)
    ph = holm(pvals)
    for r in rows:
        if r["correction"] in ph:
            r["p_holm"] = ph[r["correction"]]
    return rows


def gain_curve(df: pd.DataFrame, corr: str) -> pd.Series:
    return df[(df.dataset == "clinc150") & (df.correction == corr)].groupby("K").gain.mean() * 100


def verdicts(df: pd.DataFrame, models: list[str]) -> dict:
    out = {"H9": {"rule": "per model, CLINC150 K=150: raw busiest_ratio >= 1.5 and >= 1 of option prior, CSLS, "
                          "inverted softmax, Sinkhorn lowers busiest_ratio with paired-bootstrap 95% CI below 0; "
                          "supported if >= 3 of 4 models pass", "per_model": {}}}
    for m in models:
        d = df[(df.model == m) & (df.dataset == "clinc150") & (df.K == 150)]
        if d.empty:
            out["H9"]["per_model"][m] = None
            continue
        raw = d[d.correction == "raw"].iloc[0]
        lowered = [c for c in H9_CORRS if (d[d.correction == c].conc_diff_hi < 0).any()]
        out["H9"]["per_model"][m] = {"raw_busiest_ratio": float(raw.busiest_ratio), "lowering": lowered,
                                     "pass": bool(raw.busiest_ratio >= 1.5 and lowered)}
    got = [v for v in out["H9"]["per_model"].values() if v is not None]
    out["H9"]["supported"] = None if len(got) < len(models) else sum(v["pass"] for v in got) >= 3

    def per_model(fn):
        res = {}
        for m in models:
            try:
                res[m] = bool(fn(df[df.model == m]))
            except (IndexError, KeyError):
                res[m] = None
        return res

    def g(d, ds, K, c):
        return float(d[(d.dataset == ds) & (d.K == K) & (d.correction == c)].gain.iloc[0]) * 100

    def word(k, n=len(models)):
        return "supported" if k >= 3 else ("partly supported" if k > 0 else "not supported")

    for name, corrs, test in [("B1", ["inverted_softmax", "sinkhorn"], lambda d, c: g(d, "clinc150", 150, c) > 0),
                              ("B2", ["inverted_softmax", "sinkhorn"], lambda d, c: g(d, "massive_en", 60, c) < 0)]:
        res = {c: per_model(lambda d, c=c: test(d, c)) for c in corrs}
        ks = {c: sum(bool(v) for v in r.values()) for c, r in res.items()}
        out[name] = {"per_correction": res, "k_of_4": ks,
                     "verdict": "supported" if all(k >= 3 for k in ks.values())
                     else ("partly supported" if any(k >= 3 for k in ks.values()) else "not supported")}
    res = per_model(lambda d: g(d, "massive_en", 60, "option_prior") >= -0.5)
    k = sum(bool(v) for v in res.values())
    out["B3"] = {"per_model": res, "k_of_4": k, "verdict": word(k)}

    def b4(d):
        full = d[(d.dataset == "clinc150") & (d.K == 150) & d.correction.isin(H9_CORRS)]
        best = full.loc[full.gain.idxmax(), "correction"]
        curve = gain_curve(d, best)
        vals = [curve[k] for k in sorted(curve.index)]
        return all(vals[i + 1] >= vals[i] - TOL for i in range(len(vals) - 1)) and vals[-1] > vals[0]
    res = per_model(b4)
    k = sum(bool(v) for v in res.values())
    out["B4"] = {"per_model": res, "k_of_4": k, "verdict": word(k)}
    return out


def drift_report(cells, models) -> dict:
    dr = drift_cell(cells)
    rep = {}
    for m in models:
        a, b = load_records(OUT / m / "drift_start.jsonl"), load_records(OUT / m / "drift_end.jsonl")
        keys = [it.key for it in dr.items if it.key in a and it.key in b]
        if not keys:
            rep[m] = None
            continue
        agree = np.mean([max(a[k]["probs"], key=a[k]["probs"].get) == max(b[k]["probs"], key=b[k]["probs"].get) for k in keys])
        dp = np.mean([abs(a[k]["probs"][max(a[k]["probs"], key=a[k]["probs"].get)]
                          - b[k]["probs"][max(a[k]["probs"], key=a[k]["probs"].get)]) for k in keys])
        models_seen = sorted({a[k]["model"] for k in keys} | {b[k]["model"] for k in keys})
        rep[m] = {"n": len(keys), "argmax_agreement": float(agree), "mean_abs_dp_top": float(dp),
                  "model_ids_seen": models_seen, "flag": bool(agree < 0.95)}
    return rep


def main(out_dir: Path | None = None, models=None):
    global OUT
    if out_dir is not None:
        OUT = out_dir
    models = models or list(MODELS)
    cells = build_cells()
    rows = []
    for m in models:
        for c in cells:
            for r in analyse_cell(c, load_records(OUT / m / f"{c.name}.jsonl")):
                rows.append({"model": m, **r})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cells.csv", index=False)
    v = verdicts(df, models) if not df.empty else {}
    v["drift"] = drift_report(cells, models)
    spend = {}
    log = OUT / "run_log.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            spend[e["model"]] = spend.get(e["model"], 0.0) + float(e.get("cost", 0.0))
    v["spend_usd"] = spend
    (OUT / "verdicts.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(json.dumps({k: (v[k].get("supported", v[k].get("verdict")) if isinstance(v[k], dict) else v[k])
                      for k in v if k not in ("drift", "spend_usd")}, indent=1))
    return df, v


if __name__ == "__main__":
    main()
