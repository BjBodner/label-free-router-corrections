"""EXPLORATORY runner for DESIGN.md (validation data only; rehearsal split; no test reads).

    python explore.py check      # nesting identity + cache sanity
    python explore.py select     # Idea 1 grid on CLINC150 half A (bge-small, bge-large)
    python explore.py kmax       # half B, K_max: all methods, ablations, diagnostics D1-D3, paired stats
    python explore.py ksub       # half B, K in {8, 32, 64}: 30 frozen subsets each

Outputs go to research_notes/hierarchical/out/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hier as H  # noqa: E402  (also puts the repo root on sys.path)

from hubharness import corrections as C  # noqa: E402
from hubharness import data as D  # noqa: E402
from hubharness import stats as ST  # noqa: E402
from hubharness.encoders import embed  # noqa: E402
from hubharness.options import option_texts  # noqa: E402
from hubharness.run import bank_indices, evaluate_subset  # noqa: E402
from hubharness.splits import query_sets  # noqa: E402
from hubharness.subsets import load_subsets  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
DATASETS = ["clinc150", "banking77"]
SEL_ENCODERS = ["bge-small", "bge-large"]
OPT = "name_def"
N_SUB = 10
KSUB_METHODS = {"raw", "cis", "sinkhorn", "hcis", "hcis_domain"}
DOMAINS = json.loads((HERE / "clinc150_domains.json").read_text())
DOM_OF = {i: d for d, v in DOMAINS.items() for i in v}


def load_cell(enc, ds_name):
    ds = D.load(ds_name)
    qs = query_sets(enc, ds_name, ds, "rehearsal")
    b = bank_indices(len(ds.train_text), 5000, 0)
    B = embed(enc, [ds.train_text[i] for i in b], "query", f"{ds_name}_bank5000s0")
    O = embed(enc, option_texts(ds_name, ds.options, OPT), "option", f"{ds_name}_opt_{OPT}")
    return ds, qs, B, O


def grouper(kind, m=1.0, names=None):
    """Returns f(Q, O, bank) -> group labels (label-free except 'domain', which uses metadata)."""
    if kind == "optkm":
        return lambda Q, O, bk: H.group_optkm(Q, O, bk, H.n_groups(len(O), m))
    if kind == "bankconf":
        return lambda Q, O, bk: H.group_bankconf(Q, O, bk, H.n_groups(len(O), m))
    if kind == "domain":
        return lambda Q, O, bk: np.array([sorted(DOMAINS).index(DOM_OF[n]) for n in names])
    raise KeyError(kind)


def hcis_fn(gf, **kw):
    return lambda Q, O, bk: H.hcis(Q, O, bk, gf(Q, O, bk), **kw)


# ------------------------------------------------------------------ check
def check():
    ds, qs, B, O = load_cell("bge-small", "clinc150")
    Q = qs["eval"][0]
    a = C.centring_inverted_softmax(Q, O, B)
    p = H.cis_parts(Q, O, B)
    assert np.allclose(a, p["Lq"]), "cis_parts != frozen cIS"
    g = H.group_optkm(Q, O, B, 12)
    n = H.hcis(Q, O, B, g, lam=0, local_beta=False, local_bank=False)
    agree = float((n.argmax(1) == a.argmax(1)).mean())
    print(f"nesting identity (all local switches off): argmax agreement with cIS = {agree:.6f}")
    assert agree == 1.0
    print("shapes", Q.shape, O.shape, B.shape, "fit", qs["fit"][0].shape, "oos", None if qs["oos"] is None else qs["oos"].shape)
    (OUT / "check.txt").write_text(f"cis_parts == frozen cIS: True\nnesting argmax agreement: {agree}\n")


# ------------------------------------------------------------------ select (CLINC150 half A only)
def select():
    rows = []
    for enc in SEL_ENCODERS:
        ds, qs, B, O = load_cell(enc, "clinc150")
        QA, yA = qs["fit"]
        idx = np.arange(len(ds.options))
        base, _, _ = evaluate_subset(QA, yA, None, O, B, idx, C.centring_inverted_softmax)
        rows.append(dict(encoder=enc, method="cis", grouping="", m=np.nan, lam=np.nan, accuracy=base["accuracy"]))
        for kind in ["optkm", "bankconf"]:
            for m in [0.5, 1.0, 2.0]:
                gf = grouper(kind, m)
                for lam in [0.0, 0.5, 1.0]:
                    r, _, _ = evaluate_subset(QA, yA, None, O, B, idx, hcis_fn(gf, lam=lam))
                    rows.append(dict(encoder=enc, method="hcis", grouping=kind, m=m, lam=lam, accuracy=r["accuracy"]))
        gf = grouper("domain", names=ds.options)
        for lam in [0.0, 0.5, 1.0]:
            r, _, _ = evaluate_subset(QA, yA, None, O, B, idx, hcis_fn(gf, lam=lam))
            rows.append(dict(encoder=enc, method="hcis", grouping="domain", m=np.nan, lam=lam, accuracy=r["accuracy"]))
        print(f"[select] {enc} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "select_rows.csv", index=False)
    mean = df.groupby(["method", "grouping", "m", "lam"], dropna=False)["accuracy"].mean().reset_index()
    mean.to_csv(OUT / "select_mean.csv", index=False)
    lab = mean[(mean.method == "hcis") & (mean.grouping != "domain")].copy()
    lab["key"] = list(zip(-lab.accuracy.round(6), lab.lam, lab.m))
    best = lab.sort_values("key").iloc[0]
    dom = mean[mean.grouping == "domain"].copy()
    dom["key"] = list(zip(-dom.accuracy.round(6), dom.lam))
    bdom = dom.sort_values("key").iloc[0]
    sel = {"grouping": best.grouping, "m": float(best.m), "lam": float(best.lam), "fit_acc": float(best.accuracy),
           "domain_lam": float(bdom.lam), "domain_fit_acc": float(bdom.accuracy),
           "cis_fit_acc": float(mean[mean.method == "cis"].accuracy.iloc[0])}
    (OUT / "selected.json").write_text(json.dumps(sel, indent=1))
    print(mean.sort_values("accuracy", ascending=False).to_string(index=False))
    print("SELECTED", sel)


def selected():
    return json.loads((OUT / "selected.json").read_text())


def methods(ds_name, names, kmax: bool):
    s = selected()
    gsel = grouper(s["grouping"], s["m"])
    lam_abl = s["lam"] if s["lam"] > 0 else 0.5
    M = {
        "raw": C.raw,
        "cis": C.centring_inverted_softmax,
        "sinkhorn": C.sinkhorn,
        "hcis": hcis_fn(gsel, lam=s["lam"]),
        "mp_z": H.mp_z,
        "cis_optbeta": H.cis_optbeta,
        "mix_cis_ot": H.mix_cis_ot,
    }
    if ds_name == "clinc150":
        M["hcis_domain"] = hcis_fn(grouper("domain", names=names), lam=s["domain_lam"])
    if kmax:
        M.update({
            "abl_L1_centre_only": hcis_fn(gsel, lam=lam_abl, local_beta=False, local_bank=False),
            "abl_L2_beta_only": hcis_fn(gsel, lam=0.0, local_beta=True, local_bank=False),
            "abl_L3_bank_only": hcis_fn(gsel, lam=0.0, local_beta=False, local_bank=True),
            "abl_hard_routing": hcis_fn(gsel, lam=s["lam"], hard=True),
            "abl_nest_all_off": hcis_fn(gsel, lam=0.0, local_beta=False, local_bank=False),
        })
    return M


# ------------------------------------------------------------------ diagnostics
def bias_ceiling(LA, yA, LB, yB):
    """D3: K free biases + one temperature fitted WITH LABELS on half A on top of cIS logits."""
    K = LA.shape[1]

    def f(x):
        t, b = np.exp(x[0]), x[1:]
        Z = t * LA + b
        lp = log_softmax(Z, axis=1)
        nll = -lp[np.arange(len(yA)), yA].mean() + 1e-3 * (b ** 2).mean()
        P = np.exp(lp)
        P[np.arange(len(yA)), yA] -= 1
        P /= len(yA)
        gb = P.sum(0) + 2e-3 * b / K
        gt = (P * LA).sum() * t
        return nll, np.r_[gt, gb]

    x = minimize(f, np.zeros(K + 1), jac=True, method="L-BFGS-B").x
    pred = (np.exp(x[0]) * LB + x[1:]).argmax(1)
    return float((pred == yB).mean())


def locality(pred, gold, groups):
    err = pred != gold
    same = float((groups[pred[err]] == groups[gold[err]]).mean())
    sizes = np.bincount(groups)
    K = len(groups)
    chance = float(((sizes[groups[gold[err]]] - 1) / (K - 1)).mean())
    return same, chance, int(err.sum())


# ------------------------------------------------------------------ kmax
def kmax():
    rows, stat_rows, diag = [], [], []
    for ds_name in DATASETS:
        for enc in OPEN:
            ds, qs, B, O = load_cell(enc, ds_name)
            (QB, yB), (QA, yA), Qoos = qs["eval"], qs["fit"], qs["oos"]
            idx = np.arange(len(ds.options))
            correct = {}
            for name, fn in methods(ds_name, ds.options, kmax=True).items():
                t0 = time.time()
                r, keep, cor = evaluate_subset(QB, yB, Qoos, O, B, idx, fn)
                r.update(dataset=ds_name, encoder=enc, method=name, seconds=round(time.time() - t0, 2))
                rows.append(r)
                correct[name] = cor
            np.savez(OUT / f"correct_kmax__{enc}__{ds_name}.npz", **correct)
            for name, cor in correct.items():
                if name == "cis":
                    continue
                mc = ST.mcnemar_exact(correct["cis"], cor)
                bs = ST.paired_bootstrap(lambda i: cor[i].mean() - correct["cis"][i].mean(), len(cor))
                stat_rows.append(dict(dataset=ds_name, encoder=enc, method=name, diff_vs_cis=bs["point"],
                                      lo=bs["lo"], hi=bs["hi"], mcnemar_p=mc["p"], n_won=mc["n01"], n_lost=mc["n10"]))
            # diagnostics
            pred = C.centring_inverted_softmax(QB, O, B).argmax(1)
            d = dict(dataset=ds_name, encoder=enc, n_eval=len(yB),
                     cis_acc=float((pred == yB).mean()),
                     bias_ceiling_acc=bias_ceiling(C.centring_inverted_softmax(QA, O, B), yA,
                                                   C.centring_inverted_softmax(QB, O, B), yB))
            G = H.n_groups(len(O), 1.0)
            gsets = {"optkm": H.group_optkm(QB, O, B, G), "bankconf": H.group_bankconf(QB, O, B, G)}
            if ds_name == "clinc150":
                gsets["domain"] = grouper("domain", names=ds.options)(QB, O, B)
            for k, g in gsets.items():
                same, chance, nerr = locality(pred, yB, H.relabel(g))
                d[f"err_same_{k}"], d[f"err_chance_{k}"] = same, chance
            d["n_err"] = nerr
            diag.append(d)
            print(f"[kmax] {ds_name} {enc} done", flush=True)
    pd.DataFrame(rows).drop(columns=["top_options"], errors="ignore").to_csv(OUT / "kmax_rows.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(OUT / "kmax_vs_cis.csv", index=False)
    pd.DataFrame(diag).to_csv(OUT / "diagnostics.csv", index=False)


# ------------------------------------------------------------------ ksub
def ksub():
    rows = []
    for ds_name in DATASETS:
        subsets = load_subsets(ds_name)
        for enc in OPEN:
            ds, qs, B, O = load_cell(enc, ds_name)
            (QB, yB), Qoos = qs["eval"], qs["oos"]
            n2i = {n: i for i, n in enumerate(ds.options)}
            for K in [8, 32, 64]:
                # Slimmed after the full sweep proved too slow (~2.5 h): first N_SUB of the 30 frozen
                # subsets, and only the methods needed for the "gain grows with K" check.
                for si, names in enumerate(subsets[K][:N_SUB]):
                    idx = np.array([n2i[n] for n in names])
                    for name, fn in methods(ds_name, names, kmax=False).items():
                        if name not in KSUB_METHODS:
                            continue
                        r, _, _ = evaluate_subset(QB, yB, Qoos, O, B, idx, fn)
                        r.update(dataset=ds_name, encoder=enc, method=name, K=K, subset=si)
                        rows.append(r)
                print(f"[ksub] {ds_name} {enc} K={K} done", flush=True)
            pd.DataFrame(rows).drop(columns=["top_options"], errors="ignore").to_csv(OUT / "ksub_rows.csv", index=False)


# ------------------------------------------------------------------ sink: is Sinkhorn's edge the balanced batch?
def imbalanced_idx(y, K, seed, alpha=1.0):
    """Keep a Zipf(alpha) share of each option's queries (option ranks permuted by seed)."""
    rng = np.random.default_rng(seed)
    rank = rng.permutation(K) + 1
    frac = (1.0 / rank ** alpha) / (1.0 / rank ** alpha).max()
    keep = []
    for j in range(K):
        q = np.flatnonzero(y == j)
        if len(q):
            keep += rng.choice(q, max(1, int(round(frac[j] * len(q)))), replace=False).tolist()
    return np.sort(np.array(keep))


def sink():
    M = {"raw": C.raw, "cis": C.centring_inverted_softmax, "sinkhorn": C.sinkhorn,
         "sinkhorn_inductive": H.sinkhorn_inductive, "hcis": methods("banking77", None, kmax=False)["hcis"]}
    rows = []
    for ds_name in DATASETS:
        for enc in OPEN:
            ds, qs, B, O = load_cell(enc, ds_name)
            (QB, yB), Qoos = qs["eval"], qs["oos"]
            idx = np.arange(len(ds.options))
            for mix, seeds in [("balanced", [None]), ("zipf1", [0, 1, 2, 3, 4])]:
                for sd in seeds:
                    k = np.arange(len(yB)) if sd is None else imbalanced_idx(yB, len(ds.options), sd)
                    for name, fn in M.items():
                        r, _, _ = evaluate_subset(QB[k], yB[k], Qoos, O, B, idx, fn)
                        r.update(dataset=ds_name, encoder=enc, method=name, mix=mix, seed=sd)
                        rows.append(r)
            print(f"[sink] {ds_name} {enc} done", flush=True)
    pd.DataFrame(rows).drop(columns=["top_options"], errors="ignore").to_csv(OUT / "sink_rows.csv", index=False)


if __name__ == "__main__":
    {"check": check, "select": select, "kmax": kmax, "ksub": ksub, "sink": sink}[sys.argv[1]]()
