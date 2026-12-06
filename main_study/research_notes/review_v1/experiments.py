"""review_v1 experiments (research_notes/review_v1/DESIGN.md). EXPLORATORY; cached embeddings only.

    python research_notes/review_v1/experiments.py run <held|batch|null|hubs|skew|jobbert|h5|an3>
    python research_notes/review_v1/experiments.py score       -> results/review_v1/verdicts.json

"skew" serves both E-hubs (skew part) and E-prior (E3 design); "jobbert" is E-prior on E4's NB/NT cell.
Every embedding must already be cached: a missing cache entry raises instead of embedding or calling an API.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from scipy.stats import skew
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_notes" / "credibility"))
sys.path.insert(0, str(ROOT / "scripts"))

import hubharness.encoders as E                      # noqa: E402
import hubharness.run as RUN                         # noqa: E402
import hubharness.splits as SPL                      # noqa: E402
from hubharness import corrections as C, corrections_ext as X, data as D, metrics as M  # noqa: E402
from hubharness.options import option_texts          # noqa: E402
from hubharness.subsets import load_subsets          # noqa: E402
from common import SEED as E3_SEED, acc, sinkhorn_prior   # noqa: E402  (credibility helpers)

OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
API3 = ["openai-large", "openai-small", "gemini"]
FROZEN7 = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn",
           "centring_inverted_softmax"]
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
BAL = ["clinc150", "banking77"]
OUT = ROOT / "results" / "review_v1"
SEED = 20261204
TOL = 0.003
EXT = {"mutual_proximity": None, "nicdm": 100, "dis": 1.0, "knn_smooth": 0.5}   # results/ext/selection.json
X.register(EXT)


# ------------------------------------------------------------------ cache-only embedding
_real_embed = E.embed


def cached_embed(encoder, texts, role, tag="", batch_size=64):
    spec = E.ENCODERS[encoder]
    prefix = spec.query_prefix if role == "query" else spec.option_prefix
    f = E.CACHE_DIR / spec.name / f"{tag}__{role}__{E._key(spec, texts, prefix)}.npy"
    if not f.exists():
        raise FileNotFoundError(f"not cached (refusing to embed): {encoder} {tag}")
    return np.load(f)


def has_cache(encoder, texts, role, tag):
    try:
        cached_embed(encoder, texts, role, tag)
        return True
    except FileNotFoundError:
        return False


E.embed = RUN.embed = SPL.embed = cached_embed


def load(enc, name):
    ds = D.load(name)
    bidx = RUN.bank_indices(len(ds.train_text), 5000, 0)
    B = cached_embed(enc, [ds.train_text[i] for i in bidx], "query", f"{name}_bank5000s0")
    O = cached_embed(enc, option_texts(name, ds.options, "name_def"), "option", f"{name}_opt_name_def")
    Qin = cached_embed(enc, ds.test_in_text, "query", f"{name}_test_in")
    gold = np.asarray(ds.test_in_label)
    Qoos = (cached_embed(enc, ds.test_oos_text, "query", f"{name}_test_oos")
            if ds.test_oos_text and has_cache(enc, ds.test_oos_text, "query", f"{name}_test_oos") else None)
    vt, vl = SPL.val_in(ds)
    Qval = cached_embed(enc, vt, "query", f"{name}_val_in")
    voos = [x for x, l in zip(ds.val_text, ds.val_label) if l < 0]
    Qvoos = cached_embed(enc, voos, "query", f"{name}_val_oos") if voos and has_cache(enc, voos, "query", f"{name}_val_oos") else None
    return dict(ds=ds, B=B, O=O, Qin=Qin, gold=gold, Qoos=Qoos, Qval=Qval, vl=vl, Qvoos=Qvoos)


def save(df, sub, name):
    d = OUT / sub
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / name, index=False)
    print(f"-> {d / name}", flush=True)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


# ------------------------------------------------------------------ E-held
def run_held():
    rows = []
    for name in DATASETS:
        for enc in OPEN + API3:
            L = load(enc, name)
            idx = np.arange(len(L["ds"].options))
            for c in ["raw"] + FROZEN7:
                r, _, _ = RUN.evaluate_subset(L["Qval"], L["vl"], L["Qvoos"], L["O"], L["B"], idx, C.CORRECTIONS[c])
                rows.append(dict(dataset=name, encoder=enc, correction=c, val_accuracy=r["accuracy"],
                                 val_oos_in_batch=L["Qvoos"] is not None))
            print(f"[held {name} {enc}] done", flush=True)
    save(pd.DataFrame(rows), "held", "val_kmax.csv")


def score_held():
    from analyse import h1_cell
    sc = pd.read_csv(ROOT / "results/phase1/analysis/scaling.csv")
    sc = sc[sc.option_text == "name_def"]
    val = pd.read_csv(OUT / "held/val_kmax.csv")
    out, choices = {}, []
    for var, (cands_drop, on) in {"V0": ([], "test"), "V1": ([], "val"), "V2": (["sinkhorn"], "test"),
                                  "V3": (["sinkhorn"], "val")}.items():
        passes = {}
        for enc in OPEN + API3:
            n_ds = 0
            for name in DATASETS:
                g = sc[(sc.encoder == enc) & (sc.dataset == name) & (sc.correction != "raw")]
                g = g[~g.correction.isin(cands_drop)]
                kmax = g.K.max()
                if on == "test":
                    t = g[g.K == kmax][["correction", "accuracy"]]
                else:
                    t = val[(val.encoder == enc) & (val.dataset == name) & (val.correction != "raw")
                            & ~val.correction.isin(cands_drop)].rename(columns={"val_accuracy": "accuracy"})
                best = t.sort_values(["accuracy", "correction"], ascending=[False, True], kind="stable").iloc[0].correction
                gaps = g[g.correction == best].sort_values("K").gap.tolist()
                ok = h1_cell(gaps)
                n_ds += ok
                choices.append(dict(variant=var, encoder=enc, dataset=name, best=best, h1_cell=ok,
                                    gap_k8=gaps[0] * 100, gap_kmax=gaps[-1] * 100))
            passes[enc] = n_ds >= 3
        n_open = sum(passes[e] for e in OPEN)
        out[var] = dict(open_encoders_passing=n_open, H1_supported=n_open >= 3, reviewer_bar_4of5=n_open >= 4,
                        H8_all_api_pass=all(passes[e] for e in API3), per_encoder=passes)
    ch = pd.DataFrame(choices)
    save(ch, "held", "choices.csv")
    v0 = ch[ch.variant == "V0"].set_index(["encoder", "dataset"]).best
    for var in ("V1", "V3"):
        vv = ch[ch.variant == var].set_index(["encoder", "dataset"]).best
        ref = v0 if var == "V1" else ch[ch.variant == "V2"].set_index(["encoder", "dataset"]).best
        out[var]["choice_differs_from_test_choice_open"] = int(sum(vv.loc[(e, d)] != ref.loc[(e, d)]
                                                                  for e in OPEN for d in DATASETS))
    out["V0_reproduces_frozen"] = out["V0"]["open_encoders_passing"] == 5
    out["E-held-1"] = "supported" if all(out[v]["H1_supported"] for v in ("V1", "V2", "V3")) else "not supported"
    return out


# ------------------------------------------------------------------ E-batch
def run_batch():
    rows = []
    for name in BAL:
        for enc in OPEN:
            L = load(enc, name)
            q, g, O, B = L["Qin"], L["gold"], L["O"], L["B"]
            S, Bs = q @ O.T, B @ O.T
            cis = acc(C.centring_inverted_softmax(q, O, B), g)
            full = acc(C.sinkhorn_from_scores(S, Bs), g)
            rows.append(dict(dataset=name, encoder=enc, b="full", n_scored=len(g), sinkhorn=full, cis=cis))
            for b in (16, 64, 256, 1024):
                rng = np.random.default_rng([SEED, BAL.index(name), b])
                R = math.ceil(2 * len(g) / b)
                right = 0
                for _ in range(R):
                    ids = rng.integers(0, len(g), b)
                    right += int((C.sinkhorn_from_scores(S[ids], Bs).argmax(1) == g[ids]).sum())
                rows.append(dict(dataset=name, encoder=enc, b=str(b), n_scored=R * b, sinkhorn=right / (R * b), cis=cis))
            print(f"[batch {name} {enc}] done", flush=True)
    save(pd.DataFrame(rows), "batch", "batch.csv")


def score_batch():
    d = pd.read_csv(OUT / "batch/batch.csv")
    d["gap"] = (d.sinkhorn - d.cis) * 100
    m = d.groupby(["dataset", "b"]).gap.mean()
    order = ["16", "64", "256", "1024", "full"]
    r1 = all(m.loc[(n, "16")] < 0.5 for n in BAL)
    r2 = all(all(np.diff([m.loc[(n, b)] for b in order]) >= 0) for n in BAL)
    rows = pd.read_csv(ROOT / "results/phase1/rows.csv")
    k = rows[(rows.option_text == "name_def") & (rows.dataset == "clinc150") & (rows.K == 150) & rows.encoder.isin(OPEN)]
    k = k.pivot_table(index="encoder", columns="correction", values="accuracy")
    frozen_gap = float(((k.sinkhorn - k.centring_inverted_softmax) * 100).mean())
    return {"E-batch-1": "supported" if r1 else "not supported", "E-batch-2": "supported" if r2 else "not supported",
            "mean_gap_pts": {f"{n}|b={b}": round(float(m.loc[(n, b)]), 2) for n in BAL for b in order},
            "E-batch-3": {"clinc150_full_batch_no_oos_gap": round(float(m.loc[("clinc150", "full")]), 2),
                          "clinc150_frozen_kmax_gap_oos_in_batch": round(frozen_gap, 2)}}


# ------------------------------------------------------------------ E-null
def run_null():
    rows, nulls = [], []
    for name in BAL:
        ds = D.load(name)
        subsets = load_subsets(name)
        n2i = {n: i for i, n in enumerate(ds.options)}
        Kmax = len(ds.options)
        for enc in OPEN:
            L = load(enc, name)
            S_all = L["Qin"] @ L["O"].T
            for K, sets in sorted(subsets.items()):
                for si, names in enumerate(sets):
                    idx = np.array([n2i[n] for n in names])
                    remap = -np.ones(Kmax, int)
                    remap[idx] = np.arange(K)
                    keep = remap[L["gold"]] >= 0
                    S, g = S_all[keep][:, idx], remap[L["gold"][keep]]
                    pred = S.argmax(1)
                    n = len(g)
                    Cm = np.zeros((K, K))
                    np.add.at(Cm, (g, pred), 1)
                    off = Cm - np.diag(np.diag(Cm))
                    null_cnt = np.diag(Cm) + 0.5 * (off.sum(0) + off.sum(1))
                    br_obs = np.bincount(pred, minlength=K).max() / (n / K)
                    br_null = null_cnt.max() / (n / K)
                    top5 = np.argpartition(-S, 5, axis=1)[:, :5]
                    nk = np.bincount(top5.ravel(), minlength=K)
                    rows.append(dict(dataset=name, encoder=enc, K=K, subset=si, n=n, busiest_ratio=br_obs,
                                     busiest_ratio_null=br_null, excess=br_obs / br_null, skew_n5=float(skew(nk))))
                    if K == Kmax:
                        rng = np.random.default_rng([SEED, BAL.index(name), OPEN.index(enc)])
                        sims = [float(skew(np.bincount(np.argsort(rng.random((n, K)), axis=1)[:, :5].ravel(), minlength=K)))
                                for _ in range(200)]
                        nulls.append(dict(dataset=name, encoder=enc, null_skew_p95=float(np.percentile(sims, 95)),
                                          null_skew_mean=float(np.mean(sims))))
            print(f"[null {name} {enc}] done", flush=True)
    save(pd.DataFrame(rows), "null", "null_rows.csv")
    save(pd.DataFrame(nulls), "null", "nk_null.csv")


def score_null():
    d = pd.read_csv(OUT / "null/null_rows.csv")
    nn = pd.read_csv(OUT / "null/nk_null.csv").set_index(["dataset", "encoder"])
    m = d.groupby(["dataset", "encoder", "K"])[["excess", "skew_n5"]].mean()
    ok1 = ok2 = ok3 = True
    per = {}
    for name in BAL:
        Ks = sorted(d[d.dataset == name].K.unique())
        k8, kmax = Ks[0], Ks[-1]
        e_max = [m.loc[(name, e, kmax), "excess"] for e in OPEN]
        e_8 = [m.loc[(name, e, k8), "excess"] for e in OPEN]
        s_max = [m.loc[(name, e, kmax), "skew_n5"] for e in OPEN]
        s_8 = [m.loc[(name, e, k8), "skew_n5"] for e in OPEN]
        p95 = [nn.loc[(name, e), "null_skew_p95"] for e in OPEN]
        ok1 &= sum(x > 1 for x in e_max) >= 4
        ok2 &= sum(a > b for a, b in zip(e_max, e_8)) >= 4
        ok3 &= all(a > b for a, b in zip(s_max, p95)) and sum(a > b for a, b in zip(s_max, s_8)) >= 4
        per[name] = {e: dict(excess_k8=round(float(b), 3), excess_kmax=round(float(a), 3),
                             skew_n5_k8=round(float(c), 2), skew_n5_kmax=round(float(s), 2), null_p95=round(float(p), 2))
                     for e, a, b, s, c, p in zip(OPEN, e_max, e_8, s_max, s_8, p95)}
    return {"E-null-1": "supported" if ok1 else "not supported", "E-null-2": "supported" if ok2 else "not supported",
            "E-null-3": "supported" if ok3 else "not supported", "per_encoder": per,
            "mean_excess_by_K": {f"{n}|K={k}": round(float(x), 3)
                                 for (n, k), x in d.groupby(["dataset", "K"]).excess.mean().items()}}


# ------------------------------------------------------------------ E-hubs (balanced)
HUB_METHODS = ["raw", "x_mutual_proximity", "x_nicdm", "x_dis", "centring_inverted_softmax", "x_knn_smooth"]


def run_hubs():
    rows = []
    for name in DATASETS:
        for enc in OPEN:
            L = load(enc, name)
            idx = np.arange(len(L["ds"].options))
            for c in HUB_METHODS:
                r, _, _ = RUN.evaluate_subset(L["Qin"], L["gold"], L["Qoos"], L["O"], L["B"], idx, C.CORRECTIONS[c])
                rows.append(dict(dataset=name, encoder=enc, correction=c, accuracy=r["accuracy"],
                                 busiest_ratio=r["busiest_ratio"]))
            print(f"[hubs {name} {enc}] done", flush=True)
    save(pd.DataFrame(rows), "hubs", "balanced.csv")


# ------------------------------------------------------------------ E3-design skew (E-hubs skew + E-prior)
def tempered_prior(S, Bs, pi):
    beta = C.scale_free_beta(Bs, C.IS_C)
    return log_softmax(beta * S, axis=1) + np.log(pi)[None, :]


def run_skew():
    S_GRID, SEEDS, NB = [0.0, 0.5, 1.0, 1.5], [0, 1, 2], 2000
    E3DS = ["clinc150", "banking77"]
    rows = []
    for name in E3DS:
        ds = D.load(name)
        K = len(ds.options)
        tl = np.asarray(ds.train_label)
        pools = [np.flatnonzero(tl == j) for j in range(K)]
        gold_all = np.asarray(ds.test_in_label)
        tests = [np.flatnonzero(gold_all == j) for j in range(K)]
        for enc in OPEN:
            P = RUN.train_pool(enc, name, ds)
            Qin = cached_embed(enc, ds.test_in_text, "query", f"{name}_test_in")
            O = cached_embed(enc, option_texts(name, ds.options, "name_def"), "option", f"{name}_opt_name_def")
            for s in S_GRID:
                for seed in SEEDS:
                    # identical RNG sequence to research_notes/credibility/e3_zipf.py
                    rng = np.random.default_rng([E3_SEED, E3DS.index(name), int(s * 10), seed])
                    pi = np.empty(K)
                    pi[rng.permutation(K)] = np.arange(1, K + 1, dtype=float) ** (-s)
                    pi /= pi.sum()
                    bl = rng.choice(K, NB, p=pi)
                    B = P[[rng.choice(pools[j]) for j in bl]]
                    el = rng.choice(K, len(gold_all), p=pi)
                    qi = np.array([rng.choice(tests[j]) for j in el])
                    q, g = Qin[qi], gold_all[qi]
                    est = np.bincount(C.centring(B, O, B).argmax(1), minlength=K) + 1.0
                    est /= est.sum()
                    S, Bs = q @ O.T, B @ O.T
                    methods = {"raw": lambda: S, "inverted_softmax": lambda: C.inverted_softmax(q, O, B)}
                    for c in HUB_METHODS[1:]:
                        methods[c] = lambda c=c: C.CORRECTIONS[c](q, O, B)
                    for tag, p in (("oracle", pi), ("est", est)):
                        methods[f"raw+prior_untempered+{tag}"] = lambda p=p: S + np.log(p)[None, :]
                        methods[f"raw+prior_tempered+{tag}"] = lambda p=p: tempered_prior(S, Bs, p)
                        methods[f"sinkhorn+{tag}"] = lambda p=p: sinkhorn_prior(q, O, B, p)
                    for m, f in methods.items():
                        rows.append(dict(dataset=name, encoder=enc, s=s, seed=seed, method=m, accuracy=acc(f(), g)))
                print(f"[skew {name} {enc} s={s}] done", flush=True)
    save(pd.DataFrame(rows), "skew", "skew.csv")


def run_jobbert():
    from hubharness import data_ext as DX
    DX.install()
    nat = D.load("jobbert_esco")
    K = len(nat.options)
    pi = np.bincount([l for l in nat.train_label if l >= 0], minlength=K) + 1.0
    pi /= pi.sum()
    rows = []
    for enc in OPEN:
        O = cached_embed(enc, option_texts("jobbert_esco", nat.options, "name_def"), "option", "jobbert_esco_opt_name_def")
        B = cached_embed(enc, [nat.train_text[i] for i in RUN.bank_indices(len(nat.train_text), 3000, 0)], "query",
                         "jobbert_esco_bank3000s0")
        q, g = cached_embed(enc, nat.test_in_text, "query", "jobbert_esco_test_in"), np.asarray(nat.test_in_label)
        S, Bs = q @ O.T, B @ O.T
        for m, f in {"raw": lambda: S, "raw+prior_untempered": lambda: S + np.log(pi)[None, :],
                     "raw+prior_tempered": lambda: tempered_prior(S, Bs, pi),
                     "sinkhorn+prior": lambda: sinkhorn_prior(q, O, B, pi)}.items():
            rows.append(dict(encoder=enc, cell="NB/NT", method=m, accuracy=acc(f(), g)))
        print(f"[jobbert {enc}] done", flush=True)
    save(pd.DataFrame(rows), "prior", "jobbert.csv")


def score_hubs_prior():
    out = {}
    bal = pd.read_csv(OUT / "hubs/balanced.csv").pivot_table(index=["dataset", "encoder"], columns="correction",
                                                             values="accuracy")
    mean = bal.mean() * 100
    ref = max(mean["centring_inverted_softmax"], mean["x_knn_smooth"])
    out["E-hubs-1"] = "supported" if all(mean[c] <= ref for c in ("x_mutual_proximity", "x_nicdm", "x_dis")) else "not supported"
    out["balanced_mean_acc_pts"] = {c: round(float(x), 2) for c, x in mean.items()}
    out["balanced_cells_beating_raw"] = {c: int((bal[c] > bal["raw"]).sum()) for c in bal.columns if c != "raw"}
    sk = pd.read_csv(OUT / "skew/skew.csv")
    a = sk.groupby(["dataset", "encoder", "s", "method"]).accuracy.mean().unstack("method")
    gain = a.drop(columns="raw").sub(a["raw"], axis=0) * 100
    gm = gain.groupby(level=["dataset", "s"]).mean()
    h2 = all(gm.loc[(d, s), "x_dis"] < 0 and gm.loc[(d, s), "x_mutual_proximity"] >= 0 and gm.loc[(d, s), "x_nicdm"] >= 0
             for d in BAL for s in (1.0, 1.5))
    out["E-hubs-2"] = "supported" if h2 else "not supported"
    out["skew_mean_gain_pts"] = {f"{d}|s={s}": {m: round(float(x), 2) for m, x in gm.loc[(d, s)].items()}
                                 for d in BAL for s in (0.0, 0.5, 1.0, 1.5)}
    rec = {}
    for d in BAL:
        for s in (1.0, 1.5):
            sg = gm.loc[(d, s), "sinkhorn+oracle"]
            if sg > 0:
                rec[f"{d}|s={s}"] = round(float(gm.loc[(d, s), "raw+prior_tempered+oracle"] / sg), 3)
    out["E-prior-1"] = "supported" if rec and all(r >= 0.5 for r in rec.values()) else "not supported"
    out["E-prior-1_recovery"] = rec
    out["E-prior-3"] = "supported" if all(gm.loc[(d, s), "raw+prior_tempered+oracle"] >= gm.loc[(d, s), "raw+prior_untempered+oracle"]
                                          for d in BAL for s in (0.5, 1.0, 1.5)) else "not supported"
    jb = pd.read_csv(OUT / "prior/jobbert.csv").pivot_table(index="encoder", columns="method", values="accuracy")
    jg = (jb.drop(columns="raw").sub(jb["raw"], axis=0) * 100).mean()
    out["E-prior-2"] = "supported" if jg["sinkhorn+prior"] > 0 and jg["raw+prior_tempered"] >= 0.5 * jg["sinkhorn+prior"] else "not supported"
    out["jobbert_mean_gain_pts"] = {m: round(float(x), 2) for m, x in jg.items()}
    # reproduction check against E3 (raw and oracle Sinkhorn must match the credibility run)
    e3 = pd.read_csv(ROOT / "results/credibility/e3/clinc150.csv")
    mine = sk[(sk.dataset == "clinc150") & sk.method.isin(["raw", "sinkhorn+oracle"])]
    j = mine.merge(e3[e3.method.isin(["raw", "sinkhorn+oracle"])], on=["dataset", "encoder", "s", "seed", "method"])
    out["e3_reproduction_max_abs_diff"] = float((j.accuracy_x - j.accuracy_y).abs().max()) if len(j) else None
    return out


# ------------------------------------------------------------------ E-H5
def run_h5():
    rows = []
    for enc in OPEN + API3:
        L = load(enc, "clinc150")
        K = len(L["ds"].options)
        vp = np.bincount((L["Qval"] @ L["O"].T).argmax(1), minlength=K)
        top = np.argsort(-vp, kind="stable")[:10]
        op = (L["Qoos"] @ L["O"].T).argmax(1)
        k = int(np.isin(op, top).sum())
        lo, hi = wilson(k, len(op))
        tp = np.bincount((L["Qin"] @ L["O"].T).argmax(1), minlength=K)
        top_test = np.argsort(-tp, kind="stable")[:10]
        rows.append(dict(encoder=enc, n_oos=len(op), absorbed=k / len(op), lo=lo, hi=hi,
                         absorbed_test_selected=float(np.isin(op, top_test).mean()),
                         hub_overlap_val_test=len(set(top) & set(top_test))))
        print(f"[h5 {enc}] done", flush=True)
    save(pd.DataFrame(rows), "h5", "h5.csv")


def score_h5():
    d = pd.read_csv(OUT / "h5/h5.csv").set_index("encoder")
    n = int((d.loc[OPEN, "lo"] > 10 / 150).sum())
    return {"E-H5-1": "supported" if n >= 3 else "not supported", "open_encoders_lo_above_6.7pct": n,
            "reviewer_bar_4of5": n >= 4,
            "rows": {e: {k: round(float(v), 4) for k, v in r.items()} for e, r in d.iterrows()}}


# ------------------------------------------------------------------ An3
def run_an3():
    rows = []
    for name in DATASETS:
        for enc in OPEN:
            L = load(enc, name)
            K = len(L["ds"].options)
            Sv, St, g = L["Qval"] @ L["O"].T, L["Qin"] @ L["O"].T, L["gold"]
            T = M.fit_temperature(Sv, L["vl"])
            P = softmax(St / T, axis=1)
            conf, pred = P.max(1), P.argmax(1)
            err = pred != g
            hubs = {"test": np.array(M.concentration(pred, g, K)["top_options"]),
                    "val": np.argsort(-np.bincount(Sv.argmax(1), minlength=K), kind="stable")[:10]}
            for src, top in hubs.items():
                hub = err & np.isin(pred, top)
                non = err & ~np.isin(pred, top)
                r = dict(dataset=name, encoder=enc, hubs_from=src, T=T, n=len(g), n_err=int(err.sum()),
                         n_hub_err=int(hub.sum()), n_nonhub_err=int(non.sum()))
                if hub.sum() >= 20 and non.sum() >= 20:
                    y = np.r_[np.ones(hub.sum()), np.zeros(non.sum())]
                    r["auroc_hub_gt_nonhub"] = float(roc_auc_score(y, np.r_[conf[hub], conf[non]]))
                    r["median_ratio_hub_over_nonhub"] = float(np.median(conf[hub]) / np.median(conf[non]))
                    r["hub_share_all_errors"] = float(hub.sum() / err.sum())
                    for cov in (0.9, 0.8):
                        keep = conf >= np.quantile(conf, 1 - cov)
                        e_k = err & keep
                        r[f"hub_share_retained_errors_cov{int(cov * 100)}"] = float((hub & keep).sum() / max(e_k.sum(), 1))
                        r[f"selective_acc_cov{int(cov * 100)}"] = float((~err & keep).sum() / keep.sum())
                rows.append(r)
            print(f"[an3 {name} {enc}] done", flush=True)
    save(pd.DataFrame(rows), "an3", "an3.csv")


def score_an3():
    d = pd.read_csv(OUT / "an3/an3.csv")
    out = {}
    for src in ("test", "val"):
        e = d[(d.hubs_from == src) & d.auroc_hub_gt_nonhub.notna()]
        n = len(e)
        a1 = int((e.auroc_hub_gt_nonhub < 0.5).sum())
        a2 = int((e.hub_share_retained_errors_cov80 < e.hub_share_all_errors).sum())
        out[src] = dict(eligible_cells=n, excluded=d[(d.hubs_from == src) & d.auroc_hub_gt_nonhub.isna()][["dataset", "encoder"]].values.tolist(),
                        cells_auroc_below_half=a1, cells_share_drops_at_cov80=a2,
                        auroc_range=[round(float(e.auroc_hub_gt_nonhub.min()), 3), round(float(e.auroc_hub_gt_nonhub.max()), 3)],
                        median_ratio_range=[round(float(e.median_ratio_hub_over_nonhub.min()), 3),
                                            round(float(e.median_ratio_hub_over_nonhub.max()), 3)])
    t = out["test"]
    out["An3-1"] = "supported" if t["cells_auroc_below_half"] > t["eligible_cells"] / 2 else "not supported"
    out["An3-2"] = "supported" if t["cells_share_drops_at_cov80"] > t["eligible_cells"] / 2 else "not supported"
    return out


# ------------------------------------------------------------------ main
def score():
    v = {}
    for k, f, need in [("E-held", score_held, "held/val_kmax.csv"), ("E-batch", score_batch, "batch/batch.csv"),
                       ("E-null", score_null, "null/null_rows.csv"), ("E-hubs+E-prior", score_hubs_prior, "skew/skew.csv"),
                       ("E-H5", score_h5, "h5/h5.csv"), ("An3", score_an3, "an3/an3.csv")]:
        if (OUT / need).exists():
            v[k] = f()
    (OUT / "verdicts.json").write_text(json.dumps(v, indent=1, default=float))
    print(json.dumps(v, indent=1, default=float))


RUNS = {"held": run_held, "batch": run_batch, "null": run_null, "hubs": run_hubs, "skew": run_skew,
        "jobbert": run_jobbert, "h5": run_h5, "an3": run_an3}

if __name__ == "__main__":
    RUNS[sys.argv[2]]() if sys.argv[1] == "run" else score()
