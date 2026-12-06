"""review_v2 experiments (research_notes/review_v2/DESIGN.md). EXPLORATORY; cached embeddings only.

    python research_notes/review_v2/experiments.py run <label|placebo|plant|banks|prior>
    python research_notes/review_v2/experiments.py score       -> results/review_v2/verdicts.json

Reuses the frozen review_v1 script (hashed in research_notes/review_v1/FROZEN.sha256) for loading and the cache-only
embedding patch: a missing cache entry raises instead of embedding or calling an API.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("review_v1_experiments", ROOT / "research_notes/review_v1/experiments.py")
V1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V1)          # registers x_knn_smooth etc.; patches embed to cache-only

C, X, D, M, RUN, SPL = V1.C, V1.X, V1.D, V1.M, V1.RUN, V1.SPL
from hubharness.options import option_texts          # noqa: E402
from hubharness.subsets import load_subsets          # noqa: E402
from common import SEED as E3_SEED, sinkhorn_prior   # noqa: E402  (credibility helpers, on V1's sys.path)
from analyse import h1_cell                          # noqa: E402

OPEN, DATASETS, BAL = V1.OPEN, V1.DATASETS, V1.BAL
OUT = ROOT / "results" / "review_v2"
SEED = 20261205
MS = [1, 2, 5, 10]
SEEDS5 = [0, 1, 2, 3, 4]
WRONG = {"clinc150": "banking77", "banking77": "massive_en", "hwu64": "banking77", "massive_en": "banking77"}
CORR = {"centring": C.CORRECTIONS["centring"], "cis": C.CORRECTIONS["centring_inverted_softmax"],
        "sinkhorn": C.CORRECTIONS["sinkhorn"], "knn": C.CORRECTIONS["x_knn_smooth"], "csls": C.CORRECTIONS["csls"],
        "raw": C.CORRECTIONS["raw"]}
KNN_ALPHA = V1.EXT["knn_smooth"]


def save(df, sub, name):
    d = OUT / sub
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / name, index=False)
    print(f"-> {d / name}", flush=True)


def accu(S, g):
    return float((np.asarray(S).argmax(1) == g).mean())


def subsets_idx(name, ds, Ks=None):
    n2i = {n: i for i, n in enumerate(ds.options)}
    return {K: [np.array([n2i[x] for x in s]) for s in sets] for K, sets in load_subsets(name).items()
            if Ks is None or K in Ks}


def sub_q(gold, idx, K_all):
    remap = -np.ones(K_all, dtype=int)
    remap[idx] = np.arange(len(idx))
    keep = remap[gold] >= 0
    return keep, remap[gold[keep]]


def knn_nbrs(Q, bank, k=10, chunk=1024):
    """Neighbour indices exactly as hubharness.corrections_ext.knn_smooth computes them (option-independent)."""
    mu = bank.mean(axis=0, keepdims=True)
    Qc, Bc = C._norm(Q - mu), C._norm(bank - mu)
    Bc32 = Bc.astype(np.float32)
    out = np.empty((len(Q), k), dtype=int)
    for i in range(0, len(Qc), chunk):
        sim = Qc[i:i + chunk].astype(np.float32) @ Bc32.T
        out[i:i + chunk] = np.argpartition(-sim, k, axis=1)[:, :k]
    return out


def knn_fast(Q, O, bank, nbr, alpha=KNN_ALPHA):
    Qc, Oc, Bc = C._centre(Q, O, bank)
    pq = np.exp(X._cis_logpost(Qc, Oc, Bc))
    pb = np.exp(X._cis_logpost(Bc, Oc, Bc))
    return np.log((1 - alpha) * pq + alpha * pb[nbr].mean(axis=1) + 1e-300)


# ------------------------------------------------------------------ 1. labelled baseline and label budget
def proto(O, U, variant):
    if variant == "utt":
        P = np.stack([u.mean(0) for u in U])
    else:
        P = np.stack([np.vstack([O[j][None], u]).mean(0) for j, u in enumerate(U)])
    return C._norm(P)


def run_label():
    rows, agree = [], []
    for di, name in enumerate(DATASETS):
        ds = D.load(name)
        K = len(ds.options)
        tl = np.asarray(ds.train_label)
        rest = np.setdiff1d(np.arange(len(ds.train_text)), RUN.bank_indices(len(ds.train_text), 5000, 0))
        orders = {}
        for seed in SEEDS5:
            rng = np.random.default_rng([SEED, 1, di, seed])
            orders[seed] = [rng.permutation(rest[tl[rest] == j]) for j in range(K)]
        subs = subsets_idx(name, ds, Ks={8, K})
        for enc in OPEN:
            L = V1.load(enc, name)
            P = RUN.train_pool(enc, name, ds)
            Qin, gold, B, O = L["Qin"], L["gold"], L["B"], L["O"]
            nbr = knn_nbrs(Qin, B)
            # check the fast kNN smoothing against the frozen function at K_max
            a = knn_fast(Qin, O, B, nbr).argmax(1)
            b = CORR["knn"](Qin, O, B).argmax(1)
            agree.append(dict(dataset=name, encoder=enc, knn_fast_argmax_agreement=float((a == b).mean())))
            assert (a == b).mean() > 0.999, (name, enc, (a == b).mean())
            configs = [("none", 0, 0, O)]
            for variant in ("utt", "opt+utt"):
                for m in MS:
                    for seed in SEEDS5:
                        U = [P[orders[seed][j][:m]] for j in range(K)]
                        configs.append((variant, m, seed, proto(O, U, variant)))
            for variant, m, seed, Pr in configs:
                for Kk, sets in subs.items():
                    for si, idx in enumerate(sets):
                        keep, g = sub_q(gold, idx, K)
                        q, Ps, nb = Qin[keep], Pr[idx], nbr[keep]
                        for meth, S in (("raw", q @ Ps.T), ("centring", CORR["centring"](q, Ps, B)),
                                        ("cis", CORR["cis"](q, Ps, B)), ("knn", knn_fast(q, Ps, B, nb))):
                            rows.append(dict(dataset=name, encoder=enc, K=Kk, subset=si, variant=variant, m=m, seed=seed,
                                             method=meth, accuracy=accu(S, g)))
            print(f"[label {name} {enc}] done (min utterances per intent outside the bank: "
                  f"{min(len(o) for o in orders[0])})", flush=True)
    save(pd.DataFrame(rows), "label", "label.csv")
    save(pd.DataFrame(agree), "label", "knn_fast_check.csv")


# ------------------------------------------------------------------ 3a. placebo centring
N_DIRS = 20


def run_placebo():
    rows = []
    for name in DATASETS:
        ds = D.load(name)
        K = len(ds.options)
        subs = subsets_idx(name, ds)
        for ei, enc in enumerate(OPEN):
            L = V1.load(enc, name)
            Qin, gold, B, O = L["Qin"], L["gold"], L["B"], L["O"]
            nq = float(np.linalg.norm(B.mean(0)))
            dirs = []
            for d in range(N_DIRS):
                rng = np.random.default_rng([SEED, 3, ei, d])
                rq, ro = C._norm(rng.normal(size=(1, O.shape[1])))[0], C._norm(rng.normal(size=(1, O.shape[1])))[0]
                dirs.append((C._norm(Qin - nq * rq), ro))
            for Kk, sets in sorted(subs.items()):
                for si, idx in enumerate(sets):
                    keep, g = sub_q(gold, idx, K)
                    q, Os = Qin[keep], O[idx]
                    base = dict(dataset=name, encoder=enc, K=Kk, subset=si)
                    rows.append({**base, "method": "raw", "dir": -1, "accuracy": accu(q @ Os.T, g)})
                    rows.append({**base, "method": "centring", "dir": -1, "accuracy": accu(CORR["centring"](q, Os, B), g)})
                    no = float(np.linalg.norm(Os.mean(0)))
                    for d, (Qp, ro) in enumerate(dirs):
                        rows.append({**base, "method": "placebo", "dir": d,
                                     "accuracy": accu(Qp[keep] @ C._norm(Os - no * ro).T, g)})
            print(f"[placebo {name} {enc}] done", flush=True)
    save(pd.DataFrame(rows), "placebo", "placebo.csv")


# ------------------------------------------------------------------ 3b. planted hubs
DELTAS = np.round(np.arange(0.02, 2.0001, 0.02), 2)


def run_plant():
    rows = []
    for di, name in enumerate(DATASETS):
        ds = D.load(name)
        K = len(ds.options)
        allidx = np.arange(K)
        for enc in OPEN:
            L = V1.load(enc, name)
            Qin, gold, Qoos, B, O, Qval, vl = L["Qin"], L["gold"], L["Qoos"], L["B"], L["O"], L["Qval"], L["vl"]
            u = C._norm(B.mean(0, keepdims=True))[0]
            r0 = M.concentration((Qval @ O.T).argmax(1), vl, K)["busiest_ratio"]
            for c in ("raw", "centring", "csls", "cis", "sinkhorn"):
                r, _, _ = RUN.evaluate_subset(Qin, gold, Qoos, O, B, allidx, CORR[c])
                rows.append(dict(dataset=name, encoder=enc, m=0, seed=-1, planted="", delta=0.0, val_ratio=r0,
                                 val_rise=0.0, method=c, accuracy=r["accuracy"], busiest_ratio=r["busiest_ratio"]))
            for m in (1, 5):
                for seed in SEEDS5:
                    pl = np.random.default_rng([SEED, 4, di, m, seed]).choice(K, m, replace=False)
                    chosen, rise = DELTAS[-1], None
                    for dlt in DELTAS:
                        Op = O.copy()
                        Op[pl] = C._norm(O[pl] + dlt * u[None])
                        rise = M.concentration((Qval @ Op.T).argmax(1), vl, K)["busiest_ratio"] - r0
                        if rise >= 1.0:
                            chosen = dlt
                            break
                    Op = O.copy()
                    Op[pl] = C._norm(O[pl] + chosen * u[None])
                    for c in ("raw", "centring", "csls", "cis", "sinkhorn"):
                        r, _, _ = RUN.evaluate_subset(Qin, gold, Qoos, Op, B, allidx, CORR[c])
                        rows.append(dict(dataset=name, encoder=enc, m=m, seed=seed, planted=" ".join(map(str, pl)),
                                         delta=float(chosen), val_ratio=r0 + rise, val_rise=rise, method=c,
                                         accuracy=r["accuracy"], busiest_ratio=r["busiest_ratio"]))
            print(f"[plant {name} {enc}] done", flush=True)
    save(pd.DataFrame(rows), "plant", "plant.csv")


# ------------------------------------------------------------------ 2. banks that are not the training set
def near_dups(rows, n_src, copies, rng, cos=0.95):
    src = rows[rng.choice(len(rows), n_src, replace=False)]
    sigma = np.sqrt((1 / cos ** 2 - 1) / rows.shape[1])
    rep = np.repeat(src, copies, axis=0)
    return C._norm(rep + sigma * rng.normal(size=rep.shape)).astype(rows.dtype)


def bank_recipes(di, name, ds, wds):
    """Encoder-independent row choices for every bank (indices into the pools)."""
    tl = np.asarray(ds.train_label)
    n_tr = len(ds.train_text)
    bidx = RUN.bank_indices(n_tr, 5000, 0)
    rest = np.setdiff1d(np.arange(n_tr), bidx)
    rng = np.random.default_rng([SEED, 2, di])
    r = {}
    r["a_disjoint"] = ("train", rng.permutation(rest)[: min(5000, len(rest))])
    r["a_val"] = ("val", None)
    r["b_wrong"] = ("wrong", rng.choice(len(wds.train_text), 5000, replace=False))
    keep = rng.permutation(5000)[:3500]
    own_oos = np.setdiff1d(np.flatnonzero(tl < 0), bidx[keep])
    n_w = 1000 - len(own_oos) - (100 if name == "clinc150" else 0)
    r["c_contam"] = ("contam", dict(keep=keep, own_oos=own_oos, wrong=rng.choice(len(wds.train_text), n_w, replace=False),
                                    dup_seed=int(rng.integers(1 << 31))))
    K = len(ds.options)
    pools = [np.flatnonzero(tl == j) for j in range(K)]
    for s in (0.5, 1.0):
        for seed in (0, 1, 2):
            g = np.random.default_rng([SEED, 5, di, int(s * 10), seed])
            pi = np.empty(K)
            pi[g.permutation(K)] = np.arange(1, K + 1, dtype=float) ** (-s)
            pi /= pi.sum()
            lab = g.choice(K, 5000, p=pi)
            r[f"d_zipf{s}_seed{seed}"] = ("train", np.array([g.choice(pools[j]) for j in lab]))
    r["e_frozen"] = ("frozen", None)
    return r


def run_banks():
    rows = []
    for di, name in enumerate(DATASETS):
        ds, wds = D.load(name), D.load(WRONG[name])
        K = len(ds.options)
        allidx = np.arange(K)
        recipes = bank_recipes(di, name, ds, wds)
        for enc in OPEN:
            L = V1.load(enc, name)
            Qin, gold, Qoos, B, O = L["Qin"], L["gold"], L["Qoos"], L["B"], L["O"]
            P, PW = RUN.train_pool(enc, name, ds), RUN.train_pool(enc, WRONG[name], wds)
            r, _, _ = RUN.evaluate_subset(Qin, gold, Qoos, O, B, allidx, CORR["raw"])
            rows.append(dict(dataset=name, encoder=enc, bank="-", n_bank=0, method="raw", accuracy=r["accuracy"],
                             busiest_ratio=r["busiest_ratio"]))
            for bname, (kind, sel) in recipes.items():
                if kind == "train":
                    Bk = P[sel]
                elif kind == "val":
                    Bk = L["Qval"]
                elif kind == "wrong":
                    Bk = PW[sel]
                elif kind == "frozen":
                    Bk = B
                else:
                    parts = [B[sel["keep"]], P[sel["own_oos"]], PW[sel["wrong"]]]
                    if name == "clinc150":
                        parts.insert(2, L["Qvoos"])
                    parts.append(near_dups(B[sel["keep"]], 50, 10, np.random.default_rng(sel["dup_seed"])))
                    Bk = np.vstack(parts).astype(B.dtype)
                    assert len(Bk) == 5000, len(Bk)
                for c in ("centring", "cis", "sinkhorn", "knn"):
                    r, _, _ = RUN.evaluate_subset(Qin, gold, Qoos, O, Bk, allidx, CORR[c])
                    rows.append(dict(dataset=name, encoder=enc, bank=bname, n_bank=len(Bk), method=c,
                                     accuracy=r["accuracy"], busiest_ratio=r["busiest_ratio"]))
            print(f"[banks {name} {enc}] done", flush=True)
    save(pd.DataFrame(rows), "banks", "banks.csv")


# ------------------------------------------------------------------ 5. calibrated prior-only control
def mlls(Pb, iters=1000, tol=1e-10):
    """EM / MLLS prior estimate (Saerens et al. 2002) from posteriors trained under a uniform prior."""
    K = Pb.shape[1]
    pi = np.full(K, 1.0 / K)
    for _ in range(iters):
        w = Pb * (pi * K)[None, :]
        w /= w.sum(axis=1, keepdims=True)
        new = w.mean(axis=0)
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            break
    pi = np.clip(pi, 1e-12, None)
    return pi / pi.sum()


def prior_methods(q, O, B, S, Bs, T, pi_oracle, extra):
    pi_em = mlls(softmax(Bs / T, axis=1))
    out = {"raw": lambda: S}
    pis = {"oracle": pi_oracle, "em": pi_em, **extra}
    for tag, p in pis.items():
        out[f"calprior+{tag}"] = lambda p=p: S / T + np.log(p)[None, :]
        out[f"sinkhorn+{tag}"] = lambda p=p: sinkhorn_prior(q, O, B, p)
    return out


def run_prior():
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
        vt, vl = SPL.val_in(ds)
        for enc in OPEN:
            P = RUN.train_pool(enc, name, ds)
            Qin = V1.cached_embed(enc, ds.test_in_text, "query", f"{name}_test_in")
            O = V1.cached_embed(enc, option_texts(name, ds.options, "name_def"), "option", f"{name}_opt_name_def")
            Qval = V1.cached_embed(enc, vt, "query", f"{name}_val_in")
            T = M.fit_temperature(Qval @ O.T, vl)
            for s in S_GRID:
                for seed in SEEDS:
                    # identical RNG sequence to research_notes/credibility/e3_zipf.py and review_v1 run_skew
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
                    for meth, f in prior_methods(q, O, B, S, Bs, T, pi, {"est": est}).items():
                        rows.append(dict(cell="E3", dataset=name, encoder=enc, s=s, seed=seed, T=T, method=meth,
                                         accuracy=V1.acc(f(), g)))
                print(f"[prior {name} {enc} s={s}] done", flush=True)
    from hubharness import data_ext as DX
    DX.install()
    nat = D.load("jobbert_esco")
    K = len(nat.options)
    pi = np.bincount([l for l in nat.train_label if l >= 0], minlength=K) + 1.0
    pi /= pi.sum()
    vt, vl = SPL.val_in(nat)
    for enc in OPEN:
        O = V1.cached_embed(enc, option_texts("jobbert_esco", nat.options, "name_def"), "option", "jobbert_esco_opt_name_def")
        B = V1.cached_embed(enc, [nat.train_text[i] for i in RUN.bank_indices(len(nat.train_text), 3000, 0)], "query",
                            "jobbert_esco_bank3000s0")
        q, g = V1.cached_embed(enc, nat.test_in_text, "query", "jobbert_esco_test_in"), np.asarray(nat.test_in_label)
        Qval = V1.cached_embed(enc, vt, "query", "jobbert_esco_val_in")
        T = M.fit_temperature(Qval @ O.T, vl)
        S, Bs = q @ O.T, B @ O.T
        for meth, f in prior_methods(q, O, B, S, Bs, T, pi, {}).items():
            rows.append(dict(cell="NB/NT", dataset="jobbert_esco", encoder=enc, s=np.nan, seed=0, T=T, method=meth,
                             accuracy=V1.acc(f(), g)))
        print(f"[prior jobbert {enc}] done", flush=True)
    save(pd.DataFrame(rows), "prior", "prior.csv")


# ------------------------------------------------------------------ scoring
def score_label():
    d = pd.read_csv(OUT / "label/label.csv")
    a = d.groupby(["dataset", "encoder", "K", "variant", "m", "seed", "method"]).accuracy.mean()   # over subsets
    a = a.groupby(level=["dataset", "encoder", "K", "variant", "m", "method"]).mean().unstack("method") * 100  # over seeds
    # frozen per-subset results for the references (and a reproduction check of raw / cIS)
    rows = pd.read_csv(ROOT / "results/phase1/rows.csv")
    rows = rows[(rows.option_text == "name_def") & rows.encoder.isin(OPEN)]
    ch = pd.read_csv(ROOT / "results/review_v1/held/choices.csv")
    ch = ch[ch.variant == "V1"].set_index(["encoder", "dataset"]).best
    ref, repro = {}, []
    for (name, enc, K), g in rows.groupby(["dataset", "encoder", "K"]):
        if (name, enc, K, "none", 0) not in a.index:
            continue
        fr = g.groupby("correction").accuracy.mean() * 100
        mine = a.loc[(name, enc, K, "none", 0)]
        repro += [abs(fr["raw"] - mine["raw"]), abs(fr["centring_inverted_softmax"] - mine["cis"]),
                  abs(fr["centring"] - mine["centring"])]
        ref[(name, enc, K)] = {"raw": mine["raw"], "cis": mine["cis"], "knn": mine["knn"], "best7": fr[ch.loc[(enc, name)]]}
    out = {"reproduction_max_abs_diff_pts": round(float(max(repro)), 6)}
    mstar = []
    for (name, enc, K), r in ref.items():
        for variant in ("utt", "opt+utt"):
            accs = [a.loc[(name, enc, K, variant, m), "raw"] for m in MS]
            for rn, rv in r.items():
                hit = [m for m, x in zip(MS, accs) if x >= rv]
                mstar.append(dict(dataset=name, encoder=enc, K=K, variant=variant, reference=rn, ref_acc=rv,
                                  m_star=hit[0] if hit else np.inf, **{f"acc_m{m}": x for m, x in zip(MS, accs)}))
    ms = pd.DataFrame(mstar)
    save(ms, "label", "m_star.csv")
    ms["Kc"] = np.where(ms.K == 8, "K=8", "K_max")
    out["median_m_star"] = {f"{v}|{kc}|{rn}": (float(g.m_star.median()) if np.isfinite(g.m_star.median()) else ">10")
                            for (v, kc, rn), g in ms.groupby(["variant", "Kc", "reference"])}
    out["median_m_star_by_dataset"] = {f"{v}|{kc}|{rn}|{n}": (float(g.m_star.median()) if np.isfinite(g.m_star.median()) else ">10")
                                       for (v, kc, rn, n), g in ms.groupby(["variant", "Kc", "reference", "dataset"])}
    kmax = {(n, e): max(k for (nn, ee, k) in ref if (nn, ee) == (n, e)) for (n, e, _) in ref}
    c1 = sum(a.loc[(n, e, kmax[(n, e)], "opt+utt", 1), "raw"] >= ref[(n, e, kmax[(n, e)])]["cis"] for (n, e) in kmax)
    out["L1_cells"] = int(c1)
    out["L1"] = "supported" if c1 >= 15 else "not supported"
    st, sub = [], 0
    for (n, e) in kmax:
        p = a.loc[(n, e, kmax[(n, e)], "opt+utt", 10)]
        r0 = a.loc[(n, e, kmax[(n, e)], "none", 0)]
        st.append(p["cis"] - p["raw"] > 0)
        sub += (p["cis"] - p["raw"]) < (r0["cis"] - r0["raw"])
    out["L3_cells_cis_gains_on_m10"], out["L3_cells_subadditive"] = int(sum(st)), int(sub)
    out["L3"] = "supported" if sum(st) >= 15 and sub >= 15 else "not supported"
    gains = (a[["centring", "cis", "knn"]].sub(a["raw"], axis=0)).groupby(level=["K", "variant", "m"]).mean()
    gains.index = [f"{'K=8' if k == 8 else 'K_max'}|{v}|m={m}" for k, v, m in gains.index]
    out["stacking_mean_gain_over_proto_pts"] = {i: {c: round(float(x), 2) for c, x in r.items()} for i, r in gains.iterrows()}
    acc_tab = a["raw"].groupby(level=["K", "variant", "m"]).mean()
    out["proto_mean_acc_pts"] = {f"{'K=8' if k == 8 else 'K_max'}|{v}|m={m}": round(float(x), 2) for (k, v, m), x in acc_tab.items()}
    return out


def score_placebo():
    d = pd.read_csv(OUT / "placebo/placebo.csv")
    raw = d[d.method == "raw"].set_index(["dataset", "encoder", "K", "subset"]).accuracy
    out, passes, passes_c, dir_pass = {}, {}, {}, []
    for enc in OPEN:
        nd, nc = 0, 0
        for name in DATASETS:
            g = d[(d.dataset == name) & (d.encoder == enc)]
            pl = g[g.method == "placebo"].set_index(["dataset", "encoder", "K", "subset", "dir"]).accuracy
            gap_dir = (pl - raw.reindex(pl.index.droplevel("dir")).values).groupby(level=["K", "dir"]).mean().unstack("dir")
            gaps = gap_dir.mean(axis=1).sort_index().tolist()
            nd += h1_cell(gaps)
            dir_pass += [h1_cell(gap_dir[c].sort_index().tolist()) for c in gap_dir.columns]
            ce = g[g.method == "centring"].set_index(["dataset", "encoder", "K", "subset"]).accuracy
            cg = (ce - raw.reindex(ce.index).values).groupby(level="K").mean().sort_index().tolist()
            nc += h1_cell(cg)
        passes[enc], passes_c[enc] = nd >= 3, nc >= 3
    pl = d[d.method == "placebo"].copy()
    pl["raw"] = raw.reindex(pd.MultiIndex.from_frame(pl[["dataset", "encoder", "K", "subset"]])).values
    pl["gain"] = (pl.accuracy - pl.raw) * 100
    kmax = pl[pl.K == pl.groupby("dataset").K.transform("max")]
    cell = kmax.groupby(["dataset", "encoder"]).gain.mean()
    n = sum(passes.values())
    out.update({"open_encoders_passing_H1_placebo": n, "open_encoders_passing_H1_real_centring": sum(passes_c.values()),
                "share_of_cell_directions_passing_h1_cell": round(float(np.mean(dir_pass)), 3),
                "kmax_mean_gain_pts": round(float(cell.mean()), 3), "kmax_cell_gain_range_pts":
                [round(float(cell.min()), 3), round(float(cell.max()), 3)],
                "kmax_direction_gain_range_pts": [round(float(kmax.gain.min()), 2), round(float(kmax.gain.max()), 2)]})
    out["Pa-1"] = "supported" if n <= 1 else "not supported"
    out["Pa-2"] = "supported" if cell.mean() <= 0.3 else "not supported"
    return out


def score_plant():
    d = pd.read_csv(OUT / "plant/plant.csv")
    base = d[d.m == 0].set_index(["dataset", "encoder", "method"]).accuracy
    p = d[d.m > 0].copy()
    p["acc_unp"] = base.reindex(pd.MultiIndex.from_frame(p[["dataset", "encoder", "method"]])).values
    rawp = p[p.method == "raw"].set_index(["dataset", "encoder", "m", "seed"])
    p["loss"] = (rawp.acc_unp - rawp.accuracy).reindex(pd.MultiIndex.from_frame(p[["dataset", "encoder", "m", "seed"]])).values * 100
    p["recovery"] = 1 - (p.acc_unp - p.accuracy) * 100 / p.loss
    ok = p[(p.loss >= 1.0) & (p.method != "raw")]
    cell = ok.groupby(["m", "method", "dataset", "encoder"]).recovery.mean()
    med = cell.groupby(level=["m", "method"]).median()
    out = {"median_recovery": {f"m={m}|{c}": round(float(x), 3) for (m, c), x in med.items()},
           "eligible_cells": {f"m={m}": int(cell.xs(m, level="m").groupby(level=["dataset", "encoder"]).size().shape[0])
                              for m in (1, 5)},
           "mean_planted_loss_pts": {f"m={m}": round(float(p[(p.m == m) & (p.method == "raw")].loss.mean()), 2) for m in (1, 5)},
           "delta_range": [float(p.delta.min()), float(p.delta.max())],
           "val_rise_below_1": int((p[p.method == "raw"].val_rise < 1.0).sum())}
    pb1 = all(med.loc[(m, c)] >= 0.8 for m in (1, 5) for c in ("centring", "cis", "sinkhorn")) and \
        all(med.loc[(m, "csls")] >= 0.5 for m in (1, 5))
    out["Pb-1"] = "supported" if pb1 else "not supported"
    return out


def score_banks():
    d = pd.read_csv(OUT / "banks/banks.csv")
    raw = d[d.method == "raw"].set_index(["dataset", "encoder"]).accuracy
    b = d[d.method != "raw"].copy()
    b["bank"] = b.bank.str.replace(r"_seed\d$", "", regex=True)
    b = b.groupby(["dataset", "encoder", "bank", "method"]).accuracy.mean().reset_index()
    b["gain"] = (b.accuracy - raw.reindex(pd.MultiIndex.from_frame(b[["dataset", "encoder"]])).values) * 100
    ref = b[b.bank == "e_frozen"].set_index(["dataset", "encoder", "method"]).gain
    b["ref_gain"] = ref.reindex(pd.MultiIndex.from_frame(b[["dataset", "encoder", "method"]])).values
    e = b[b.ref_gain >= 0.5].copy()
    e["retention"] = e.gain / e.ref_gain
    med = e.groupby(["bank", "method"]).retention.median()
    out = {"median_retention": {f"{k}|{m}": round(float(x), 3) for (k, m), x in med.items()},
           "eligible_cells_per_method": {m: int((ref.xs(m, level="method") >= 0.5).sum()) for m in ("centring", "cis", "sinkhorn", "knn")},
           "mean_gain_pts": {f"{k}|{m}": round(float(x), 2) for (k, m), x in b.groupby(["bank", "method"]).gain.mean().items()}}
    rows = pd.read_csv(ROOT / "results/phase1/rows.csv")
    rows = rows[(rows.option_text == "name_def") & rows.encoder.isin(OPEN)]
    rows = rows[rows.K == rows.groupby("dataset").K.transform("max")]
    fr = rows.set_index(["dataset", "encoder", "correction"]).accuracy
    fz = d[d.bank == "e_frozen"].set_index(["dataset", "encoder", "method"]).accuracy
    diffs = [abs(fz[(n, e, m)] - fr[(n, e, c)]) for (n, e, m) in fz.index
             for c in [{"centring": "centring", "cis": "centring_inverted_softmax", "sinkhorn": "sinkhorn"}.get(m)] if c]
    v1 = pd.read_csv(ROOT / "results/review_v1/hubs/balanced.csv").set_index(["dataset", "encoder", "correction"]).accuracy
    diffs += [abs(fz[(n, e, "knn")] - v1[(n, e, "x_knn_smooth")]) for (n, e) in raw.index]
    diffs += [abs(raw[(n, e)] - fr[(n, e, "raw")]) for (n, e) in raw.index]
    out["reproduction_max_abs_diff"] = float(max(diffs))
    out["B1"] = "supported" if all(med.loc[(k, m)] >= 0.8 for k in ("a_disjoint", "c_contam") for m in ("centring", "cis")) else "not supported"
    out["B2"] = "supported" if (med.loc[("d_zipf1.0", "sinkhorn")] < med.loc[("d_zipf1.0", "centring")]
                                and med.loc[("d_zipf1.0", "knn")] >= 0.5) else "not supported"
    out["B3"] = "supported" if (med.loc[("b_wrong", "centring")] >= 0.5 and med.loc[("b_wrong", "sinkhorn")] < 0.5) else "not supported"
    return out


def score_prior():
    d = pd.read_csv(OUT / "prior/prior.csv")
    e3 = d[d.cell == "E3"]
    a = e3.groupby(["dataset", "encoder", "s", "method"]).accuracy.mean().unstack("method") * 100
    gain = a.drop(columns="raw").sub(a["raw"], axis=0)
    out = {"mean_gain_over_raw_pts": {f"{n}|s={s}": {m: round(float(x), 2) for m, x in r.items()}
                                      for (n, s), r in gain.groupby(level=["dataset", "s"]).mean().iterrows()}}
    f1 = {}
    for n in BAL:
        diff = a.xs((n, 1.0), level=["dataset", "s"])
        dd = diff["sinkhorn+oracle"] - diff["calprior+oracle"]
        f1[n] = {"per_encoder_pts": {e: round(float(x), 2) for e, x in dd.items()}, "n_ge_2": int((dd >= 2).sum())}
    out["F1_detail"] = f1
    out["F1"] = "supported" if all(f1[n]["n_ge_2"] >= 4 for n in BAL) else "not supported"
    gm = gain.groupby(level=["dataset", "s"]).mean()
    out["F2"] = "supported" if all(gm.loc[(n, s), "sinkhorn+em"] > gm.loc[(n, s), "sinkhorn+est"]
                                   for n in BAL for s in (1.0, 1.5)) else "not supported"
    jb = d[d.cell == "NB/NT"].pivot_table(index="encoder", columns="method", values="accuracy") * 100
    jg = jb.drop(columns="raw").sub(jb["raw"], axis=0).mean()
    out["jobbert_mean_gain_pts"] = {m: round(float(x), 2) for m, x in jg.items()}
    out["F3"] = "supported" if jg["sinkhorn+oracle"] - jg["calprior+oracle"] >= 2 else "not supported"
    out["T_range"] = [float(d["T"].min()), float(d["T"].max())]
    v1 = pd.read_csv(ROOT / "results/review_v1/skew/skew.csv")
    j = e3[e3.method.isin(["raw", "sinkhorn+oracle"])].merge(v1, on=["dataset", "encoder", "s", "seed", "method"])
    v1j = pd.read_csv(ROOT / "results/review_v1/prior/jobbert.csv").replace({"sinkhorn+prior": "sinkhorn+oracle"})
    jj = d[(d.cell == "NB/NT") & d.method.isin(["raw", "sinkhorn+oracle"])].merge(v1j, on=["encoder", "method"])
    out["reproduction_max_abs_diff"] = float(max((j.accuracy_x - j.accuracy_y).abs().max(),
                                                 (jj.accuracy_x - jj.accuracy_y).abs().max()))
    return out


def score():
    v = {}
    for k, f, need in [("label", score_label, "label/label.csv"), ("placebo", score_placebo, "placebo/placebo.csv"),
                       ("plant", score_plant, "plant/plant.csv"), ("banks", score_banks, "banks/banks.csv"),
                       ("prior", score_prior, "prior/prior.csv")]:
        if (OUT / need).exists():
            v[k] = f()
    (OUT / "verdicts.json").write_text(json.dumps(v, indent=1, default=float))
    print(json.dumps(v, indent=1, default=float))


RUNS = {"label": run_label, "placebo": run_placebo, "plant": run_plant, "banks": run_banks, "prior": run_prior}

if __name__ == "__main__":
    RUNS[sys.argv[2]]() if sys.argv[1] == "run" else score()
