"""review_v8 experiments (research_notes/review_v8/DESIGN.md). EXPLORATORY; cached embeddings and cached results only.

    python research_notes/review_v8/experiments.py selftest      synthetic data only (allowed before the freeze)
    python research_notes/review_v8/experiments.py run d9        -> results/review_v8/d9/units.csv
    python research_notes/review_v8/experiments.py run s6        -> results/review_v8/s6/{runs,priors}.csv
    python research_notes/review_v8/experiments.py score         -> results/review_v8/verdicts.json + summaries
    python research_notes/review_v8/experiments.py provenance    -> results/review_v8/PROVENANCE.md

Reuses the frozen review_v1 script (hashed in research_notes/review_v1/FROZEN.sha256) for loading and the cache-only
embedding patch: a missing cache entry raises instead of embedding or calling an API.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results" / "review_v8"
SEED = 20261208
N_BOOT = 2000
HASH_SEED = 0
D9_CORRS = ["centring", "centring_inverted_softmax", "sinkhorn"]
E3DS = ["clinc150", "banking77"]
S_GRID, E3_SEEDS, NB = [0.0, 0.5, 1.0, 1.5], [0, 1, 2], 2000
EST = ["est", "bbse", "mlls", "oracle"]          # (a) centring-picks, (b) BBSE, (c) MLLS + BCTS, (d) true prior
FLOOR = 1e-12


def _v1():
    spec = importlib.util.spec_from_file_location("review_v1_experiments", ROOT / "research_notes/review_v1/experiments.py")
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)          # registers x_knn_smooth etc.; patches embed to cache-only
    return v1


def save(df, sub, name):
    d = OUT / sub
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / name, index=False)
    print(f"-> {d / name}", flush=True)


# ------------------------------------------------------------------ shared numerics
def halves(dataset, n):
    """0 = half A, 1 = half B, from a fixed seeded hash of the query id."""
    return np.array([int(hashlib.sha256(f"{HASH_SEED}|{dataset}:test_in:{i}".encode()).hexdigest(), 16) % 2
                     for i in range(n)], dtype=int)


def ols_xk(y, x, logk, enc):
    """OLS y ~ 1 + x + logk + C(enc); returns (coef_x, coef_logk)."""
    levels = np.unique(enc)
    D = [np.ones_like(y), x, logk] + [(enc == l).astype(float) for l in levels[1:]]
    beta = np.linalg.lstsq(np.column_stack(D), y, rcond=None)[0]
    return beta[1], beta[2]


def tv(p, q):
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def floor_prior(p):
    """Floor at 1e-12 and renormalise, only if some entry is below the floor (so (a) and (d) are untouched)."""
    p = np.asarray(p, dtype=float)
    if (p < FLOOR).any():
        p = np.maximum(p, FLOOR)
        p = p / p.sum()
    return p


def fit_bcts(S, y, a0):
    """Bias-corrected temperature scaling: log p = log_softmax(a*S + b), a > 0, b in R^K; min mean NLL (L-BFGS-B)."""
    n, K = S.shape
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1.0

    def f(theta):
        a = np.exp(theta[0])
        lp = log_softmax(a * S + theta[1:][None, :], axis=1)
        G = (np.exp(lp) - Y) / n
        return -lp[np.arange(n), y].mean(), np.concatenate([[(G * S).sum() * a], G.sum(axis=0)])

    r = minimize(f, np.concatenate([[np.log(a0)], np.zeros(K)]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=10000, gtol=1e-9))
    return float(np.exp(r.x[0])), r.x[1:].copy(), dict(bcts_success=bool(r.success), bcts_nit=int(r.nit),
                                                       bcts_nll=float(r.fun))


def mlls_em(Pb, pi_s, tol=1e-6, iters=1000):
    """EM / MLLS (Saerens et al. 2002) on posteriors calibrated under source prior pi_s; start at pi_s."""
    pi = pi_s.copy()
    for it in range(1, iters + 1):
        w = Pb * (pi / pi_s)[None, :]
        w /= w.sum(axis=1, keepdims=True)
        new = w.mean(axis=0)
        delta = np.abs(new - pi).max()
        pi = new
        if delta < tol:
            return pi, it, True
    return pi, iters, False


def bbse(pred_val, y_val, pred_bank, K, pi_s):
    """BBSE (Lipton et al. 2018): joint confusion on validation, least squares for w = pi_t / pi_s, clip, renormalise."""
    Cj = np.zeros((K, K))
    np.add.at(Cj, (pred_val, y_val), 1.0)
    Cj /= len(y_val)
    mu = np.bincount(pred_bank, minlength=K) / len(pred_bank)
    w = np.linalg.lstsq(Cj, mu, rcond=None)[0]
    p = w * pi_s
    n_neg = int((p < 0).sum())
    p = np.clip(p, 0, None)
    return p / p.sum(), n_neg


# ------------------------------------------------------------------ D9: split-half headroom regression
def run_d9():
    V1 = _v1()
    C, D, RUN = V1.C, V1.D, V1.RUN
    from hubharness.subsets import load_subsets
    rows = pd.read_csv(ROOT / "results/phase1/rows.csv")
    rows = rows[(rows.option_text == "name_def") & rows.encoder.isin(V1.OPEN)]
    fr = rows.set_index(["dataset", "encoder", "K", "subset", "correction"]).accuracy
    out, t0 = [], time.time()
    for name in V1.DATASETS:
        ds = D.load(name)
        Kmax = len(ds.options)
        Ks = sorted(int(k) for k in rows[rows.dataset == name].K.unique() if k < Kmax)
        n2i = {n: i for i, n in enumerate(ds.options)}
        subs = {K: [np.array([n2i[x] for x in s]) for s in sets] for K, sets in load_subsets(name).items() if K in Ks}
        half = halves(name, len(ds.test_in_text))
        for enc in V1.OPEN:
            L = V1.load(enc, name)
            Qin, gold, Qoos, B, O = L["Qin"], L["gold"], L["Qoos"], L["B"], L["O"]
            for K in Ks:
                for si, idx in enumerate(subs[K]):
                    for c in ["raw"] + D9_CORRS:
                        # Sinkhorn is decided once on the full frozen batch (in-scope + OOS); only scoring is split.
                        r, keep, correct = RUN.evaluate_subset(Qin, gold, Qoos, O, B, idx, C.CORRECTIONS[c])
                        h = half[np.flatnonzero(keep)]
                        acc_full = float(correct.mean())
                        assert abs(acc_full - fr[(name, enc, K, si, c)]) <= 1e-12, (name, enc, K, si, c)
                        out.append(dict(dataset=name, encoder=enc, K=K, subset=si, method=c, n_full=int(len(h)),
                                        n_A=int((h == 0).sum()), n_B=int((h == 1).sum()), acc_full=acc_full,
                                        acc_A=float(correct[h == 0].mean()), acc_B=float(correct[h == 1].mean()),
                                        acc_frozen=float(fr[(name, enc, K, si, c)])))
            print(f"[d9 {name} {enc}] done ({time.time() - t0:.0f}s)", flush=True)
    d = pd.DataFrame(out)
    key = ["dataset", "encoder", "K", "subset"]
    raw = d[d.method == "raw"].set_index(key)[["acc_full", "acc_A", "acc_B"]].add_prefix("raw_")
    u = d[d.method != "raw"].rename(columns={"method": "correction", "acc_full": "corr_acc_full", "acc_A": "corr_acc_A",
                                             "acc_B": "corr_acc_B"}).drop(columns="acc_frozen")
    u = u.join(raw, on=key)
    u["log2K"] = np.log2(u.K)
    for h in ("full", "A", "B"):
        u[f"raw_err_{h}"] = (1 - u[f"raw_acc_{h}"]) * 100
        u[f"gain_{h}"] = (u[f"corr_acc_{h}"] - u[f"raw_acc_{h}"]) * 100
    u["raw_err_avg"] = (u.raw_err_A + u.raw_err_B) / 2
    u["gain_avg"] = (u.gain_A + u.gain_B) / 2
    save(u, "d9", "units.csv")
    print(f"[d9] max |recomputed - rows.csv| = {float((d.acc_full - d.acc_frozen).abs().max())}", flush=True)


ESTIMATORS = {"same_half": ("raw_err_full", "gain_full"), "dir_AB": ("raw_err_A", "gain_B"),
              "dir_BA": ("raw_err_B", "gain_A"), "avg_unit": ("raw_err_avg", "gain_avg")}


def _cell_coefs(x, rows_idx=None):
    """All estimators for one cell (x: the cell's units DataFrame). rows_idx: bootstrap row selection."""
    enc = x.encoder.values if rows_idx is None else x.encoder.values[rows_idx]
    lk = x.log2K.values if rows_idx is None else x.log2K.values[rows_idx]
    res = {}
    for e, (xc, yc) in ESTIMATORS.items():
        xv, yv = x[xc].values, x[yc].values
        if rows_idx is not None:
            xv, yv = xv[rows_idx], yv[rows_idx]
        res[e] = ols_xk(yv, xv, lk, enc)
    res["crossfit"] = tuple((a + b) / 2 for a, b in zip(res["dir_AB"], res["dir_BA"]))
    return res


def score_d9():
    import statsmodels.formula.api as smf
    u = pd.read_csv(OUT / "d9/units.csv")
    draws = np.random.default_rng(SEED).integers(0, 30, size=(N_BOOT, 5, 30))
    encs = sorted(u.encoder.unique())
    coef_rows, repro = [], []
    hk = pd.read_csv(ROOT / "research_notes/api_unsat/headroom_vs_k.csv").set_index(["correction", "dataset"])
    for c in D9_CORRS:
        for name in sorted(u.dataset.unique()):
            x = u[(u.correction == c) & (u.dataset == name)].sort_values(["encoder", "subset", "K"]).reset_index(drop=True)
            nK = x.K.nunique()
            assert x.subset.nunique() == 30 and len(x) == len(encs) * 30 * nK
            rowidx = np.arange(len(x)).reshape(len(encs), 30, nK)      # encoder x subset x K (sorted)
            est = _cell_coefs(x)
            # reproduction of the source regression (statsmodels, as in headroom_vs_k.py)
            m = smf.ols("gain_full ~ raw_err_full + log2K + C(encoder)", x).fit()
            repro.append(dict(correction=c, dataset=name, n=len(x),
                              slope_logK_mine=est["same_half"][1], slope_logK_statsmodels=m.params["log2K"],
                              slope_logK_source=hk.loc[(c, name), "slope_logK_given_err"],
                              raw_err_mine=est["same_half"][0], raw_err_statsmodels=m.params["raw_err_full"],
                              raw_err_source=hk.loc[(c, name), "pts_per_pt_raw_err"]))
            boot = {e: np.empty((N_BOOT, 2)) for e in est}
            for r in range(N_BOOT):
                sel = rowidx[np.arange(len(encs))[:, None], draws[r]].ravel()
                b = _cell_coefs(x, sel)
                for e in est:
                    boot[e][r] = b[e]
            for e in est:
                for ti, term in enumerate(["raw_err", "log2K"]):
                    lo, hi = np.percentile(boot[e][:, ti], [2.5, 97.5])
                    coef_rows.append(dict(correction=c, dataset=name, estimator=e, term=term, n_units=len(x),
                                          estimate=float(est[e][ti]), ci_lo=float(lo), ci_hi=float(hi),
                                          boot_mean=float(boot[e][:, ti].mean()), boot_sd=float(boot[e][:, ti].std(ddof=1))))
            print(f"[d9 score {c} {name}] done", flush=True)
    cf, rp = pd.DataFrame(coef_rows), pd.DataFrame(repro)
    save(cf, "d9", "coefs.csv")
    save(rp, "d9", "repro.csv")
    rmax = float(max((rp.slope_logK_mine - rp.slope_logK_source).abs().max(), (rp.raw_err_mine - rp.raw_err_source).abs().max()))
    smax = float(max((rp.slope_logK_mine - rp.slope_logK_statsmodels).abs().max(),
                     (rp.raw_err_mine - rp.raw_err_statsmodels).abs().max()))
    assert rmax <= 1e-4 and smax <= 1e-8, (rmax, smax)
    out = {"repro_max_abs_diff_vs_headroom_vs_k_csv": rmax, "repro_max_abs_diff_vs_statsmodels": smax,
           "half_sizes": {"min_n_A": int(u.n_A.min()), "min_n_B": int(u.n_B.min()),
                          "mean_share_A": round(float((u.n_A / u.n_full).mean()), 4)}}
    counts = {}
    for e in ["crossfit", "same_half", "dir_AB", "dir_BA", "avg_unit"]:
        k = cf[(cf.estimator == e) & (cf.term == "log2K")]
        r = cf[(cf.estimator == e) & (cf.term == "raw_err")]
        counts[e] = {"D9-1_cells_logK_le_0": int((k.estimate <= 0).sum()),
                     "D9-2_cells_logK_ci_hi_below_0.25": int((k.ci_hi < 0.25).sum()),
                     "D9-3_cells_rawerr_ci_lo_above_0": int((r.ci_lo > 0).sum())}
    out["counts_by_estimator"] = counts
    p = counts["crossfit"]
    out["D9-1"] = "supported" if p["D9-1_cells_logK_le_0"] >= 9 else "not supported"
    out["D9-2"] = "supported" if p["D9-2_cells_logK_ci_hi_below_0.25"] >= 9 else "not supported"
    out["D9-3"] = "supported" if p["D9-3_cells_rawerr_ci_lo_above_0"] >= 9 else "not supported"
    out["verdicts_if_avg_unit_were_primary"] = {
        k: ("supported" if counts["avg_unit"][v] >= 9 else "not supported")
        for k, v in [("D9-1", "D9-1_cells_logK_le_0"), ("D9-2", "D9-2_cells_logK_ci_hi_below_0.25"),
                     ("D9-3", "D9-3_cells_rawerr_ci_lo_above_0")]}
    return out


# ------------------------------------------------------------------ S6: standard prior estimators under skew
def run_s6():
    V1 = _v1()
    C, D, M, RUN, SPL = V1.C, V1.D, V1.M, V1.RUN, V1.SPL
    from hubharness.options import option_texts
    from common import SEED as E3_SEED, sinkhorn_prior
    runs, priors, t0 = [], [], time.time()
    for name in E3DS:
        ds = D.load(name)
        K = len(ds.options)
        tl = np.asarray(ds.train_label)
        pools = [np.flatnonzero(tl == j) for j in range(K)]
        gold_all = np.asarray(ds.test_in_label)
        tests = [np.flatnonzero(gold_all == j) for j in range(K)]
        vt, vl = SPL.val_in(ds)
        pi_s = np.bincount(vl, minlength=K) / len(vl)
        assert (pi_s > 0).all()
        for enc in V1.OPEN:
            P = RUN.train_pool(enc, name, ds)
            Qin = V1.cached_embed(enc, ds.test_in_text, "query", f"{name}_test_in")
            O = V1.cached_embed(enc, option_texts(name, ds.options, "name_def"), "option", f"{name}_opt_name_def")
            Qval = V1.cached_embed(enc, vt, "query", f"{name}_val_in")
            Sv = Qval @ O.T
            T = M.fit_temperature(Sv, vl)
            a_b, b_b, binfo = fit_bcts(Sv, vl, 1.0 / T)
            pred_val = Sv.argmax(1)
            for s in S_GRID:
                for seed in E3_SEEDS:
                    # identical RNG sequence to credibility/e3_zipf.py, review_v1 run_skew and review_v2 run_prior
                    rng = np.random.default_rng([E3_SEED, E3DS.index(name), int(s * 10), seed])
                    pi = np.empty(K)
                    pi[rng.permutation(K)] = np.arange(1, K + 1, dtype=float) ** (-s)
                    pi /= pi.sum()
                    bl = rng.choice(K, NB, p=pi)
                    B = P[[rng.choice(pools[j]) for j in bl]]
                    el = rng.choice(K, len(gold_all), p=pi)
                    qi = np.array([rng.choice(tests[j]) for j in el])
                    q, g = Qin[qi], gold_all[qi]
                    S, Bs = q @ O.T, B @ O.T
                    est = np.bincount(C.centring(B, O, B).argmax(1), minlength=K) + 1.0
                    est /= est.sum()
                    p_bbse, n_neg = bbse(pred_val, vl, Bs.argmax(1), K, pi_s)
                    p_mlls, it, conv = mlls_em(softmax(a_b * Bs + b_b[None, :], axis=1), pi_s)
                    pis = {"est": est, "bbse": p_bbse, "mlls": p_mlls, "oracle": pi}
                    assert np.array_equal(floor_prior(est), est) and np.array_equal(floor_prior(pi), pi)
                    base = dict(dataset=name, encoder=enc, s=s, seed=seed)
                    for tag, p in pis.items():
                        priors.append({**base, "estimator": tag, "tv": tv(p, pi), "max_share_hat": float(p.max()),
                                       "max_share_true": float(pi.max()), "n_below_floor": int((p < FLOOR).sum()),
                                       "bbse_n_negative_clipped": n_neg if tag == "bbse" else np.nan,
                                       "em_iters": it if tag == "mlls" else np.nan,
                                       "em_converged": conv if tag == "mlls" else np.nan,
                                       "T_cal": T, "bcts_a": a_b, "bcts_bias_sd": float(b_b.std()), **binfo})
                    methods = {"raw": lambda: S, "sinkhorn_uniform": lambda: C.sinkhorn(q, O, B)}
                    for tag, p in pis.items():
                        pf = floor_prior(p)
                        methods[f"sinkhorn+{tag}"] = lambda pf=pf: sinkhorn_prior(q, O, B, pf)
                        methods[f"calprior+{tag}"] = lambda pf=pf: S / T + np.log(pf)[None, :]
                    for m, f in methods.items():
                        runs.append({**base, "T_cal": T, "method": m, "accuracy": float((f().argmax(1) == g).mean())})
                print(f"[s6 {name} {enc} s={s}] done ({time.time() - t0:.0f}s)", flush=True)
    save(pd.DataFrame(runs), "s6", "runs.csv")
    save(pd.DataFrame(priors), "s6", "priors.csv")


def score_s6():
    r = pd.read_csv(OUT / "s6/runs.csv")
    pr = pd.read_csv(OUT / "s6/priors.csv")
    out = {}
    # reproduction (exact) against the paper's E3 csv and review_v2 prior.csv
    e3 = pd.concat([pd.read_csv(ROOT / f"results/credibility/e3/{d}.csv") for d in E3DS])
    e3 = e3.replace({"method": {"sinkhorn": "sinkhorn_uniform"}})
    j1 = r.merge(e3[e3.method.isin(["raw", "sinkhorn_uniform", "sinkhorn+est", "sinkhorn+oracle"])],
                 on=["dataset", "encoder", "s", "seed", "method"])
    v2 = pd.read_csv(ROOT / "results/review_v2/prior/prior.csv")
    v2 = v2[(v2.cell == "E3") & v2.method.isin(["raw", "sinkhorn+est", "sinkhorn+oracle", "calprior+est", "calprior+oracle"])]
    j2 = r.merge(v2, on=["dataset", "encoder", "s", "seed", "method"])
    assert len(j1) == 2 * 5 * 4 * 3 * 4 and len(j2) == 2 * 5 * 4 * 3 * 5, (len(j1), len(j2))
    rep = float(max((j1.accuracy_x - j1.accuracy_y).abs().max(), (j2.accuracy_x - j2.accuracy_y).abs().max(),
                    (j2.T_cal - j2["T"]).abs().max()))
    assert rep <= 1e-12, rep
    out["reproduction_max_abs_diff"] = rep
    out["reproduction_rows_checked"] = {"e3_csv": int(len(j1)), "review_v2_prior_csv": int(len(j2))}
    # gains
    raw = r[r.method == "raw"].set_index(["dataset", "encoder", "s", "seed"]).accuracy
    r["gain_pts"] = (r.accuracy - raw.reindex(pd.MultiIndex.from_frame(r[["dataset", "encoder", "s", "seed"]])).values) * 100
    save(r, "s6", "runs.csv")          # adds gain_pts (accuracy unchanged)
    cells, per_enc = [], []
    for level, sink in ((["dataset", "s"], cells), (["dataset", "s", "encoder"], per_enc)):
        acc = r.groupby(level + ["method"]).accuracy.mean() * 100
        gain = r.groupby(level + ["method"]).gain_pts.mean()
        tvm = pr.groupby(level + ["estimator"]).tv.mean()
        for key in acc.index.droplevel("method").unique():
            key = key if isinstance(key, tuple) else (key,)
            base = dict(zip(level, key))
            for m in r.method.unique():
                fam, _, tag = m.partition("+")
                orc = gain.loc[key + (f"{fam}+oracle",)] if tag else np.nan
                keep = (gain.loc[key + (m,)] / orc) if tag and orc > 0 else np.nan
                sink.append({**base, "method": m, "family": fam, "estimator": tag or "-",
                             "mean_acc_pts": float(acc.loc[key + (m,)]), "mean_gain_pts": float(gain.loc[key + (m,)]),
                             "oracle_gain_pts": float(orc) if tag else np.nan, "keep_share": keep,
                             "mean_tv": float(tvm.loc[key + (tag,)]) if tag else np.nan,
                             "n_draws": int(((r[level] == pd.Series(base)).all(axis=1) & (r.method == m)).sum())})
    c, pe = pd.DataFrame(cells), pd.DataFrame(per_enc)
    save(c, "s6", "cells.csv")
    save(pe, "s6", "per_encoder.csv")
    ci = c.set_index(["dataset", "s", "method"])
    tvc = {(d, s, e): ci.loc[(d, s, f"sinkhorn+{e}"), "mean_tv"] for d in E3DS for s in S_GRID for e in EST}
    n1 = sum(tvc[(d, s, "mlls")] < tvc[(d, s, "est")] for d in E3DS for s in S_GRID)
    n2 = sum(tvc[(d, s, "bbse")] < tvc[(d, s, "est")] for d in E3DS for s in S_GRID)
    k3 = {f"{d}|s={s}": ci.loc[(d, s, "sinkhorn+mlls"), "keep_share"] for d in E3DS for s in (1.0, 1.5)}
    n3 = sum(bool(v >= 0.5) for v in k3.values() if np.isfinite(v))
    d4 = {d: float(ci.loc[(d, 0.0, "sinkhorn+mlls"), "mean_acc_pts"] - ci.loc[(d, 0.0, "sinkhorn_uniform"), "mean_acc_pts"])
          for d in E3DS}
    out["mean_tv"] = {f"{d}|s={s}": {e: round(float(tvc[(d, s, e)]), 4) for e in EST} for d in E3DS for s in S_GRID}
    out["S6-1_cells"], out["S6-2_cells"] = int(n1), int(n2)
    out["S6-1"] = "supported" if n1 >= 6 else "not supported"
    out["S6-2"] = "supported" if n2 >= 6 else "not supported"
    out["S6-3_keep_share_sinkhorn_mlls"] = {k: (round(float(v), 4) if np.isfinite(v) else None) for k, v in k3.items()}
    out["S6-3_cells"] = int(n3)
    out["S6-3"] = "supported" if n3 >= 3 else "not supported"
    out["S6-4_diff_pts_sinkhorn_mlls_minus_uniform_s0"] = {d: round(v, 4) for d, v in d4.items()}
    out["S6-4"] = "supported" if all(abs(v) <= 1.0 for v in d4.values()) else "not supported"
    out["mean_gain_pts"] = {f"{d}|s={s}": {m: round(float(ci.loc[(d, s, m), "mean_gain_pts"]), 3)
                                           for m in sorted(r.method.unique()) if m != "raw"} for d in E3DS for s in S_GRID}
    out["keep_share"] = {f"{d}|s={s}": {m: (round(float(ci.loc[(d, s, m), "keep_share"]), 4)
                                            if np.isfinite(ci.loc[(d, s, m), "keep_share"]) else None)
                                        for m in sorted(r.method.unique()) if "+" in m} for d in E3DS for s in S_GRID}
    out["fit_diagnostics"] = {"em_converged_all": bool(pr[pr.estimator == "mlls"].em_converged.astype(bool).all()),
                              "em_iters_range": [int(pr.em_iters.min()), int(pr.em_iters.max())],
                              "bcts_success_all": bool(pr.bcts_success.all()),
                              "bbse_negative_clipped_range": [int(pr.bbse_n_negative_clipped.min()),
                                                              int(pr.bbse_n_negative_clipped.max())],
                              "T_cal_range": [float(pr.T_cal.min()), float(pr.T_cal.max())],
                              "bcts_a_range": [float(pr.bcts_a.min()), float(pr.bcts_a.max())]}
    return out


def score():
    v = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if (OUT / "d9/units.csv").exists():
        v["D9"] = score_d9()
    if (OUT / "s6/runs.csv").exists():
        v["S6"] = score_s6()
    (OUT / "verdicts.json").write_text(json.dumps(v, indent=1, default=float))
    print(json.dumps(v, indent=1, default=float))


def provenance():
    lines = ["# results/review_v8 provenance", "",
             "Written by `research_notes/review_v8/experiments.py provenance`. EXPLORATORY (see "
             "`research_notes/review_v8/DESIGN.md`). sha256 of every output file:", "", "| file | sha256 | bytes |",
             "|---|---|---|"]
    for f in sorted(OUT.rglob("*")):
        if f.is_file() and f.name != "PROVENANCE.md":
            lines.append(f"| `{f.relative_to(OUT).as_posix()}` | `{hashlib.sha256(f.read_bytes()).hexdigest()}` | {f.stat().st_size} |")
    (OUT / "PROVENANCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ------------------------------------------------------------------ self-tests on synthetic data only
def selftest():
    import statsmodels.formula.api as smf
    rng = np.random.default_rng(1)
    # hash split
    h = halves("x", 20000)
    assert abs(h.mean() - 0.5) < 0.01, h.mean()
    # OLS against statsmodels
    n = 300
    df = pd.DataFrame(dict(y=rng.normal(size=n), x=rng.normal(size=n), lk=rng.integers(3, 7, n).astype(float),
                           enc=rng.choice(list("abcde"), n)))
    m = smf.ols("y ~ x + lk + C(enc)", df).fit()
    mine = ols_xk(df.y.values, df.x.values, df.lk.values, df.enc.values)
    assert np.allclose(mine, (m.params["x"], m.params["lk"]), atol=1e-10)
    # BCTS recovers a known temperature and biases
    K, n = 5, 60000
    S = rng.uniform(-0.2, 0.6, size=(n, K))
    a_t, b_t = 7.0, np.array([0.5, -0.3, 0.0, 0.2, -0.4])
    y = np.array([rng.choice(K, p=p) for p in softmax(a_t * S + b_t, axis=1)])
    a, b, info = fit_bcts(S, y, 1.0)
    assert abs(a - a_t) / a_t < 0.05 and np.abs((b - b.mean()) - (b_t - b_t.mean())).max() < 0.05, (a, b, info)
    # BBSE and MLLS + BCTS recover a known shifted prior on cosine-like data
    K, d = 4, 8
    mu = rng.normal(size=(K, d))
    mu /= np.linalg.norm(mu, axis=1, keepdims=True)

    def draw(labels):
        X = mu[labels] + 0.45 * rng.normal(size=(len(labels), d))
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    yv = rng.choice(K, 4000)
    pi_t = np.array([0.55, 0.25, 0.15, 0.05])
    yb = rng.choice(K, 20000, p=pi_t)
    Sv, Sb = draw(yv) @ mu.T, draw(yb) @ mu.T
    pi_s = np.bincount(yv, minlength=K) / len(yv)
    p_b, _ = bbse(Sv.argmax(1), yv, Sb.argmax(1), K, pi_s)
    a, b, _ = fit_bcts(Sv, yv, 10.0)
    p_m, it, conv = mlls_em(softmax(a * Sb + b, axis=1), pi_s)
    true_tv = tv(pi_t, np.bincount(yb, minlength=K) / len(yb))
    print(f"selftest: BBSE TV {tv(p_b, pi_t):.4f}, MLLS TV {tv(p_m, pi_t):.4f} (EM {it} it, converged {conv}), "
          f"sampling TV {true_tv:.4f}, raw-picks TV {tv(np.bincount(Sb.argmax(1), minlength=K) / len(yb), pi_t):.4f}")
    assert tv(p_b, pi_t) < 0.03 and tv(p_m, pi_t) < 0.03 and conv
    # floor leaves positive priors untouched, fixes zeros
    p = np.array([0.5, 0.5, 0.0])
    assert np.array_equal(floor_prior(np.array([0.2, 0.8])), np.array([0.2, 0.8])) and floor_prior(p).min() > 0
    print("selftest ok")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        {"d9": run_d9, "s6": run_s6}[sys.argv[2]]()
    elif cmd == "score":
        score()
    elif cmd == "provenance":
        provenance()
    else:
        selftest()
