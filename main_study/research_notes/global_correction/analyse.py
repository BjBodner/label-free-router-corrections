"""EXPLORATORY: summarise the global-correction outputs (out/*.csv) into out/summary_*.csv
and print the tables quoted in FINDINGS.md.

Recovery ratio of a global variant X of correction c:
    R = sum over cells (acc_c[X] - acc_raw) / sum over cells (acc_c[IN] - acc_raw)
with cells = encoder x dataset (x option text). Per-cell ratios are noisy when the in-domain
gain is small, so the pooled ratio is the headline and the per-cell median is shown only over
cells with an in-domain gain >= 1 point.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
STD = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn",
       "centring_inverted_softmax"]
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def load_main(K="max", tag=""):
    f = OUT / f"main_K{K}{tag}.csv"
    df = pd.read_csv(f)
    keys = ["encoder", "dataset", "option_text", "variant"]
    num = ["accuracy", "busiest_ratio", "max_vs_true", "pick_skew", "oos_auroc"]
    return df.groupby(keys)[num].mean().reset_index()   # mean over subsets (K=32)


def wide(df, metric="accuracy"):
    return df.pivot_table(index=["encoder", "dataset", "option_text"], columns="variant", values=metric)


def recovery_table(W, banks):
    raw = W["raw"]
    out = []
    for c in STD:
        gin = W[f"{c}[IN]"] - raw
        r = {"correction": c, "gain_IN_pts": 100 * gin.mean()}
        for b in banks:
            col = f"{c}[{b}]"
            if col not in W:
                continue
            g = W[col] - raw
            big = gin >= 0.01
            r.update({f"gain_{b}_pts": 100 * g.mean(),
                      f"R_{b}": g.sum() / gin.sum(),
                      f"medR_{b}": float(np.median(g[big] / gin[big])) if big.any() else np.nan,
                      f"beats_raw_{b}": f"{int((g > 0).sum())}/{len(g)}",
                      f"within0.5_{b}": f"{int((W[col] >= W[f'{c}[IN]'] - 0.005).sum())}/{len(g)}"})
        out.append(r)
    return pd.DataFrame(out)


def zero_traffic_table(W, banks):
    raw = W["raw"]
    ref = W["centring_inverted_softmax[IN]"] - raw
    rows = []
    cand = ["optc_both[0]", "csls_opt[0]", "cf_prior[0]", "sinkhorn_batch[T]"]
    for b in banks:
        cand += [f"centring[{b}]", f"whiten_optc[{b}]", f"option_prior[{b}]", f"centring_inverted_softmax[{b}]"]
    cand += ["centring[IN]", "whiten_optc[IN]", "centring_inverted_softmax[IN]"]
    for v in cand:
        if v not in W:
            continue
        g = W[v] - raw
        rows.append({"variant": v, "gain_pts": 100 * g.mean(), "share_of_best_IN(CIS)": g.sum() / ref.sum(),
                     "beats_raw": f"{int((g > 0).sum())}/{len(g)}"})
    return pd.DataFrame(rows)


def swap_table(W, banks):
    raw = W["raw"]
    rows = []
    allb = ["IN"] + list(banks)
    for a in allb:
        for b in allb:
            v = "centring_inverted_softmax[IN]" if a == b == "IN" else (
                f"centring_inverted_softmax[{a}]" if a == b else f"cis_mu{a}_L{b}")
            if v in W:
                rows.append({"mean_from": a, "IS_normaliser_from": b, "gain_pts": 100 * (W[v] - raw).mean()})
    return pd.DataFrame(rows).pivot(index="mean_from", columns="IS_normaliser_from", values="gain_pts")


def per_dataset(W, variants):
    raw = W["raw"]
    D = {v: 100 * (W[v] - raw) for v in variants if v in W}
    return pd.DataFrame(D).groupby(level="dataset").mean()


def bootstrap_cells(tag="", a="centring[LODO]", b="centring[IN]", cond="name_def", n_boot=2000):
    """Paired bootstrap of acc(a) - acc(b) per encoder x dataset (K_max)."""
    rows = []
    rng = np.random.default_rng(0)
    for f in sorted((OUT / "perquery").glob(f"*__{cond}{tag}.npz")):
        enc, ds, _ = f.stem.split("__")
        z = np.load(f)
        if a not in z or b not in z:
            continue
        d = z[a].astype(float) - z[b].astype(float)
        bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
        rows.append({"encoder": enc, "dataset": ds, "diff_pts": 100 * d.mean(),
                     "lo": 100 * np.percentile(bs, 2.5), "hi": 100 * np.percentile(bs, 97.5)})
    return pd.DataFrame(rows)


def main(tag=""):
    banks = ["LODO"] + (["GEN"] if tag else [])
    res = {}
    for K in ("max", 32):
        f = OUT / f"main_K{K}{tag}.csv"
        if not f.exists():
            continue
        M = load_main(K, tag)
        for cond in sorted(M.option_text.unique()):
            W = wide(M[M.option_text == cond])
            print(f"\n===== K={K} option_text={cond} ({len(W)} cells) =====")
            t = recovery_table(W, banks)
            print(t.round(2).to_string(index=False))
            t.to_csv(OUT / f"summary_recovery_K{K}_{cond}{tag}.csv", index=False)
            z = zero_traffic_table(W, banks)
            print(z.round(2).to_string(index=False))
            z.to_csv(OUT / f"summary_zero_traffic_K{K}_{cond}{tag}.csv", index=False)
            if K == "max":
                print(swap_table(W, banks).round(2))
                pdv = per_dataset(W, [f"{c}[{b}]" for c in ("centring", "option_prior", "inverted_softmax",
                                                          "centring_inverted_softmax", "sinkhorn")
                                      for b in ["IN"] + banks] + ["optc_both[0]", "cf_prior[0]", "sinkhorn_batch[T]"])
                print(pdv.round(1).T)
                pdv.T.to_csv(OUT / f"summary_per_dataset_K{K}_{cond}{tag}.csv")
                H = wide(M[M.option_text == cond], "busiest_ratio")
                Mx = wide(M[M.option_text == cond], "max_vs_true")
                hv = ["raw", "centring[IN]"] + [f"centring[{b}]" for b in banks] + \
                     ["centring_inverted_softmax[IN]"] + [f"centring_inverted_softmax[{b}]" for b in banks]
                print("busiest_ratio (CLINC150, BANKING77) / max_vs_true (HWU64, MASSIVE), mean over encoders")
                hub = pd.concat([H.loc[(slice(None), ["clinc150", "banking77"]), hv],
                                 Mx.loc[(slice(None), ["hwu64", "massive_en"]), hv]]).groupby(level="dataset").mean()
                print(hub.round(2).T)
                hub.T.to_csv(OUT / f"summary_hub_K{K}_{cond}{tag}.csv")
            res[(K, cond)] = W
    for b in banks:
        for c in ("centring", "centring_inverted_softmax", "option_prior"):
            bt = bootstrap_cells(tag, f"{c}[{b}]", f"{c}[IN]")
            if len(bt):
                print(f"\npaired bootstrap {c}[{b}] - {c}[IN], K_max name_def: "
                      f"CI excludes 0 below: {int((bt.hi < 0).sum())}/{len(bt)}, above: {int((bt.lo > 0).sum())}/{len(bt)}")
                bt.to_csv(OUT / f"summary_bootstrap_{c}_{b}{tag}.csv", index=False)
    # P5: does the offset diagnostic predict per-cell recovery of centring?
    g = OUT / f"diag_geometry{tag}.csv"
    if g.exists() and ("max", "name_def") in res:
        G = pd.read_csv(g).set_index(["encoder", "dataset"])
        W = res[("max", "name_def")].droplevel("option_text")
        for b in banks:
            gin = W["centring[IN]"] - W["raw"]
            loss = 100 * (W["centring[IN]"] - W[f"centring[{b}]"])
            x = G[f"offset_err_centred_{b}"].reindex(loss.index)
            from scipy.stats import spearmanr
            print(f"\nP5 {b}: Spearman(offset_err_centred, centring loss vs IN) = "
                  f"{spearmanr(x, loss)[0]:.2f} over {len(loss)} cells")
        print(G.round(3).T)
    o = OUT / f"diag_option_stats{tag}.csv"
    if o.exists():
        print(pd.read_csv(o).groupby("other").mean(numeric_only=True).round(2))
    a = OUT / f"arrival{tag}.csv"
    if a.exists():
        A = pd.read_csv(a)
        A["src"] = A.source + A.n0.map(lambda n: f"({n})" if n else "")
        T = A.groupby(["correction", "src", "n_in"]).accuracy.mean().unstack("n_in") * 100
        print("\narrival (mean accuracy, %, over encoders x datasets x seeds)")
        print(T.round(1))
        T.to_csv(OUT / f"summary_arrival{tag}.csv")
    on = OUT / f"online{tag}.csv"
    if on.exists():
        Z = pd.read_csv(on)
        T = Z.groupby(["method", "warm", "t_end"]).accuracy.mean().unstack("t_end") * 100
        print("\nonline EMA, stationary stream (mean accuracy per 1,000-query window, %)")
        print(T.round(1))
        T.to_csv(OUT / f"summary_online{tag}.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
