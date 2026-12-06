"""EXPLORATORY: tables and figures for FINDINGS.md from results/{matrix_rows,hparam_rows,predictors}.csv.

    python research_notes/transfer/analyse.py
Writes results/tables/*.csv, results/tables/*.md and figures/*.png.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common as K

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

TAB, FIG = K.OUT / "tables", K.HERE / "figures"
CORRS = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn",
         "centring_inverted_softmax"]
CLAB = {"centring": "Centring", "whitening": "Whitening", "option_prior": "Option prior", "csls": "CSLS",
        "inverted_softmax": "Inverted softmax", "sinkhorn": "Sinkhorn", "centring_inverted_softmax": "Centring+IS"}
SRCS = K.DATASETS + ["pooled3", "pooled4"]
SLAB = {**K.SHORT, "pooled3": "other 3", "pooled4": "all 4"}
# Okabe-Ito: vermillion (worse than in-domain) - white - blue (better)
OI_DIV = LinearSegmentedColormap.from_list("oi_div", ["#D55E00", "#FFFFFF", "#0072B2"])
N_BOOT, BOOT_SEED = 1000, 20261130


def md(df, floatfmt=".1f"):
    """Minimal Markdown table (no tabulate dependency; the shared venv is left untouched)."""
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    idx = [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in df.index]
    head = "| " + (df.index.name or "") + " | " + " | ".join(map(str, df.columns)) + " |"
    sep = "|---|" + "---:|" * len(df.columns)
    body = ["| " + i + " | " + " | ".join(f(v) for v in row) + " |" for i, row in zip(idx, df.values)]
    return "\n".join([head, sep] + body)


def load_matrix():
    m = pd.read_csv(K.OUT / "matrix_rows.csv")
    m["conc"] = np.where(m.target.isin(["clinc150", "banking77"]), m.busiest_ratio, m.max_vs_true)
    a = m[m.level == "a"]
    ind = a[a.source == a.target][["encoder", "target", "correction", "accuracy", "conc"]].rename(
        columns={"accuracy": "acc_in", "conc": "conc_in"})
    raw = a[a.correction == "raw"][["encoder", "target", "accuracy", "conc"]].rename(
        columns={"accuracy": "acc_raw", "conc": "conc_raw"})
    m = m.merge(raw, on=["encoder", "target"])
    m["base_corr"] = m.correction.str.split("|").str[0].replace({"cis": "centring_inverted_softmax"})
    m = m.merge(ind.rename(columns={"correction": "base_corr"}), on=["encoder", "target", "base_corr"], how="left")
    m["d_acc"] = 100 * (m.accuracy - m.acc_in)          # vs in-domain bank, points
    m["gain"] = 100 * (m.accuracy - m.acc_raw)          # vs raw, points
    m["gain_in"] = 100 * (m.acc_in - m.acc_raw)
    m["d_conc"] = m.conc - m.conc_in
    return m


def boot_cells(m):
    """Paired bootstrap of the encoder-mean d_acc for every (target, source, correction) cell.
    The eval queries are identical across encoders, so one resample index serves all five."""
    corr = np.load(K.OUT / "matrix_correct.npz")
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for tgt in K.DATASETS:
        n = int(m[m.target == tgt].n.iloc[0])
        idx = rng.integers(0, n, size=(N_BOOT, n))
        for cn in CORRS:
            for src in SRCS:
                if src == tgt:
                    continue
                diffs = []
                for enc in K.OPEN_ENCODERS:
                    k1, k0 = f"{enc}|{tgt}|{src}|{cn}", f"{enc}|{tgt}|{tgt}|{cn}"
                    if k1 in corr and k0 in corr:
                        diffs.append(corr[k1].astype(float) - corr[k0].astype(float))
                if not diffs:
                    continue
                d = np.mean(diffs, axis=0)
                bs = 100 * d[idx].mean(1)
                out.append(dict(target=tgt, source=src, correction=cn, d_acc=100 * d.mean(),
                                lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                                n_enc=len(diffs)))
    return pd.DataFrame(out)


def heatmap(mat, title, fname, alt, fmt="{:+.1f}", vlim=None, cbar_label="", diag_text=None):
    """mat: dict corr -> DataFrame (targets x sources). Direct labels in every cell."""
    n = len(mat)
    cols = 4 if n > 4 else n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.1 * cols, 2.55 * rows + 0.6), squeeze=False)
    allv = np.concatenate([d.values.ravel() for d in mat.values()])
    v = vlim or max(1e-6, np.nanmax(np.abs(allv)))
    norm = TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v)
    for ax, (cn, d) in zip(axes.ravel(), mat.items()):
        ax.imshow(d.values, cmap=OI_DIV, norm=norm, aspect="auto")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                val = d.values[i, j]
                is_diag = d.index[i] == d.columns[j]
                txt = (diag_text(cn, d.index[i]) if (is_diag and diag_text) else
                       ("" if np.isnan(val) else fmt.format(val)))
                dark = not np.isnan(val) and abs(val) > 0.6 * v
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                        color="white" if dark else "#222", fontweight="bold" if is_diag else "normal")
        ax.set_xticks(range(d.shape[1]), [SLAB[c] for c in d.columns], fontsize=8)
        ax.set_yticks(range(d.shape[0]), [K.SHORT[r] for r in d.index], fontsize=8)
        ax.set_title(CLAB.get(cn, cn), fontsize=10, color="#222")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11, color="#222", x=0.01, ha="left")
    fig.text(0.01, 0.005, "rows = target dataset (queries + options); columns = source of the 5,000-utterance bank. "
             + cbar_label, fontsize=8, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / fname, dpi=160)
    plt.close(fig)
    (FIG / (fname.rsplit(".", 1)[0] + ".alt.txt")).write_text(alt, encoding="utf-8")


def matrices(m, value):
    a = m[m.level == "a"]
    g = a.groupby(["correction", "target", "source"])[value].mean().reset_index()
    out = {}
    for cn in CORRS:
        d = g[g.correction == cn].pivot(index="target", columns="source", values=value)
        out[cn] = d.reindex(index=K.DATASETS, columns=SRCS)
    return out


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    m = load_matrix()
    a = m[m.level == "a"]

    # ---------------------------------------------------------------- level (a)
    dacc = matrices(m, "d_acc")
    gain = matrices(m, "gain")
    dconc = matrices(m, "d_conc")
    gin = a[a.source == a.target].groupby(["correction", "target"]).gain.mean()
    with open(TAB / "matrix_tables.md", "w", encoding="utf-8") as f:
        for cn in CORRS:
            f.write(f"\n### {CLAB[cn]}: accuracy vs in-domain bank (pts, mean of 5 encoders)\n\n")
            f.write(md(dacc[cn].rename(index=K.SHORT, columns=SLAB), "+.1f") + "\n")
            f.write(f"\n{CLAB[cn]}: gain over raw (pts)\n\n" + md(gain[cn].rename(index=K.SHORT, columns=SLAB), "+.1f") + "\n")
            f.write(f"\n{CLAB[cn]}: concentration change vs in-domain (busiest_ratio CLINC/BANK, max_vs_true HWU/MASSIVE)\n\n"
                    + md(dconc[cn].rename(index=K.SHORT, columns=SLAB), "+.2f") + "\n")
    long = a.groupby(["correction", "target", "source"])[["d_acc", "gain", "gain_in", "d_conc", "conc", "conc_in"]].mean()
    long.to_csv(TAB / "matrix_encoder_mean.csv")
    a.to_csv(TAB / "matrix_per_encoder.csv", index=False)

    raw_conc = a[a.correction == "raw"].groupby("target").conc.mean()
    heatmap(dacc, "Accuracy with a foreign bank minus accuracy with the in-domain bank (points; mean of 5 open encoders)",
            "transfer_dacc.png",
            alt=("Seven small heatmaps, one per hubness correction. Rows are the target datasets (CLINC150, BANKING77, "
                 "HWU64, MASSIVE-en); columns are the source of the 5,000-utterance bank (the four datasets, the other "
                 "three pooled, all four pooled). Each cell is printed with the accuracy change in points against the "
                 "target's own bank (bold diagonal = 0 by definition). Vermillion = worse than in-domain, blue = better. "
                 "See FINDINGS.md section 3 for the numbers."),
            cbar_label="Cell = accuracy(foreign bank) - accuracy(own bank); vermillion worse, blue better. Validation (rehearsal half B), K_max, name_def.",
            diag_text=lambda cn, t: f"0 ({gin[(cn, t)]:+.1f})")
    heatmap(gain, "Accuracy gain over raw cosine (points; mean of 5 open encoders)", "transfer_gain.png",
            alt=("Seven heatmaps in the same layout, now showing each correction's accuracy gain over raw cosine "
                 "in points for each target (row) and bank source (column); the bold diagonal is the in-domain gain. "
                 "Blue = the correction helps, vermillion = it hurts."),
            cbar_label="Cell = accuracy(correction, bank) - accuracy(raw). Bold = in-domain bank.")
    heatmap(dconc, "Change in hub concentration vs the in-domain bank (mean of 5 open encoders)", "transfer_dconc.png",
            fmt="{:+.2f}",
            alt=("Seven heatmaps in the same layout showing the change in the pre-registered concentration metric "
                 "(busiest_ratio for CLINC150 and BANKING77, max_vs_true for HWU64 and MASSIVE) when the in-domain bank "
                 "is replaced by the column's bank. Here positive (blue) means MORE concentration than in-domain, i.e. worse."),
            cbar_label="Cell = concentration(foreign) - concentration(own); positive = more hub concentration.")

    bt = boot_cells(m)
    bt.to_csv(TAB / "dacc_bootstrap.csv", index=False)

    # summary per correction: mean over the 12 single-source off-diagonal pairs, and pooled3
    off = a[(a.source != a.target) & a.source.isin(K.DATASETS) & (a.correction != "raw")]
    summ = pd.DataFrame({
        "in-domain gain": a[(a.source == a.target)].groupby("correction").gain.mean(),
        "foreign gain (mean 12 pairs)": off.groupby("correction").gain.mean(),
        "worst pair gain": off.groupby(["correction", "target", "source"]).gain.mean().groupby("correction").min(),
        "other-3 pooled gain": a[a.source == "pooled3"].groupby("correction").gain.mean(),
        "all-4 pooled gain": a[a.source == "pooled4"].groupby("correction").gain.mean(),
        "d conc (foreign, mean)": off.groupby("correction").d_conc.mean(),
        "share of foreign cells with gain>0": off.groupby("correction").gain.apply(lambda x: (x > 0).mean()),
    }).reindex(CORRS)
    summ.to_csv(TAB / "summary_by_correction.csv")
    (TAB / "summary_by_correction.md").write_text(md(summ.rename(index=CLAB), "+.2f"), encoding="utf-8")

    # ---------------------------------------------------------------- level (c)
    c = m[m.level == "c"]
    lc = c.groupby(["correction", "target"]).d_acc.mean().unstack()
    full = off[off.correction.isin(["whitening", "centring_inverted_softmax"])].groupby(["correction", "target"]).d_acc.mean().unstack()
    lc = pd.concat([full.rename(index={"whitening": "whitening|mean=src,cov=src", "centring_inverted_softmax": "cis|mean=src,bank=src"}), lc])
    lc["mean"] = lc.mean(1)
    lc.to_csv(TAB / "level_c.csv")
    (TAB / "level_c.md").write_text(md(lc.rename(columns=K.SHORT), "+.2f"), encoding="utf-8")

    # ---------------------------------------------------------------- level (b)
    hs = pd.DataFrame(columns=["grid"])
    if (K.OUT / "hparam_rows.csv").exists():
        hs = _level_b()

    # ---------------------------------------------------------------- predictors
    _predictors(off, summ, lc, hs)


def _level_b():
    h = pd.read_csv(K.OUT / "hparam_rows.csv")
    hb = []
    for (enc, ds, cn), g in h.groupby(["encoder", "dataset", "correction"]):
        g = g.sort_values("value")
        fz = g[np.isclose(g.value, g.frozen)].iloc[0]
        for grid_name, sel in [("prereg grid", g[g.value.isin(_sel_grid(cn))]), ("extended grid", g)]:
            # tie -> smaller value, as in select_hparams.py
            pick = sel.loc[sel.acc_fit.round(6).eq(sel.acc_fit.round(6).max())].iloc[0]
            hb.append(dict(encoder=enc, dataset=ds, correction=cn, grid=grid_name, frozen=fz.value,
                           chosen=pick.value, regret=100 * (pick.acc_eval - fz.acc_eval),
                           oracle_regret=100 * (sel.acc_eval.max() - fz.acc_eval),
                           frozen_gain=100 * (fz.acc_eval - fz.raw_eval)))
    hb = pd.DataFrame(hb)
    hb.to_csv(TAB / "hparam_regret_per_encoder.csv", index=False)
    hs = hb.groupby(["grid", "correction", "dataset"]).agg(
        frozen=("frozen", "first"), chosen_median=("chosen", "median"),
        regret_mean=("regret", "mean"), regret_max=("regret", "max"),
        oracle_regret_mean=("oracle_regret", "mean"), frozen_gain=("frozen_gain", "mean")).reset_index()
    hs.to_csv(TAB / "hparam_regret.csv", index=False)
    (TAB / "hparam_regret.md").write_text(md(hs.set_index(["grid", "correction", "dataset"]), ".2f"), encoding="utf-8")
    curves = h.groupby(["correction", "dataset", "value"]).apply(
        lambda g: 100 * (g.acc_eval - g.raw_eval).mean()).unstack("dataset")
    curves.to_csv(TAB / "hparam_curves.csv")
    _hparam_fig(h)
    return hs


def _pick_kl():
    """Label-free, per (encoder, source A, target B): KL(B-bank || A-bank) between the raw-argmax
    pick distributions the two banks induce over B's options (add-1/n smoothing), and its reverse.
    The per-option mechanism (mechanism.py) says this mismatch is what a foreign bank changes."""
    rows = []
    for enc in K.OPEN_ENCODERS:
        banks = {d: K.bank(enc, d) for d in K.DATASETS}
        for tgt in K.DATASETS:
            O = K.options(enc, tgt)
            P = {s: (np.bincount((banks[s] @ O.T).argmax(1), minlength=O.shape[0]) + 1.0) for s in K.DATASETS}
            P = {s: v / v.sum() for s, v in P.items()}
            for src in K.DATASETS:
                rows.append(dict(encoder=enc, source=src, target=tgt,
                                 pick_kl=float((P[tgt] * np.log(P[tgt] / P[src])).sum()),
                                 pick_kl_rev=float((P[src] * np.log(P[src] / P[tgt])).sum())))
    return pd.DataFrame(rows)


def _predictors(off, summ, lc, hs):
    p = pd.read_csv(K.OUT / "predictors.csv").merge(_pick_kl(), on=["encoder", "source", "target"])
    p.to_csv(TAB / "predictors_all.csv", index=False)
    off2 = off.merge(p, on=["encoder", "source", "target"])
    feats = ["mean_dist2_rel", "mmd2", "opt_cover", "q_cover_rel", "prior_corr", "support", "pick_kl", "pick_kl_rev", "name_overlap", "text_overlap"]
    res = []
    for cn in CORRS:
        g = off2[off2.correction == cn]
        for ft in feats:
            within = [spearmanr(gg[ft], gg.d_acc).statistic for _, gg in g.groupby("encoder")]
            pooled = spearmanr(g[ft], g.d_acc).statistic
            res.append(dict(correction=cn, feature=ft, rho_within_mean=np.nanmean(within),
                            rho_within_min=np.nanmin(within), rho_within_max=np.nanmax(within),
                            rho_pooled=pooled))
    res = pd.DataFrame(res)
    res.to_csv(TAB / "predictor_spearman.csv", index=False)
    piv = res.pivot(index="feature", columns="correction", values="rho_within_mean").reindex(index=feats, columns=CORRS)
    (TAB / "predictor_spearman.md").write_text(md(piv.rename(columns=CLAB), "+.2f"), encoding="utf-8")
    pm = p[p.source != p.target].groupby(["target", "source"])[feats + ["mean_cos"]].mean()
    pm.to_csv(TAB / "predictors_encoder_mean.csv")
    (TAB / "predictors_encoder_mean.md").write_text(md(pm.rename(index={**K.SHORT}), ".3f"), encoding="utf-8")
    _predictor_fig(off2)
    print(summ.round(2).to_string())
    print(lc.round(2).to_string())
    print(hs[hs.grid == "prereg grid"].round(2).to_string())
    print(piv.round(2).to_string())


def _sel_grid(cn):
    return {"csls": [5, 10, 20], "whitening": [0.1, 1.0, 10.0, 100.0]}.get(cn, [0.5, 0.75, 1.0, 1.25, 1.5])


OI = {"clinc150": "#0072B2", "banking77": "#E69F00", "hwu64": "#009E73", "massive_en": "#CC79A7"}


def _hparam_fig(h):
    cns = ["inverted_softmax", "centring_inverted_softmax", "sinkhorn", "whitening", "csls"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.4))
    for ax, cn in zip(axes, cns):
        g = h[h.correction == cn].groupby(["dataset", "value"]).apply(
            lambda x: 100 * (x.acc_eval - x.raw_eval).mean()).unstack("dataset")
        xs = np.arange(len(g.index))
        ends = sorted(((g[ds].values[-1], ds) for ds in K.DATASETS))
        span = np.nanmax(g.values) - np.nanmin(g.values)
        ypos, last = {}, -np.inf
        for v, ds in ends:                      # keep direct labels >= 7% of the y-span apart
            last = max(v, last + 0.07 * span)
            ypos[ds] = last
        for ds in K.DATASETS:
            ax.plot(xs, g[ds].values, color=OI[ds], lw=1.8, marker="o", ms=3)
            ax.text(xs[-1] + 0.25, ypos[ds], K.SHORT[ds], color=OI[ds], fontsize=8, va="center")
            jb = int(np.nanargmax(g[ds].values))
            ax.plot(xs[jb], g[ds].values[jb], marker="*", ms=9, color=OI[ds], mec="#222", mew=0.5)
        fz = h[h.correction == cn].frozen.iloc[0]
        jf = int(np.flatnonzero(np.isclose(g.index.values, fz))[0])
        ax.axvline(jf, color="#999", ls="--", lw=1)
        ax.text(jf, ax.get_ylim()[1], " frozen", color="#666", fontsize=8, va="top")
        ax.axhline(0, color="#BBB", lw=0.8)
        ax.set_xticks(xs, [f"{v:g}" for v in g.index], fontsize=7)
        ax.set_xlim(-0.4, len(xs) + 0.9)
        ax.set_title(f"{CLAB[cn]} ({h[h.correction == cn].param.iloc[0]})", fontsize=10)
        ax.set_ylabel("gain over raw (pts)" if cn == cns[0] else "", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Hyperparameter transfer: gain over raw on validation half B vs the hyperparameter (mean of 5 open encoders; star = best per dataset)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "hparam_curves.png", dpi=160)
    plt.close(fig)
    (FIG / "hparam_curves.alt.txt").write_text(
        "Five line charts, one per tunable correction (inverted softmax c, centring+IS c, Sinkhorn c, whitening "
        "epsilon, CSLS k). Each has one line per dataset (CLINC150 blue, BANKING77 orange, HWU64 bluish green, "
        "MASSIVE reddish purple, labelled at the line end) showing the encoder-mean accuracy gain over raw on the "
        "rehearsal eval half. A dashed grey line marks the frozen value; a star marks each dataset's best value.",
        encoding="utf-8")


def _predictor_fig(off2):
    cns = ["centring", "inverted_softmax", "sinkhorn", "centring_inverted_softmax"]
    fts = [("mmd2", "MMD$^2$ between banks"), ("pick_kl_rev", "KL(foreign picks || own picks) on target options")]
    fig, axes = plt.subplots(len(fts), len(cns), figsize=(14, 6.2), squeeze=False)
    for r, (ft, flab) in enumerate(fts):
        for cidx, cn in enumerate(cns):
            ax = axes[r, cidx]
            g = off2[off2.correction == cn].groupby(["target", "source"])[[ft, "d_acc"]].mean().reset_index()
            for _, row in g.iterrows():
                ax.scatter(row[ft], row.d_acc, color=OI[row.target], s=28, zorder=3)
                ax.annotate(f"{K.SHORT[row.source][0]}", (row[ft], row.d_acc), xytext=(3, 2),
                            textcoords="offset points", fontsize=7, color="#666")
            ax.axhline(0, color="#BBB", lw=0.8)
            rho = spearmanr(g[ft], g.d_acc).statistic
            ax.set_title(f"{CLAB[cn]}  (rho = {rho:+.2f}, 12 pairs)", fontsize=9)
            ax.set_xlabel(flab, fontsize=8)
            if cidx == 0:
                ax.set_ylabel("acc vs in-domain bank (pts)", fontsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    for ds in K.DATASETS:
        axes[0, -1].text(1.02, 0.9 - 0.12 * K.DATASETS.index(ds), f"target {K.SHORT[ds]}", color=OI[ds],
                         transform=axes[0, -1].transAxes, fontsize=8)
    fig.suptitle("What predicts transfer? Encoder-mean accuracy loss vs two label-free bank descriptors "
                 "(dot colour = target; letter = source initial)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "predictors.png", dpi=160)
    plt.close(fig)
    (FIG / "predictors.alt.txt").write_text(
        "Two rows of four scatter plots. Each dot is one ordered (source bank, target dataset) pair, averaged over "
        "the five open encoders; its colour gives the target (CLINC150 blue, BANKING77 orange, HWU64 bluish green, "
        "MASSIVE reddish purple) and a small letter the source. The y-axis is the accuracy change against the "
        "in-domain bank. Top row: x = MMD squared between the source and target banks. Bottom row: x = correlation "
        "between the option-prior vectors the two banks induce on the target's options. Panel titles give "
        "Spearman's rho over the 12 pairs.", encoding="utf-8")


if __name__ == "__main__":
    main()
