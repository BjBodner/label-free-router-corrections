"""Figure 1: the two axes. (a) How much: headroom. (b) Whether: the traffic prior.

Writes paper/latex/figs/fig1_two_axes.{pdf,png} (6.5 in wide, for \\textwidth) and paper/latex/figs/fig1_values.json
(every number a caption or the text may quote, each with a "source"). Read-only on results/.

    C:/Users/user/.venvs/hubness/Scripts/python.exe paper/scripts/make_fig1_axes.py

Panel (a), POST HOC reading of the pre-registered Phase 1 grid (the data of the matched-raw-error analysis,
research_notes/api_unsat/headroom_vs_k.py: results/phase1/rows.csv, option text name_def, 5 open encoders).
  One point per open encoder x dataset x K cell (K = 8, 16, 32, 64 and the full set; 30 random subsets per K below
  the full set, averaged). x = raw error of the uncorrected router (100 - raw accuracy, points). y = gain of the
  pre-registered best correction for that encoder and dataset (the `best` column of
  results/phase1/analysis/best_gap_by_K.csv, the H1 statistic) over raw cosine, in points. Colour = K (log scale).
  MASSIVE cells are hollow and left out of the fit, because its traffic is skewed (axis 2 limits what a correction
  can recover there). Fit: OLS y ~ x over the cells of the three balanced datasets, with its 95% band for the mean.
  The band ignores clustering by encoder and the nesting of K subsets, so it is descriptive; the paper's inferential
  statement is the subset-level regression with encoder fixed effects (numbers.tex keys crv_hk_*).

Panel (b), EXPLORATORY (E3, predictions hashed in 97e991b; calibrated log-prior control from the review_v2 prior
run, f8fdbf3). CLINC150 and BANKING77 at the full option set; bank and scored test queries both drawn from a Zipf
traffic prior with exponent s over a random ranking of the intents; 3 seeds.
  Lines: centring, Sinkhorn (uniform column marginal), Sinkhorn given the true traffic prior as its column marginal
  (results/credibility/e3/<dataset>.csv) and raw cosine plus the log of the true prior at a calibrated temperature
  (calprior+oracle, results/review_v2/prior/prior.csv, cell E3). y = accuracy gain over raw cosine in points.
  Aggregation: per encoder, mean over the 3 seeds within each dataset, then the mean of the two datasets; the line is
  the mean over the 5 open encoders (equal to the mean of the two per-dataset keys) and the whisker is the range
  (min to max) over the 5 encoders. Per-dataset lines are in fig10_skew (appendix).
  No s = 2 level was run, so the grid is s in {0, 0.5, 1, 1.5}.

C2, the secondary x labels: busiest option's share / mean share. RULE (fixed before plotting):
  ratio(s, K) = max_j pi_j / (1/K) = K / sum_{k=1..K} k^(-s), the busiest share of the Zipf traffic prior pi from
  which E3 drew both the bank and the scored test queries, over the mean share 1/K. It is computed in closed form and
  asserted equal to the per-run top_over_mean column of the E3 CSVs and to the numbers.tex keys
  crv_e3_<dataset>_top_<s>_data. It does not depend on encoder or seed (only the ranking of intents is random).
  As a check only, the realised ratio of the scored test sets (busiest gold count / mean count, mean over 3 seeds) is
  recomputed by replaying the E3 sampler (needs the cached datasets; skipped with a note if unavailable). It is
  larger than the prior ratio at s = 0 because a finite sample of an even prior is not exactly even.
MASSIVE marker. MASSIVE's busiest / mean ratio is the key imb_massive_en_data (training labels, i.e. the bank:
  max count / mean count; its test split gives the same value to two decimals). Its x position is the s at which the
  Zipf curve ratio(s, K) of the same rule reaches that value, solved exactly (the curve is monotone in s, so this is
  interpolation along it), once with K = 150 (CLINC150) and once with K = 77 (BANKING77); the marker sits at the mean
  of the two and its horizontal whisker spans them. Its y values are MASSIVE's observed gains at the full option set,
  mean over the 5 open encoders (keys gap_centring_massive_en_full_open5 and gap_sinkhorn_massive_en_full_open5): an
  unplanned observation on real traffic, shown against the controlled curves, not part of them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fig_common import (BLUE, COLOR, DS4, FIGS, LINESTYLE, MARKER, METHOD, OPEN5, ROOT, VERM,  # noqa: E402
                             assert_matches, plt, read_numbers_tex, save, style)

R = ROOT / "results"
NV = read_numbers_tex()
VALUES = {}  # key -> {"value", "source", ...}
CHECKS = []  # (figure value, numbers.tex key, printed)


def put(key, value, source, nd=None, **extra):
    v = float(value) if isinstance(value, (float, np.floating)) else value
    if nd is not None and isinstance(v, float):
        v = round(v, nd) + 0.0
    VALUES[key] = {"value": v, "source": source, **extra}


def check(value, key):
    p, nd = assert_matches(value, key, NV)
    CHECKS.append({"key": key, "figure_value": round(float(value), 4), "printed": NV[key], "match": True})
    return p


# ============================================================================ panel (a) data
SA = ("results/phase1/rows.csv (option_text name_def, 5 open encoders; mean over the 30 subsets per K < K_max) and "
      "results/phase1/analysis/best_gap_by_K.csv (pre-registered best correction per encoder x dataset)")
rows = pd.read_csv(R / "phase1" / "rows.csv")
rows = rows[(rows.option_text == "name_def") & rows.encoder.isin(OPEN5)]
cell = rows.groupby(["dataset", "encoder", "K", "correction"]).accuracy.mean().unstack("correction")
bg = pd.read_csv(R / "phase1" / "analysis" / "best_gap_by_K.csv")
bg = bg[(bg.option_text == "name_def") & bg.encoder.isin(OPEN5)]
pts = []
for _, b in bg.iterrows():
    ks, gaps = json.loads(b.ks), json.loads(b.gaps)
    for k, g in zip(ks, gaps):
        c = cell.loc[(b.dataset, b.encoder, k)]
        gain = (c[b.best] - c["raw"]) * 100
        assert abs(gain - g * 100) < 1e-6, (b.dataset, b.encoder, k, gain, g)
        pts.append(dict(dataset=b.dataset, encoder=b.encoder, K=k, full=(k == max(ks)), best=b.best,
                        raw_err=(1 - c["raw"]) * 100, gain=gain))
A = pd.DataFrame(pts)
assert len(A) == 5 * (5 + 5 + 4 + 4), len(A)
# the K = 8 and full-set means are printed in the paper: assert the figure's points reproduce them
for d in DS4:
    x = A[A.dataset == d]
    check(x[x.K == 8].gain.mean(), f"best_gap_{d}_k8_open5")
    check(x[x.full].gain.mean(), f"best_gap_{d}_full_open5")
check(A[A.K == 8].groupby("dataset").gain.mean().min(), "best_gap_k8_min_open5")
check(A[A.K == 8].groupby("dataset").gain.mean().max(), "best_gap_k8_max_open5")
check(A[A.full].groupby("dataset").gain.mean().min(), "best_gap_full_min_open5")
check(A[A.full].groupby("dataset").gain.mean().max(), "best_gap_full_max_open5")

bal = A[A.dataset != "massive_en"]
X1 = sm.add_constant(bal[["raw_err"]])
fit = sm.OLS(bal.gain, X1).fit()
X2 = sm.add_constant(pd.DataFrame({"raw_err": bal.raw_err, "log2K": np.log2(bal.K)}))
fit2 = sm.OLS(bal.gain, X2).fit()
X3 = sm.add_constant(pd.DataFrame({"log2K": np.log2(bal.K)}))
fit3 = sm.OLS(bal.gain, X3).fit()
SFIT = ("make_fig1_axes.py, panel (a) cells of CLINC150, BANKING77 and HWU64 (MASSIVE excluded); OLS on cell means, "
        "descriptive: intervals ignore clustering by encoder and nested K subsets")
put("fig1a_n_cells_open5", len(A), SA)
put("fig1a_n_fit_cells_open5", len(bal), SFIT)
put("fig1a_slope_open5", fit.params.raw_err, SFIT + "; gain points per point of raw error", 2,
    ci95=[round(float(v), 2) for v in fit.conf_int().loc["raw_err"]])
put("fig1a_intercept_open5", fit.params.const, SFIT, 2)
put("fig1a_r_open5", np.corrcoef(bal.raw_err, bal.gain)[0, 1], SFIT + "; Pearson r of gain and raw error", 2)
put("fig1a_r2_open5", fit.rsquared, SFIT, 2)
put("fig1a_logk_given_err_open5", fit2.params.log2K, SFIT + "; coefficient on log2 K in gain ~ raw_err + log2 K "
    "(points per doubling of K at matched raw error)", 2,
    ci95=[round(float(v), 2) for v in fit2.conf_int().loc["log2K"]])
put("fig1a_logk_alone_open5", fit3.params.log2K, SFIT + "; coefficient on log2 K in gain ~ log2 K", 2)
put("fig1a_rawerr_min_open5", bal.raw_err.min(), SA + "; balanced datasets", 1)
put("fig1a_rawerr_max_open5", bal.raw_err.max(), SA + "; balanced datasets", 1)
m = A[A.dataset == "massive_en"]
put("fig1a_massive_resid_mean_open5", (m.gain - fit.predict(sm.add_constant(m[["raw_err"]]))).mean(),
    SFIT + "; mean residual of the MASSIVE cells from the balanced-data fit (points)", 2)
put("fig1a_best_correction_counts_open5", A.drop_duplicates(["dataset", "encoder"]).best.value_counts().to_dict(),
    "results/phase1/analysis/best_gap_by_K.csv, column best (encoder x dataset pairs)")

# ============================================================================ panel (b) data
S = [0.0, 0.5, 1.0, 1.5]
SK = {0.0: "s0", 0.5: "s05", 1.0: "s1", 1.5: "s15"}
E3DS = ["clinc150", "banking77"]
K_OF = {"clinc150": 150, "banking77": 77}
E3KEY = {"centring": "cent", "sinkhorn": "sink", "sinkhorn+oracle": "sinkor"}
SB_E3 = "results/credibility/e3/<dataset>.csv (E3, exploratory; mean over 3 seeds per encoder)"
SB_PR = "results/review_v2/prior/prior.csv, cell E3 (calibrated log-prior control; mean over 3 seeds per encoder)"
per_enc = {}  # (method, dataset) -> DataFrame encoder x s of gains
for d in E3DS:
    t = pd.read_csv(R / "credibility" / "e3" / f"{d}.csv")
    w = t.pivot_table(index=["encoder", "s", "seed"], columns="method", values="accuracy")
    for mth in E3KEY:
        g = ((w[mth] - w["raw"]) * 100).groupby(["encoder", "s"]).mean().unstack("s")
        per_enc[(mth, d)] = g
        for s in S:
            check(g[s].mean(), f"crv_e3_{d}_{E3KEY[mth]}_{SK[s]}_open5")
    # C2 rule check against the per-run column
    for s in S:
        ratio = K_OF[d] / np.sum(np.arange(1, K_OF[d] + 1, dtype=float) ** (-s))
        col = t[t.s == s].top_over_mean
        assert np.allclose(col, ratio, rtol=0, atol=1e-9), (d, s)
    p = pd.read_csv(R / "review_v2" / "prior" / "prior.csv")
    p = p[(p.cell == "E3") & (p.dataset == d)]
    wp = p.pivot_table(index=["encoder", "s", "seed"], columns="method", values="accuracy")
    for mth, key in [("calprior+oracle", "calor"), ("sinkhorn+oracle", "sinkor")]:
        g = ((wp[mth] - wp["raw"]) * 100).groupby(["encoder", "s"]).mean().unstack("s")
        for s in S:
            check(g[s].mean(), f"rv2_prior_{d}_{SK[s]}_{key}_open5")
        if mth == "calprior+oracle":
            per_enc[(mth, d)] = g
    # the two runs share raw accuracies and the true-prior Sinkhorn arm: same numbers from either file
    assert np.allclose(((wp["sinkhorn+oracle"] - wp["raw"]) * 100).groupby(["encoder", "s"]).mean().unstack("s"),
                       per_enc[("sinkhorn+oracle", d)], atol=0.02)

LINES = ["calprior+oracle", "sinkhorn+oracle", "centring", "sinkhorn"]
B = {}
for mth in LINES:
    both = (per_enc[(mth, "clinc150")] + per_enc[(mth, "banking77")]) / 2  # encoder x s, mean of the 2 datasets
    B[mth] = pd.DataFrame({"mean": both.mean(), "lo": both.min(), "hi": both.max()})
    src = SB_PR if mth == "calprior+oracle" else SB_E3
    for s in S:
        put(f"fig1b_{mth.replace('+', '_')}_{SK[s]}_open5", B[mth].loc[s, "mean"],
            src + "; mean of CLINC150 and BANKING77, then over 5 open encoders", 2,
            range_over_encoders=[round(float(B[mth].loc[s, "lo"]), 2), round(float(B[mth].loc[s, "hi"]), 2)],
            per_dataset={d: round(float(per_enc[(mth, d)][s].mean()), 2) for d in E3DS})
# encoders below zero at s = 0.5 and s = 1 (for the caption's "intervals")
for mth in ["sinkhorn", "centring"]:
    for s in [0.5, 1.0]:
        both = (per_enc[(mth, "clinc150")] + per_enc[(mth, "banking77")]) / 2
        put(f"fig1b_{mth}_{SK[s]}_nbelow0_open5", int((both[s] < 0).sum()),
            SB_E3 + "; open encoders (of 5) whose two-dataset mean gain is below zero")

# ---------------------------------------------------------------- C2
SC2 = ("C2 rule (make_fig1_axes.py docstring): Zipf prior busiest share / mean share = K / sum_k k^-s; equals the "
       "top_over_mean column of results/credibility/e3/<dataset>.csv")


def zipf_ratio(s, K):
    return K / np.sum(np.arange(1, K + 1, dtype=float) ** (-s))


def zipf_cv(s, K):
    pi = np.arange(1, K + 1, dtype=float) ** (-s)
    pi /= pi.sum()
    return pi.std() / pi.mean()


for d in E3DS:
    for s in S:
        r = zipf_ratio(s, K_OF[d])
        check(r, f"crv_e3_{d}_top_{SK[s]}_data")
        put(f"c2_ratio_{d}_{SK[s]}_data", r, SC2, 1)


def realised_ratios():
    """Replay the E3 sampler (research_notes/credibility/e3_zipf.py) to get the scored test sets' own ratios."""
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    sys.path.insert(0, str(ROOT))
    from hubharness import data as D
    seed0, nb = 20261203, 2000  # common.SEED and e3_zipf.NB
    out = {}
    for d in E3DS:
        ds = D.load(d)
        K = len(ds.options)
        tl = np.asarray(ds.train_label)
        pools = [np.flatnonzero(tl == j) for j in range(K)]
        n_test = len(ds.test_in_label)
        for s in S:
            vals = []
            for seed in [0, 1, 2]:
                rng = np.random.default_rng([seed0, E3DS.index(d), int(s * 10), seed])
                pi = np.empty(K)
                pi[rng.permutation(K)] = np.arange(1, K + 1, dtype=float) ** (-s)
                pi /= pi.sum()
                bl = rng.choice(K, nb, p=pi)
                _ = [rng.choice(pools[j]) for j in bl]
                el = rng.choice(K, n_test, p=pi)
                c = np.bincount(el, minlength=K)
                vals.append(c.max() / (n_test / K))
            out[(d, s)] = float(np.mean(vals))
    return out


try:
    real = realised_ratios()
    for (d, s), v in real.items():
        put(f"c2_realised_{d}_{SK[s]}_data", v, "replay of the E3 sampler (seed, ranking, bank draws, test draws as in "
            "research_notes/credibility/e3_zipf.py); busiest gold count / mean count of the scored test queries, "
            "mean over 3 seeds; check only, not plotted", 1)
except Exception as exc:  # pragma: no cover
    print("C2 realised-ratio check skipped:", exc)
    put("c2_realised_note", f"skipped: {exc}", "make_fig1_axes.py")

# MASSIVE placement
mas_ratio = float(NV["imb_massive_en_data"])
mas_s = {d: brentq(lambda s, K=K_OF[d]: zipf_ratio(s, K) - mas_ratio, 0.0, 1.5) for d in E3DS}
mas_x = float(np.mean(list(mas_s.values())))
# log-linear interpolation between the plotted grid ratios, as a cross-check of the exact solve
mas_s_lin = {d: 0.5 * np.log(mas_ratio) / np.log(zipf_ratio(0.5, K_OF[d])) for d in E3DS}
put("c2_massive_ratio_data", mas_ratio, "numbers.tex imb_massive_en_data (paper/data_an6_an9.json, training labels "
    "max / mean; test split max / mean over all 60 intents is 4.22 as well)", 2)
for d in E3DS:
    put(f"c2_massive_s_equiv_{d}_data", mas_s[d], SC2 + f"; s at which the Zipf ratio with K = {K_OF[d]} equals "
        "MASSIVE's ratio (exact solve)", 2, loglinear_interpolation=round(float(mas_s_lin[d]), 2))
put("c2_massive_s_equiv_mean_data", mas_x, SC2 + "; marker x position (mean of the two)", 2)
# by dispersion instead of the busiest option (not plotted; reported because it places MASSIVE differently)
mas_cv = float(NV["imbcv_massive_en_data"])
put("c2_massive_cv_data", mas_cv, "numbers.tex imbcv_massive_en_data (test split CV of intent counts)", 2)
for d in E3DS:
    put(f"c2_massive_s_equiv_cv_{d}_data", brentq(lambda s, K=K_OF[d]: zipf_cv(s, K) - mas_cv, 0.0, 1.5),
        "s at which the Zipf prior's CV of shares equals MASSIVE's test CV (alternative placement, not plotted)", 2)
# recompute them from phase-1 rows so the marker is data, not a copied string
kt = rows[(rows.dataset == "massive_en") & (rows.K == 60)].groupby(["encoder", "correction"]).accuracy.mean().unstack()
mas_gain = {c: float(((kt[c] - kt["raw"]) * 100).mean()) for c in ["centring", "sinkhorn"]}
check(mas_gain["centring"], "gap_centring_massive_en_full_open5")
check(mas_gain["sinkhorn"], "gap_sinkhorn_massive_en_full_open5")
for c in ["centring", "sinkhorn"]:
    put(f"fig1b_massive_{c}_open5", mas_gain[c], "results/phase1/rows.csv, MASSIVE K = 60, name_def, mean over 5 "
        "open encoders (= key gap_%s_massive_en_full_open5)" % c, 2)
# controlled curve at MASSIVE's x, for the caption's comparison (linear interpolation of the plotted means)
for c in ["centring", "sinkhorn"]:
    put(f"fig1b_curve_at_massive_{c}_open5", np.interp(mas_x, S, B[c]["mean"].values),
        "linear interpolation of the plotted panel (b) mean at the MASSIVE marker's x", 2)

# ============================================================================ draw
style(7.5)
fig = plt.figure(figsize=(6.5, 3.0))
gs = fig.add_gridspec(1, 2, width_ratios=[0.40, 0.60], left=0.075, right=0.80, bottom=0.235, top=0.915, wspace=0.30)
axa = fig.add_subplot(gs[0])
# panel (b) has a broken y-axis: both parts are linear; the lower part only holds the large losses
gsb = gs[1].subgridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.07)
axt, axl = fig.add_subplot(gsb[0]), fig.add_subplot(gsb[1], sharex=None)
TOP, LOW = (-13.0, 14.5), (-46.0, -14.0)

# ---- (a)
cmap = plt.get_cmap("viridis_r")
C0, C1 = 0.18, 0.95  # part of the colour map used (avoid the pale yellow end on white)
norm = plt.Normalize(3.0, np.log2(150))
kcol = lambda k: cmap(C0 + (C1 - C0) * norm(np.log2(k)))  # noqa: E731
xs = np.linspace(0, A.raw_err.max() * 1.03, 200)
pr = fit.get_prediction(sm.add_constant(pd.DataFrame({"raw_err": xs}))).summary_frame(alpha=0.05)
axa.fill_between(xs, pr.mean_ci_lower, pr.mean_ci_upper, color="#E3E3E3", lw=0, zorder=1)
axa.plot(xs, pr["mean"], color="#8A8A8A", lw=0.9, zorder=2)
axa.axhline(0, color="#555555", lw=0.6, zorder=1)
for is_m, g in A.groupby(A.dataset == "massive_en"):
    col = [kcol(k) for k in g.K]
    if is_m:
        axa.scatter(g.raw_err, g.gain, s=17, facecolor="none", edgecolor=col, lw=0.9, zorder=3)
    else:
        axa.scatter(g.raw_err, g.gain, s=15, color=col, edgecolor="white", lw=0.3, zorder=4)
axa.set_xlim(0, A.raw_err.max() * 1.04)
axa.set_ylim(-2.2, A.gain.max() + 0.9)
axa.set_xlabel("Raw error of the router (points)")
axa.set_ylabel("Gain of the best correction (points)")
axa.set_title("(a) How much: headroom", loc="left", fontweight="bold")
axa.text(0.03, 0.97, "\u25cf balanced (fit)\n\u25cb MASSIVE", transform=axa.transAxes, fontsize=7,
         va="top", ha="left", linespacing=1.35)
cax = axa.inset_axes([0.50, 0.085, 0.46, 0.04])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap), cax=cax, orientation="horizontal")
cax.set_xlim(C0, C1)
cb.set_ticks([C0 + (C1 - C0) * norm(np.log2(k)) for k in [8, 32, 150]])
cb.set_ticklabels(["8", "32", "150"])
cb.ax.tick_params(labelsize=7, length=2, pad=1)
cb.outline.set_linewidth(0.4)
cax.set_title("options K", fontsize=7, pad=2)

# ---- (b)
dodge = {"calprior+oracle": -0.027, "sinkhorn+oracle": -0.009, "centring": 0.009, "sinkhorn": 0.027}
for ax, (y0, y1) in [(axt, TOP), (axl, LOW)]:
    ax.axhspan(0, 100, color=BLUE, alpha=0.05, lw=0, zorder=0)
    ax.axhspan(-100, 0, color=VERM, alpha=0.05, lw=0, zorder=0)
    ax.axhline(0, color="#222222", lw=1.2, zorder=2)
    for mth in LINES:
        b = B[mth]
        xs_ = np.array(S) + dodge[mth]
        ax.vlines(xs_, b.lo, b.hi, color=COLOR[mth], lw=0.9, alpha=0.8, zorder=3)
        ax.plot(xs_, b["mean"], color=COLOR[mth], ls=LINESTYLE[mth], marker=MARKER[mth], ms=3.8, lw=1.5,
                mec="white", mew=0.4, zorder=4)
    ax.set_ylim(y0, y1)
    ax.set_xlim(-0.1, 1.6)
    ax.set_xticks(S)
assert all(B[m_].lo.min() > LOW[0] and B[m_].hi.max() < TOP[1] for m_ in LINES)
assert not any(((B[m_][c] > LOW[1]) & (B[m_][c] < TOP[0])).any() for m_ in LINES for c in ["mean", "lo", "hi"]), \
    "a plotted value falls in the axis break"
axt.spines["bottom"].set_visible(False)
axt.tick_params(axis="x", length=0, labelbottom=False)
axt.set_yticks([-10, -5, 0, 5, 10])
axl.set_yticks([-40, -20])
# break marks: two short parallel strokes on the left spine at each side of the gap
for ax, yy, h in [(axt, 0.0, 3.0), (axl, 1.0, 1.0)]:
    d = 0.012
    for off in (-0.012 * h, 0.012 * h):
        ax.plot([-d, d], [yy + off - 0.012 * h, yy + off + 0.012 * h], transform=ax.transAxes, color="#333333",
                clip_on=False, lw=0.7)
axl.set_xticklabels([f"{s:g}\n{zipf_ratio(s, 150):.1f}\u00d7\n{zipf_ratio(s, 77):.1f}\u00d7" for s in S])
axl.annotate("s\nCLINC150\nBANKING77", xy=(1.62, 0), xycoords=axl.get_xaxis_transform(), xytext=(7, -7.0),
             textcoords="offset points", ha="left", va="top", fontsize=7, color="#555555", annotation_clip=False)
axl.set_xlabel("Traffic skew: Zipf exponent s, and the busiest option's share \u00f7 mean share", labelpad=3)
_p = axt.get_position()
fig.text(_p.x0 - 0.052, (axl.get_position().y0 + _p.y1) / 2, "Gain over raw cosine (points)", rotation=90,
         ha="center", va="center", fontsize=7.5)
axt.set_title("(b) Whether: the traffic prior", loc="left", fontweight="bold")
axt.text(-0.075, TOP[1] - 0.6, "helps", fontsize=7, color=BLUE, va="top", fontweight="bold")
axt.text(-0.075, -0.7, "hurts", fontsize=7, color=VERM, va="top", fontweight="bold")
# direct labels at the right end, spread apart within each part
lab = {"calprior+oracle": "raw + calibrated\nlog prior", "sinkhorn+oracle": METHOD["sinkhorn+oracle"],
       "centring": METHOD["centring"], "sinkhorn": METHOD["sinkhorn"]}
ys = {m_: float(B[m_].loc[1.5, "mean"]) for m_ in LINES}
pos = {}
for m_ in sorted([m_ for m_ in LINES if ys[m_] > TOP[0]], key=lambda m_: ys[m_]):
    y = ys[m_]
    if pos and y < max(pos.values()) + 3.4:
        y = max(pos.values()) + 3.4
    pos[m_] = y
for m_ in LINES:
    ax = axt if ys[m_] > TOP[0] else axl
    ax.annotate(lab[m_], xy=(1.53, ys[m_]), xytext=(1.62, pos.get(m_, ys[m_])), textcoords="data", fontsize=7,
                color=COLOR[m_], va="center", ha="left", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=COLOR[m_], lw=0.5, shrinkA=0, shrinkB=1))
# MASSIVE: observed gains on real traffic, placed at the s whose Zipf ratio equals MASSIVE's ratio (C2)
lo_s, hi_s = min(mas_s.values()), max(mas_s.values())
for c in ["centring", "sinkhorn"]:
    y = mas_gain[c]
    axt.hlines(y, lo_s, hi_s, color=COLOR[c], lw=0.9, zorder=5)
    axt.scatter([mas_x], [y], s=60, marker="*", facecolor="white", edgecolor=COLOR[c], lw=1.1, zorder=6)
axt.annotate(f"MASSIVE, real\ntraffic ({mas_ratio:.1f}\u00d7):\n\u2606 centring, Sinkhorn",
             xy=(mas_x - 0.01, mas_gain["sinkhorn"] - 0.7), xytext=(-0.07, -4.4), fontsize=7, ha="left", va="top",
             color="#333333", arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5, shrinkA=1, shrinkB=2))

save(fig, "fig1_two_axes", tight=False, printed_width_in=6.5)

VALUES["_checks_against_numbers_tex"] = {"value": CHECKS, "source": "paper/latex/numbers.tex (all matched)"}
VALUES["_figure"] = {"value": "fig1_two_axes.pdf", "source": "make_fig1_axes.py",
                     "size_in": [6.5, 2.85], "include_at": "width=\\textwidth"}
(FIGS / "fig1_values.json").write_text(json.dumps(VALUES, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"{len(CHECKS)} numbers.tex keys matched; values in", FIGS / "fig1_values.json")
