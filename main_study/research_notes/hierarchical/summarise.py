"""Turn out/*.csv into out/summary.md (every number in FINDINGS.md comes from here). EXPLORATORY."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
DS = ["clinc150", "banking77"]
CANDIDATES = ["hcis", "hcis_domain", "mp_z", "cis_optbeta", "mix_cis_ot"]


def pct(x):
    return f"{100 * x:.1f}"


def md(df, floatfmt=None):
    """Markdown table without the tabulate dependency (the shared venv has none)."""
    fmt = floatfmt or ".1f"
    df = df.reset_index(drop=True)
    df.columns = [str(c) for c in df.columns]

    def cell(x):
        if isinstance(x, (bool, np.bool_)):
            return "yes" if x else "no"
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else format(x, fmt)
        return str(x)

    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(cell(x) for x in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def main():
    lines = ["# Summary of captured outputs (EXPLORATORY; validation half B; name_def)\n"]
    k = pd.read_csv(OUT / "kmax_rows.csv")
    vs = pd.read_csv(OUT / "kmax_vs_cis.csv")
    dg = pd.read_csv(OUT / "diagnostics.csv")

    # 1. accuracy at K_max
    lines.append("## 1. Accuracy (%) at K_max, half B\n")
    for ds in DS:
        t = k[k.dataset == ds].pivot_table(index="method", columns="encoder", values="accuracy") * 100
        t["mean"] = t.mean(axis=1)
        t = t.sort_values("mean", ascending=False).reset_index()
        lines += [f"### {ds}\n", md(t), ""]

    # 2. secondary metrics at K_max (means over encoders)
    lines.append("## 2. Secondary metrics at K_max (mean over 5 encoders)\n")
    cols = ["busiest_ratio", "top_err_share", "pick_skew"]
    sec = k.groupby(["dataset", "method"])[cols + ["oos_auroc"]].mean().reset_index()
    lines += [md(sec, ".3f"), ""]

    # 3. paired comparison vs cIS and the pre-declared rule
    lines.append("## 3. Paired comparison with cIS at K_max (accuracy points; bootstrap 95% CI; exact McNemar)\n")
    v = vs.copy()
    for c in ["diff_vs_cis", "lo", "hi"]:
        v[c] = v[c] * 100
    lines += [md(v[["dataset", "encoder", "method", "diff_vs_cis", "lo", "hi", "mcnemar_p", "n_won", "n_lost"]]
                 .sort_values(["method", "dataset", "encoder"]), ".3g"), ""]

    lines.append("## 4. Pre-declared follow-up rule (DESIGN.md section 3)\n")
    rule = []
    for m in sorted(v.method.unique()):
        r = {"method": m}
        ok_ds = []
        for ds in DS:
            s = v[(v.method == m) & (v.dataset == ds)]
            if s.empty:
                r[f"{ds}_mean"] = np.nan
                continue
            a = s.diff_vs_cis.mean() >= 0.5
            b = (s.diff_vs_cis >= 0).sum() >= 4
            c = s.diff_vs_cis.min() >= -0.5
            r[f"{ds}_mean"] = s.diff_vs_cis.mean()
            r[f"{ds}_wins"] = int((s.diff_vs_cis >= 0).sum())
            r[f"{ds}_worst"] = s.diff_vs_cis.min()
            ok_ds.append(a and b and c)
        km = k.groupby(["dataset", "method"])[["busiest_ratio", "oos_auroc"]].mean()
        d_ok = all(km.loc[(ds, m), "busiest_ratio"] <= km.loc[(ds, "cis"), "busiest_ratio"] + 0.1
                   for ds in DS if (ds, m) in km.index)
        if ("clinc150", m) in km.index:
            d_ok = d_ok and km.loc[("clinc150", m), "oos_auroc"] >= km.loc[("clinc150", "cis"), "oos_auroc"] - 0.01
        r["a-c both datasets"] = len(ok_ds) == 2 and all(ok_ds)
        r["a-c one dataset"] = sum(ok_ds)
        r["d (hubness/OOS)"] = d_ok
        rule.append(r)
    lines += [md(pd.DataFrame(rule), ".2f"), ""]

    # 5. diagnostics
    lines.append("## 5. Diagnostics (cIS at K_max, half B)\n")
    d = dg.copy()
    for c in d.columns:
        if c.endswith("_acc") or c.startswith("err_"):
            d[c] = d[c] * 100
    d["ceiling_gain"] = d.bias_ceiling_acc - d.cis_acc
    lines += [md(d, ".1f"), ""]
    lines.append("Raw vs cIS residual hubness (busiest_ratio, mean over encoders):\n")
    rr = k[k.method.isin(["raw", "cis", "hcis", "sinkhorn"])].groupby(["dataset", "method"])[
        ["busiest_ratio", "top_err_share", "even_share"]].mean().reset_index()
    lines += [md(rr, ".3f"), ""]

    # 6. K subsets
    f = OUT / "ksub_rows.csv"
    if f.exists():
        s = pd.read_csv(f)
        lines.append("## 6. Gain over cIS by K (accuracy points; mean over the first 10 frozen subsets x 5 encoders; K_max from section 1)\n")
        acc = s.groupby(["dataset", "K", "method", "encoder"]).accuracy.mean().reset_index()
        kk = k[["dataset", "method", "encoder", "accuracy", "K"]]
        acc = pd.concat([acc, kk], ignore_index=True)
        base = acc[acc.method == "cis"].set_index(["dataset", "K", "encoder"]).accuracy
        acc["gain"] = (acc.accuracy - base.reindex(pd.MultiIndex.from_frame(acc[["dataset", "K", "encoder"]])).values) * 100
        g = acc[acc.method != "cis"].groupby(["dataset", "method", "K"]).gain.mean().unstack("K").reset_index()
        lines += [md(g, ".2f"), ""]
        enc_pos = acc[acc.method.isin(CANDIDATES)].groupby(["dataset", "method", "K"]).gain.apply(
            lambda x: int((x >= 0).sum())).unstack("K").reset_index()
        lines += ["Encoders (of 5) with gain >= 0:\n", md(enc_pos, ".0f"), ""]
    # 7. Sinkhorn: transductive batch vs bank-only; balanced vs Zipf-imbalanced decided traffic
    f = OUT / "sink_rows.csv"
    if f.exists():
        s = pd.read_csv(f)
        a = s.groupby(["dataset", "mix", "method", "encoder"]).accuracy.mean().reset_index()
        base = a[a.method == "cis"].set_index(["dataset", "mix", "encoder"]).accuracy
        a["d"] = (a.accuracy - base.reindex(pd.MultiIndex.from_frame(a[["dataset", "mix", "encoder"]])).values) * 100
        t = a.groupby(["dataset", "mix", "method"]).agg(
            acc=("accuracy", lambda x: 100 * x.mean()), gain_vs_cis=("d", "mean"),
            enc_ge_cis=("d", lambda x: int((x >= 0).sum())), worst=("d", "min")).reset_index()
        n = s.groupby(["dataset", "mix"]).n_in.mean().reset_index()
        lines += ["## 7. Sinkhorn check: batch vs bank-only, balanced vs Zipf(1) traffic (half B, K_max; zipf1 = mean of 5 seeds)\n",
                  md(t, ".2f"), "", "Mean in-scope queries per evaluation:\n", md(n, ".0f"), ""]
        o = s.groupby(["dataset", "mix", "method"])[["busiest_ratio", "oos_auroc"]].mean().reset_index()
        lines += [md(o, ".3f"), ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
