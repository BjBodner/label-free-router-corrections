"""POST HOC (exploratory): does headroom or over-picking predict the gain of bank-based corrections for decision APIs?

Pools the dev-split results of the C:\\repos\\hub-options autoresearch harness, with no new API calls:
- Arm B dev on CLINC150, BANKING77, HWU64 and MASSIVE-en (results/decision/arm_b_all_methods.csv, 42 pairs)
- the unsaturated-dataset pilot (results/unsat_pilot/corrections.csv and screen.csv, 6 datasets x 3 APIs = 18 pairs)

Outcomes:
- bank_knn = (kNN smoothing + prior) - (raw + prior), i.e. the part of the gain that needs the unlabelled bank
- csls = CSLS (k = 10) vs raw
Predictors: raw accuracy and the busiest option's picks / its true count (max_pick_over_true).
Caveats: the unsaturated pilot's 600 queries are the exploratory pass (selection on these queries), and datasets
differ in K, domain and skew. This analysis was chosen after the results were seen.

    python research_notes/api_unsat/cross_pair.py   -> research_notes/api_unsat/cross_pair.csv, cross_pair_summary.json
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

HO = Path(r"C:\repos\hub-options")
HERE = Path(__file__).resolve().parent
OUTCOMES = ["csls", "bank_knn"]


def main():
    a = pd.read_csv(HO / "results/decision/arm_b_all_methods.csv")
    u = pd.read_csv(HO / "results/unsat_pilot/corrections.csv")
    s = pd.read_csv(HO / "results/unsat_pilot/screen.csv")
    ga = a.pivot_table(index=["dataset", "model"], columns="method", values="gain")
    ga["bank_knn"] = ga["knn_smooth+prior"] - ga["raw+prior"]
    A = a[a.method == "raw"].set_index(["dataset", "model"])[["acc", "max_pick_over_true"]].join(ga[OUTCOMES])
    A["source"] = "armB_dev"
    gu = u.pivot_table(index=["dataset", "model"], columns="method", values="gain")
    gu["bank_knn"] = gu["knn_smooth+prior"] - gu["raw+prior"]
    U = pd.concat([u.groupby(["dataset", "model"]).acc_raw.first().rename("acc"),
                   s.drop_duplicates(["dataset", "model"]).set_index(["dataset", "model"]).max_pick_over_true],
                  axis=1).join(gu[OUTCOMES])
    U["source"] = "unsat_pilot"
    D = pd.concat([A, U]).dropna(subset=["acc"])
    D["closed_api"] = ~D.index.get_level_values("model").str.contains("kev|openjev", case=False)
    D.to_csv(HERE / "cross_pair.csv")
    out = {}
    for scope, X in [("all", D), ("closed_api", D[D.closed_api])]:
        for y in OUTCOMES:
            r_acc = spearmanr(X.acc, X[y], nan_policy="omit")
            r_pick = spearmanr(X.max_pick_over_true, X[y], nan_policy="omit")
            out[f"{scope}:{y}"] = dict(n=int(X[y].notna().sum()),
                                       rho_raw_acc=round(float(r_acc.statistic), 3), p_raw_acc=float(r_acc.pvalue),
                                       rho_max_pick=round(float(r_pick.statistic), 3), p_max_pick=float(r_pick.pvalue))
    X = D[D.closed_api].copy()
    X["acc_bin"] = pd.cut(X.acc, [0, .75, .85, .95, 1.01]).astype(str)
    out["closed_api_mean_pts_by_acc_bin"] = {
        f"{src}|{b}": {"n": int(len(g)), **{y: round(float(g[y].mean()) * 100, 2) for y in OUTCOMES}}
        for (src, b), g in X.groupby(["source", "acc_bin"])}
    (HERE / "cross_pair_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
