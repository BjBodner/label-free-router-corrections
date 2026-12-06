"""Do the two Web of Science results generalise to more decision models? (docs/wos_more_models_prereg.md; dev only)

Same contrasts, settings, bank and prior as the confirmatory test (scripts/wos_test_confirm.py, imported unchanged):
C1 kNN smoothing + prior vs raw + prior, C2 CSLS (k = 10) vs raw. Here on dev queries 0-1199 of the seeded
permutation for four OpenRouter decision models that played no part in choosing the contrasts. Pooled over the four
new models (primary) and per model; the descriptive table adds the original three APIs for comparison.

    python scripts/wos_more_models.py -> results/wos_more_models/{pooled,per_model}.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import metrics as M, stats  # noqa: E402

spec = importlib.util.spec_from_file_location("wtc", ROOT / "scripts" / "wos_test_confirm.py")
WTC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WTC)

NEW = ["or-ms-decision-1", "or-d1-ultra", "or-drex-v2", "or-clef-flash"]
OLD = ["jev-1.14", "openai-decisions", "gemini-decision-1"]
OUT = ROOT / "results" / "wos_more_models"


def run(models, start, stop):
    WTC.MODELS = models                      # correctness() reads the module-level list
    return WTC.correctness("dev", start, stop)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = run(NEW, 0, 1200)
    rows, pv = [], {}
    for cid, base, meth in WTC.CONTRASTS:
        x = np.concatenate([R[m][base] for m in NEW]).astype(float)
        y = np.concatenate([R[m][meth] for m in NEW]).astype(float)
        bs = stats.paired_bootstrap(lambda v: v.mean(), x, y)
        mc = stats.mcnemar(x.astype(bool), y.astype(bool))
        rows.append({"id": cid, "baseline": base, "method": meth, "n_pairs": len(x), "diff": bs["diff"],
                     "lo": bs["lo"], "hi": bs["hi"], "p_mcnemar": mc["p"]})
        pv[cid] = mc["p"]
    adj = stats.holm(pv)
    for r in rows:
        r["p_holm"] = adj[r["id"]]
        r["supported"] = bool(r["lo"] > 0 and r["p_holm"] < 0.05)
    pd.DataFrame(rows).to_csv(OUT / "pooled.csv", index=False)

    # per model, new on dev 0-1199 and the original three on the same queries (descriptive)
    R_old = run(OLD, 0, 1200)
    per = []
    for m, Rm in [*((m, R[m]) for m in NEW), *((m, R_old[m]) for m in OLD)]:
        L = WTC._load("analyze_decision").load_part(m, "dev", "wos")
        r = {"model": m, "group": "new" if m in NEW else "original", "n": Rm["n"], "refused": Rm["refused"],
             "acc_raw": Rm["raw"].mean()}
        for cid, base, meth in WTC.CONTRASTS:
            d = stats.paired_bootstrap(lambda v: v.mean(), Rm[base].astype(float), Rm[meth].astype(float))
            r.update({f"{cid}_diff": d["diff"], f"{cid}_lo": d["lo"], f"{cid}_hi": d["hi"]})
        per.append(r)
    pm = pd.DataFrame(per)
    # hub skew per model on the same queries: busiest option's picks / its true count
    ds = WTC.data.load("wos")
    want = WTC.query_ids("dev", len(ds.parts["dev"].texts), 0, 1200)
    AD = WTC._load("analyze_decision")
    skew = []
    for m in pm.model:
        L = AD.load_part(m, "dev", "wos")
        sel = np.isin(L["idx"], want)
        z, g = L["z"][sel], ds.parts["dev"].labels[L["idx"][sel]].astype(int)
        ok = np.isfinite(z).all(1)
        skew.append(M.hub_metrics(z[ok].argmax(1), g[ok], z.shape[1])["max_pick_over_true"])
    pm["max_pick_over_true"] = skew
    pm.to_csv(OUT / "per_model.csv", index=False)

    for r in rows:
        print(f"POOLED NEW {r['id']} {r['method']} vs {r['baseline']}: {100 * r['diff']:+.2f} [{100 * r['lo']:+.2f}, "
              f"{100 * r['hi']:+.2f}] n={r['n_pairs']} p_holm={r['p_holm']:.2g} -> "
              f"{'SUPPORTED' if r['supported'] else 'not supported'}")
    pd.set_option("display.width", 200)
    show = pm.copy()
    for c in [c for c in show if c.endswith(("_diff", "_lo", "_hi")) or c == "acc_raw"]:
        show[c] = (100 * show[c]).round(1)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
