"""EXPLORATORY D5 runner (research_notes/reject_option/DESIGN.md).

Variants:
  clinc_real          CLINC150, all 150 options, real OOS (val OOS in rehearsal, test OOS in test)
  <dataset>_holdout   20% of intents held out (holdout.json); their queries are the OOS set

    python scripts/reject_run.py run <rehearsal|test> <variant> <encoder>
    python scripts/reject_run.py extra <rehearsal|test> <variant> <encoder>   # M6 and M3p (added after validation)
    python scripts/reject_run.py summary <rehearsal|test>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hubharness import corrections as C                  # noqa: E402
from hubharness import corrections_ext as X              # noqa: E402
from hubharness import data as D                         # noqa: E402
from hubharness import reject_ext as R                   # noqa: E402
from hubharness.encoders import embed                    # noqa: E402
from hubharness.options import option_texts              # noqa: E402
from hubharness.run import bank_indices                  # noqa: E402
from hubharness.splits import query_sets                 # noqa: E402

RO = ROOT / "research_notes" / "reject_option"
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
VARIANTS = ["clinc_real", "clinc150_holdout", "banking77_holdout", "hwu64_holdout", "massive_en_holdout"]
BASES = ["raw", "centring", "centring_inverted_softmax", "sinkhorn", "x_knn_smooth", "x_proto_refine"]
POOL_NS = [50, 100, 200]
POOL_SEED = 20261203
COVERAGE = 0.95


def _pool_texts(variant, src, n):
    rng = np.random.default_rng(POOL_SEED)
    if src == "real":
        ds = D.load("clinc150")
        t = [x for x, l in zip(ds.train_text, ds.train_label) if l < 0]
        return [t[i] for i in rng.permutation(len(t))[:n]]
    g = json.loads((RO / "pools" / f"pool_{'clinc150_full' if variant == 'clinc_real' else variant}.json").read_text(encoding="utf-8"))
    far = [g["far"][i] for i in rng.permutation(len(g["far"]))]
    near = [g["near"][i] for i in rng.permutation(len(g["near"]))]
    return far[: n // 2] + near[: n // 2]


def cell(mode, variant, enc):
    sel = json.loads((ROOT / "results" / "ext" / "selection.json").read_text())["chosen"]
    X.register({"knn_smooth": sel["knn_smooth"], "proto_refine": sel["proto_refine"]})
    ds_name = "clinc150" if variant == "clinc_real" else variant[: -len("_holdout")]
    ds = D.load(ds_name)
    O_all = embed(enc, option_texts(ds_name, ds.options, "name_def"), "option", f"{ds_name}_opt_name_def")
    B = embed(enc, [ds.train_text[i] for i in bank_indices(len(ds.train_text), 5000, 0)], "query",
              f"{ds_name}_bank5000s0")
    qs = query_sets(enc, ds_name, ds, mode)
    (Qf, yf), (Qe, ye) = qs["fit"], qs["eval"]
    if variant == "clinc_real":
        keep = np.arange(len(ds.options))
        Qin, gin, Qoos, Qfit = Qe, ye, qs["oos"], Qf
    else:
        ho = json.loads((RO / "holdout.json").read_text())[ds_name]
        keep = np.array([ds.options.index(o) for o in ho["retained"]])
        pos = {k: i for i, k in enumerate(keep)}
        m_in = np.isin(ye, keep)
        Qin, gin, Qoos = Qe[m_in], np.array([pos[g] for g in ye[m_in]]), Qe[~m_in]
        Qfit = Qf[np.isin(yf, keep)]
    O = O_all[keep]
    r_text = embed(enc, [R.REJECT_TEXT], "option", "reject_text")[0]
    pools = {}
    for src in (["gen", "real"] if variant == "clinc_real" else ["gen"]):
        for n in POOL_NS:
            t = _pool_texts(variant, src, n)
            tag = f"rejpool_{'clinc150_full' if variant == 'clinc_real' else variant}_{src}{n}"
            pools[(src, n)] = embed(enc, t, "query", tag)
    Qb = np.vstack([Qin, Qoos])
    n_in = len(Qin)
    y_auc = np.r_[np.ones(n_in), np.zeros(len(Qoos))]
    # base-independent OOS confidences
    cis = lambda Q: C.centring_inverted_softmax(Q, O, B).max(1)
    c4_e, c4_f, c4_b = cis(Qb), cis(Qfit), cis(B)
    s3 = {p: (R.knn_pool_score(Qb, P, B), R.knn_pool_score(Qfit, P, B), R.knn_pool_score(B, P, B, exclude_self=True))
          for p, P in pools.items()}
    z = lambda x, ref: (x - ref.mean()) / max(ref.std(), 1e-12)
    rows = []

    def record(base, mech, src, n, pred, conf, conf_fit):
        K = O.shape[0]
        ok_in = pred[:n_in] == gin
        tau = np.quantile(conf_fit, 1 - COVERAGE)
        acc_in_e, acc_oos_e = conf[:n_in] >= tau, conf[n_in:] < tau
        rows.append(dict(
            mode=mode, variant=variant, dataset=ds_name, encoder=enc, base=base, mech=mech, pool_src=src, pool_n=n,
            K=K, n_in=n_in, n_oos=len(Qoos), acc_in=float(ok_in.mean()), oos_auroc=float(roc_auc_score(y_auc, conf)),
            op_in_coverage=float(acc_in_e.mean()), op_oos_recall=float(acc_oos_e.mean()),
            op_acc_in=float((acc_in_e & ok_in).mean()),
            op_joint_acc=float(((acc_in_e & ok_in).sum() + acc_oos_e.sum()) / len(Qb)),
            disc_oos_recall=float((pred[n_in:] == K).mean()) if mech in ("M1", "M2") else np.nan,
            disc_false_reject=float((pred[:n_in] == K).mean()) if mech in ("M1", "M2") else np.nan))

    for base in BASES:
        f = C.CORRECTIONS[base]
        se, sf = f(Qb, O, B), f(Qfit, O, B)
        pred = se.argmax(1)
        record(base, "M0", "-", 0, pred, se.max(1), sf.max(1))
        record(base, "M4", "-", 0, pred, c4_e, c4_f)
        pe, ce = R.m1(f, Qb, O, B, r_text=r_text)
        record(base, "M1", "-", 0, pe, ce, R.m1(f, Qfit, O, B, r_text=r_text)[1])
        for (src, n), P in pools.items():
            pe, ce = R.m2(f, Qb, O, B, r_text=r_text, pool=P)
            record(base, "M2", src, n, pe, ce, R.m2(f, Qfit, O, B, r_text=r_text, pool=P)[1])
            e, fi, b = s3[(src, n)]
            record(base, "M3", src, n, pred, -e, -fi)
            record(base, "M5", src, n, pred, z(c4_e, c4_b) - z(e, b), z(c4_f, c4_b) - z(fi, b))
        print(f"[{mode} {variant} {enc} {base}] done", flush=True)
    return pd.DataFrame(rows)


def run(mode, variant, enc):
    out = ROOT / "results" / f"reject_{mode}" / "parts" / f"{variant}__{enc}.csv"
    if out.exists():
        print(f"{variant} {enc}: done earlier", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    cell(mode, variant, enc).to_csv(out, index=False)


def extra(mode, variant, enc):
    """Rows added after validation (TEST_ADDENDUM.md): M6 = z(cIS conf) + z(bank density), pool-free; and
    M3p = pool term of M3 alone (top-10 cosine to the OOS pool, no bank term). Same setup as cell()."""
    out = ROOT / "results" / f"reject_{mode}" / "parts_extra" / f"{variant}__{enc}.csv"
    if out.exists():
        print(f"{variant} {enc}: extra done earlier", flush=True)
        return
    ds_name = "clinc150" if variant == "clinc_real" else variant[: -len("_holdout")]
    ds = D.load(ds_name)
    O_all = embed(enc, option_texts(ds_name, ds.options, "name_def"), "option", f"{ds_name}_opt_name_def")
    B = embed(enc, [ds.train_text[i] for i in bank_indices(len(ds.train_text), 5000, 0)], "query",
              f"{ds_name}_bank5000s0")
    qs = query_sets(enc, ds_name, ds, mode)
    (Qf, yf), (Qe, ye) = qs["fit"], qs["eval"]
    if variant == "clinc_real":
        keep = np.arange(len(ds.options))
        Qin, gin, Qoos, Qfit = Qe, ye, qs["oos"], Qf
    else:
        ho = json.loads((RO / "holdout.json").read_text())[ds_name]
        keep = np.array([ds.options.index(o) for o in ho["retained"]])
        pos = {k: i for i, k in enumerate(keep)}
        m_in = np.isin(ye, keep)
        Qin, gin, Qoos = Qe[m_in], np.array([pos[g] for g in ye[m_in]]), Qe[~m_in]
        Qfit = Qf[np.isin(yf, keep)]
    O = O_all[keep]
    Qb = np.vstack([Qin, Qoos])
    n_in = len(Qin)
    y_auc = np.r_[np.ones(n_in), np.zeros(len(Qoos))]
    z = lambda x, ref: (x - ref.mean()) / max(ref.std(), 1e-12)
    cis = lambda Q: C.centring_inverted_softmax(Q, O, B).max(1)
    c4_e, c4_f, c4_b = cis(Qb), cis(Qfit), cis(B)
    d_e, d_f, d_b = R.bank_density(Qb, B), R.bank_density(Qfit, B), R.bank_density(B, B, exclude_self=True)
    c6_e, c6_f = z(c4_e, c4_b) + z(d_e, d_b), z(c4_f, c4_b) + z(d_f, d_b)
    pools = {}
    for src in (["gen", "real"] if variant == "clinc_real" else ["gen"]):
        for n in POOL_NS:
            tag = f"rejpool_{'clinc150_full' if variant == 'clinc_real' else variant}_{src}{n}"
            pools[(src, n)] = embed(enc, _pool_texts(variant, src, n), "query", tag)
    rows = []

    def record(base, mech, src, n, pred, conf, conf_fit):
        ok_in = pred[:n_in] == gin
        tau = np.quantile(conf_fit, 1 - COVERAGE)
        acc_in_e, acc_oos_e = conf[:n_in] >= tau, conf[n_in:] < tau
        rows.append(dict(
            mode=mode, variant=variant, dataset=ds_name, encoder=enc, base=base, mech=mech, pool_src=src, pool_n=n,
            K=O.shape[0], n_in=n_in, n_oos=len(Qoos), acc_in=float(ok_in.mean()),
            oos_auroc=float(roc_auc_score(y_auc, conf)),
            op_in_coverage=float(acc_in_e.mean()), op_oos_recall=float(acc_oos_e.mean()),
            op_acc_in=float((acc_in_e & ok_in).mean()),
            op_joint_acc=float(((acc_in_e & ok_in).sum() + acc_oos_e.sum()) / len(Qb)),
            disc_oos_recall=np.nan, disc_false_reject=np.nan))

    for base in BASES:
        pred = C.CORRECTIONS[base](Qb, O, B).argmax(1)
        record(base, "M6", "-", 0, pred, c6_e, c6_f)
        for (src, n), P in pools.items():
            record(base, "M3p", src, n, pred, -R._topk_mean(Qb @ P.T, R.KNN_K), -R._topk_mean(Qfit @ P.T, R.KNN_K))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[{mode} {variant} {enc}] extra done", flush=True)


def summary(mode):
    d = ROOT / "results" / f"reject_{mode}"
    df = pd.concat([pd.read_csv(p) for p in sorted((d / "parts").glob("*.csv")) + sorted((d / "parts_extra").glob("*.csv"))])
    df.to_csv(d / "rows.csv", index=False)
    o = df[df.encoder.isin(OPEN)]
    key = ["variant", "base", "mech", "pool_src", "pool_n"]
    s = o.groupby(key)[["acc_in", "oos_auroc", "op_oos_recall", "op_acc_in", "op_joint_acc", "disc_oos_recall",
                        "disc_false_reject"]].mean().reset_index()
    s.to_csv(d / "summary.csv", index=False)
    print(s[(s.pool_n.isin([0, 100]))].round(4).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "extra":
        if "x_knn_smooth" not in C.CORRECTIONS:
            sel = json.loads((ROOT / "results" / "ext" / "selection.json").read_text())["chosen"]
            X.register({"knn_smooth": sel["knn_smooth"], "proto_refine": sel["proto_refine"]})
        extra(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        summary(sys.argv[2])
