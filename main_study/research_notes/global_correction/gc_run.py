"""EXPLORATORY global-correction study (NOT part of the frozen pre-registration, tag prereg-v1).

Question: can the hubness corrections be fitted once per encoder ("globally") instead of on a
per-use-case bank of past queries?

Validation data only: every score comes from the rehearsal split (hubharness/splits.py,
mode="rehearsal": eval = a seeded half of the in-scope validation queries, OOS = validation OOS).
Test data are never loaded. No paid API calls: open encoders only, cached embeddings only
(the GEN corpus is embedded locally by embed_generic.py).

Banks (all unlabelled, 5,000 queries, L2-normalised):
  IN    the study's own per-dataset bank (5,000 training utterances, seed 0) -- the reference
  LODO  leave-one-dataset-out: 1,667 utterances from each of the OTHER three datasets' 5,000 banks
        (a "same genre, other use cases" bank)
  GEN   2,000 generic queries (BoolQ questions + non-toxic LMSYS toxic-chat prompts); no intent data

Parts (python gc_run.py <part> [...]):
  diag     anisotropy / transfer diagnostics per encoder x dataset
  main     K_max, three option texts: every correction with IN / LODO / GEN banks, the zero-traffic
           variants and the centring+IS swap decomposition; per-query correctness saved
  k32      the same at K = 32 (30 pre-registered subsets), name_def only
  arrival  "traffic as it arrives": in-domain pools of n = 100..3000 alone vs mixed with GEN
  online   EMA corrections (hubharness.online) warm-started from GEN vs IN on a stationary stream
Outputs: research_notes/global_correction/out/*.csv
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from hubharness import corrections as C  # noqa: E402
from hubharness import data as D  # noqa: E402
from hubharness import online as ON  # noqa: E402
import hubharness.encoders as _E  # noqa: E402
from hubharness.encoders import embed  # noqa: E402


def _no_embed(spec):
    raise RuntimeError(f"cache miss for {spec.name}: this study only reads cached embeddings")


_E._load = _no_embed   # never compute (or write) embeddings into the study cache from here
from hubharness.options import option_texts  # noqa: E402
from hubharness.run import bank_indices, evaluate_subset, train_pool  # noqa: E402
from hubharness.splits import query_sets  # noqa: E402
from hubharness.subsets import load_subsets  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
GC_CACHE = Path.home() / ".cache" / "hubness_global_correction"
OPEN = ["bge-small", "bge-large", "e5-large", "gte-large", "modernbert"]
if os.environ.get("GC_ENCODERS"):
    OPEN = os.environ["GC_ENCODERS"].split(",")
TAG = os.environ.get("GC_TAG", "")          # output file suffix, e.g. "_gen" for the GEN pass
NO_GEN = os.environ.get("GC_NO_GEN") == "1"  # LODO-only pass
DATASETS = list(D.DATASETS)
CONDS = ["name", "name_def", "name_long"]
STD = ["centring", "whitening", "option_prior", "csls", "inverted_softmax", "sinkhorn",
       "centring_inverted_softmax"]
SEED = 0

_norm = C._norm


# ------------------------------------------------------------------ data
_DS, _POOL = {}, {}


def ds(name):
    if name not in _DS:
        _DS[name] = D.load(name)
    return _DS[name]


def pool(enc, name):
    """The dataset's cached 5,000-utterance bank (a uniform sample of its training pool).
    The full training pool is not cached for every encoder, so pools are never used here."""
    return in_bank(enc, name)


def in_bank(enc, name):
    d = ds(name)
    b = bank_indices(len(d.train_text), 5000, 0)
    return embed(enc, [d.train_text[i] for i in b], "query", f"{name}_bank5000s0")


def lodo_bank(enc, name, per=1667):
    rng = np.random.default_rng(SEED)
    parts = []
    for o in DATASETS:
        if o == name:
            continue
        P = pool(enc, o)
        parts.append(P[rng.choice(len(P), per, replace=False)])
    return np.vstack(parts).astype(np.float32)


def _gc(enc, tag):
    f = sorted((GC_CACHE / enc).glob(f"{tag}__query__*.npy"))
    if not f:
        raise FileNotFoundError(f"run embed_generic.py first ({enc}, {tag})")
    return np.load(f[0])


def gen_bank(enc):
    return _gc(enc, "generic2000")


def cf_bank(enc):
    return _gc(enc, "contentfree")


def has_gen(enc):
    if NO_GEN:
        return False
    return bool(sorted((GC_CACHE / enc).glob("contentfree__query__*.npy")))


def options(enc, name, cond):
    d = ds(name)
    return embed(enc, option_texts(name, d.options, cond), "option", f"{name}_opt_{cond}")


# ------------------------------------------------------------------ extra (exploratory) corrections
def optc_both(Q, O, bank):
    """Option-set only: centre queries AND options on the option-set mean. Zero traffic."""
    mu = O.mean(0, keepdims=True)
    return _norm(Q - mu) @ _norm(O - mu).T


def csls_opt(Q, O, bank, k=C.CSLS_K):
    """CSLS with the option set as its own reference: r(o) = mean top-k cosine to the OTHER
    options. Zero traffic."""
    S = Q @ O.T
    G = O @ O.T
    np.fill_diagonal(G, -np.inf)
    kk = min(k, len(O) - 1)
    r_o = (-np.sort(-G, axis=1)[:, :kk]).mean(1)[None, :]
    kq = min(k, S.shape[1])
    r_q = (-np.sort(-S, axis=1)[:, :kq]).mean(1, keepdims=True)
    return 2 * S - r_q - r_o


def sinkhorn_batch(Q, O, bank):
    """Sinkhorn over the decided batch only (no bank). Transductive: uses the deploy-time
    traffic itself, so it is not zero-traffic; reported separately."""
    S = Q @ O.T
    return C.sinkhorn_from_scores(S, S[:0], beta=C.SINKHORN_C / max(S.std(), 1e-6))


def whiten_mix(Q, O, bank, eps=C.WHITEN_EPS):
    """Whitening matrix and query mean from `bank`; options centred on their OWN set mean."""
    mu, w, V = C._bank_eig(bank)
    w = w + eps * w.mean()
    W = (V / np.sqrt(w)) @ V.T
    return _norm((Q - mu) @ W) @ _norm((O - O.mean(0, keepdims=True)) @ W).T


def cis_mix(Q, O, bank_mu, bank_L, c=C.CIS_C):
    """Centring + inverted softmax with the query mean from bank_mu and the column normaliser
    (and sigma for beta) from bank_L (centred with the same mean)."""
    mu = bank_mu.mean(0, keepdims=True)
    Oc = _norm(O - O.mean(0, keepdims=True))
    Qc, Bc = _norm(Q - mu), _norm(bank_L - mu)
    return C.inverted_softmax_from_scores(Qc @ Oc.T, Bc @ Oc.T, c)


def variants(banks: dict, cf):
    """name -> (corr_fn, bank). banks: dict(IN=, LODO=, GEN=)."""
    V = {"raw": (C.raw, banks["IN"])}
    for b, B in banks.items():
        for c in STD:
            V[f"{c}[{b}]"] = (C.CORRECTIONS[c], B)
        V[f"whiten_optc[{b}]"] = (whiten_mix, B)
    V["optc_both[0]"] = (optc_both, banks["IN"])
    V["csls_opt[0]"] = (csls_opt, banks["IN"])
    if cf is not None:
        V["cf_prior[0]"] = (C.option_prior, cf)
    V["sinkhorn_batch[T]"] = (sinkhorn_batch, banks["IN"])
    for a in banks:
        for b in banks:
            if a != b:
                V[f"cis_mu{a}_L{b}"] = ((lambda A, Bb: (lambda Q, O, _: cis_mix(Q, O, A, Bb)))(banks[a], banks[b]),
                                        banks["IN"])
    return V


# ------------------------------------------------------------------ parts
def part_diag():
    from scipy.special import logsumexp
    from scipy.stats import spearmanr
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    def pcs(X, k=10):
        Xc = X - X.mean(0)
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        return s ** 2 / (s ** 2).sum(), Vt[:k]

    rows, prow = [], []
    for enc in OPEN:
        for name in DATASETS:
            B = in_bank(enc, name)
            O = options(enc, name, "name_def")
            Oc = _norm(O - O.mean(0, keepdims=True))
            glob = {"LODO": lodo_bank(enc, name)}
            if has_gen(enc):
                glob["GEN"] = gen_bank(enc)
            mi, mo = B.mean(0), O.mean(0)
            ev_i, Vi = pcs(B)
            row = dict(encoder=enc, dataset=name, d=B.shape[1],
                       norm_mu_in=float(np.linalg.norm(mi)), norm_mu_opt=float(np.linalg.norm(mo)),
                       cos_mu_in_opt=cos(mi, mo),
                       pc1_var_in=float(ev_i[0]), pc10_var_in=float(ev_i[:10].sum()),
                       lam1_over_mean_in=float(ev_i[0] * len(ev_i)),
                       mean_pair_cos_in=float(((B[:2000] @ B[:2000].T).sum() - 2000) / (2000 * 1999)),
                       # spread across options of the in-domain offsets (centring: mu.o~_j; prior: mu.o_j)
                       sd_offset_centred_in=float((Oc @ mi).std()), sd_offset_raw_in=float((O @ mi).std()))
            st = {}
            for nm, X in [("IN", B)] + list(glob.items()):
                S = X @ O.T
                beta = C.scale_free_beta(S, C.IS_C)
                st[nm] = dict(prior=S.mean(0), isL=logsumexp(beta * S, 0) - np.log(len(S)),
                              csls=(-np.sort(-S, 0)[:10]).mean(0), sigma=S.std(),
                              share=np.bincount(S.argmax(1), minlength=len(O)) / len(S))
            for g, G in glob.items():
                mg = G.mean(0)
                ev_g, Vg = pcs(G)
                row.update({
                    f"norm_mu_{g}": float(np.linalg.norm(mg)),
                    f"cos_mu_in_{g}": cos(mi, mg),
                    f"resid_in_minus_{g}": float(np.linalg.norm(mi - mg) / np.linalg.norm(mi)),
                    f"pc1_var_{g}": float(ev_g[0]),
                    # mean squared cosine of the principal angles between top-10 PC subspaces (1 = same)
                    f"pc10_overlap_in_{g}": float((np.linalg.svd(Vi @ Vg.T, compute_uv=False) ** 2).mean()),
                    # P5: share of the in-domain offset spread NOT explained by the global mean
                    f"offset_err_centred_{g}": float((Oc @ (mi - mg)).std() / (Oc @ mi).std()),
                    f"offset_err_raw_{g}": float((O @ (mi - mg)).std() / (O @ mi).std()),
                })
                prow.append(dict(encoder=enc, dataset=name, other=g,
                                 **{f"rho_{k}": float(spearmanr(st["IN"][k], st[g][k])[0])
                                    for k in ("prior", "isL", "csls", "share")},
                                 sigma_ratio=float(st[g]["sigma"] / st["IN"]["sigma"]),
                                 top10_overlap=len(set(np.argsort(-st["IN"]["share"])[:10]) &
                                                   set(np.argsort(-st[g]["share"])[:10])) / 10))
            rows.append(row)
        print("diag", enc, flush=True)
    pd.DataFrame(rows).to_csv(OUT / ("diag_geometry" + TAG + ".csv"), index=False)
    pd.DataFrame(prow).to_csv(OUT / ("diag_option_stats" + TAG + ".csv"), index=False)


def _cell(enc, name):
    d = ds(name)
    qs = query_sets(enc, name, d, "rehearsal")
    (Qin, gold), Qoos = qs["eval"], qs["oos"]
    banks = {"IN": in_bank(enc, name), "LODO": lodo_bank(enc, name)}
    if has_gen(enc):
        banks["GEN"] = gen_bank(enc)
    return d, Qin, gold, Qoos, banks


def part_main(conds=CONDS, K="max"):
    rows = []
    pq_dir = OUT / "perquery"
    pq_dir.mkdir(exist_ok=True)
    for enc in OPEN:
        cf = cf_bank(enc) if has_gen(enc) else None
        for name in DATASETS:
            d, Qin, gold, Qoos, banks = _cell(enc, name)
            V = variants(banks, cf)
            n2i = {n: i for i, n in enumerate(d.options)}
            if K == "max":
                sets = [d.options]
            else:
                sets = load_subsets(name)[K]
            for cond in conds:
                O = options(enc, name, cond)
                for si, names in enumerate(sets):
                    idx = np.array([n2i[n] for n in names])
                    pq = {}
                    for vname, (fn, B) in V.items():
                        t0 = time.time()
                        row, keep, correct = evaluate_subset(Qin, gold, Qoos, O, B, idx, fn)
                        row.pop("top_options", None)
                        row.update(encoder=enc, dataset=name, option_text=cond, subset=si,
                                   variant=vname, seconds=round(time.time() - t0, 3))
                        rows.append(row)
                        pq[vname] = correct
                    if K == "max":
                        np.savez_compressed(pq_dir / f"{enc}__{name}__{cond}{TAG}.npz", **pq)
            print(K, enc, name, flush=True)
            pd.DataFrame(rows).to_csv(OUT / f"main_K{K}{TAG}.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / f"main_K{K}{TAG}.csv", index=False)


ARRIVAL_CORR = ["centring", "option_prior", "csls", "inverted_softmax", "centring_inverted_softmax"]
ARRIVAL_N = [100, 300, 1000, 3000]


def part_arrival(seeds=5, n0s=(300, 2000)):
    """In-domain pool of n (seeded draws from the full training pool) alone, or appended to a
    fixed global bank of n0 (LODO, and GEN where embedded)."""
    rows = []
    for enc in OPEN:
        for name in DATASETS:
            d, Qin, gold, Qoos, banks = _cell(enc, name)
            P = pool(enc, name)
            O = options(enc, name, "name_def")
            idx = np.arange(len(d.options))
            glob = {g: banks[g] for g in ("LODO", "GEN") if g in banks}
            todo = []
            for g, G in glob.items():
                for n0 in n0s:
                    todo.append((g, n0, 0, 0, G[np.random.default_rng(1000 + n0).choice(len(G), n0, replace=False)]))
            for n in ARRIVAL_N:
                for s in range(seeds):
                    Bi = P[np.random.default_rng(s).choice(len(P), n, replace=False)]
                    todo.append(("IN", 0, n, s, Bi))
                    for g, G in glob.items():
                        for n0 in n0s:
                            Gs = G[np.random.default_rng(1000 + n0).choice(len(G), n0, replace=False)]
                            todo.append((f"{g}+IN", n0, n, s, np.vstack([Gs, Bi])))
            for src, n0, n, s, B in todo:
                for c in ARRIVAL_CORR:
                    row, _, _ = evaluate_subset(Qin, gold, Qoos, O, B, idx, C.CORRECTIONS[c])
                    row.pop("top_options", None)
                    row.update(encoder=enc, dataset=name, source=src, n0=n0, n_in=n, seed=s, correction=c)
                    rows.append(row)
            print("arrival", enc, name, flush=True)
    pd.DataFrame(rows).to_csv(OUT / ("arrival" + TAG + ".csv"), index=False)


def part_online(seeds=3, win=1000):
    rows = []
    for enc in OPEN:
        for name in DATASETS:
            d, Qin, gold, Qoos, banks = _cell(enc, name)
            O = options(enc, name, "name_def")
            K = len(d.options)
            for s in range(seeds):
                sidx, _ = ON.make_stream(gold, K, "stationary", seed=s)
                Qs, gs = Qin[sidx], gold[sidx]
                for warm, B in banks.items():
                    for m in ON.ONLINE:
                        pred = ON.online_predict(Qs, O, B, m)
                        ok = pred == gs
                        for w in range(len(ok) // win):
                            rows.append(dict(encoder=enc, dataset=name, seed=s, warm=warm, method=m,
                                             window=w, t_end=(w + 1) * win,
                                             accuracy=float(ok[w * win:(w + 1) * win].mean())))
            print("online", enc, name, flush=True)
    pd.DataFrame(rows).to_csv(OUT / ("online" + TAG + ".csv"), index=False)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["diag", "main", "k32", "arrival", "online"]
    for p in parts:
        t0 = time.time()
        if p == "diag":
            part_diag()
        elif p == "main":
            part_main()
        elif p == "k32":
            part_main(conds=["name_def"], K=32)
        elif p == "arrival":
            part_arrival()
        elif p == "online":
            part_online()
        else:
            raise SystemExit(f"unknown part {p}")
        print(f"== {p} done in {time.time() - t0:.0f}s", flush=True)
