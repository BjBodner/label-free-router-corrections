"""Every probability-space correction (original, extension, prior-aware) on the EMBEDDING cells (EXPLORATORY, dev only).

The decision-model scripts (arm_b_all_methods.py, score_full_dev.py) score METHODS on softmax probabilities. Here the
same METHODS run on encoders: cosine scores S = Q.O^T are turned into probabilities softmax(S / T), with T fitted by
maximum likelihood on the bank rows' train labels (bank_labels; metrics.fit_temperature), so no dev label touches T. The
bank is the grid's 5,000-row bank (data.load defaults); pi is the train-split label frequency (arm_b_imbalance). K = max
only (all options); CLINC150 OOS rows and unlabelled rows are left out. Statistics as score_full_dev.py: paired
bootstrap CI on the gain over raw, McNemar, Holm within each (encoder, dataset). Never test.

Embeddings are read from the cache (W2/W3/W9 on Modal); an encoder/dataset pair with no cached dev+bank is skipped.

    python scripts/score_embed_all_methods.py --datasets clinc150,banking77,hwu64,massive_en  -> results/embed_dev/embed_all_methods.csv
    python scripts/score_embed_all_methods.py --datasets wos,ledgar --out embed_all_methods_topic.csv
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import corrections as C, corrections_ext as X, data, encoders, encoders_gpu, metrics as M, stats  # noqa: E402

encoders_gpu.install()


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IMB = _load("arm_b_imbalance")
METHODS = {**C.PROBS_REGISTRY, **X.EXT_REGISTRY, **X.PRIOR_REGISTRY}
ENCODERS = ["f2llm-v2-80m", "f2llm-v2-160m", "granite-r2-311m", "f2llm-v2-330m", "f2llm-v2-0.6b", "qwen3-embed-0.6b",
            "harrier-0.6b", "embeddinggemma-2", "f2llm-v2-1.7b", "f2llm-v2-4b", "qwen3-embed-4b",
            "qwen3-embed-8b", "octen-8b", "f2llm-v2-8b", "f2llm-v2-14b", "harrier-27b"]
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en", "wos", "ledgar"]


def cached(enc, part_texts, tag, kind):
    """Embeddings from the cache only: never load a model here (the laptop no longer holds most weights)."""
    spec = encoders.ENCODERS[enc]
    full = [spec.get(f"{kind}_prefix", "") + t for t in part_texts]     # as encoders.encode builds the cache key
    p = encoders.CACHE / spec.get("cache_as", enc) / f"{tag}__{encoders._key(full)}.npy"
    return encoders._truncate(np.load(p), spec) if p.exists() else None


def bank_labels(name, ds):
    """Train labels of the bank rows. data.load hides them (-1) because the corrections are label-free; here they
    are used for one thing only, fitting the softmax temperature T, so no dev label ever enters T."""
    import json
    src = data.SOURCES[name]
    hf = data._hf_load(src)
    tr_y = np.asarray(data._named_labels(hf, src["train"], src), dtype=object)
    raw = data._option_order(hf, src, list(tr_y))
    remap = {n: i for i, n in enumerate(raw)}
    idx = json.loads((data.SPLITS / f"{name}.json").read_text())["bank_idx"]
    assert len(idx) == len(ds.parts["bank"].texts)
    return np.array([remap.get(v, -1) for v in tr_y[idx]], dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--out", default="embed_all_methods.csv", help="file name under results/embed_dev/")
    a = ap.parse_args()
    out = ROOT / "results" / "embed_dev" / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.datasets.split(","):
        ds = data.load(name)
        pi = IMB.train_prior(name, ds)
        bank_lab = bank_labels(name, ds)
        for enc in ENCODERS:
            E = {p: cached(enc, ds.parts[p].texts, f"{name}__{p}", "query") for p in ("dev", "bank")}
            E["options"] = cached(enc, data.option_texts(ds, "name"), f"{name}__options_name", "option")
            if any(v is None for v in E.values()):
                print(f"{name} {enc}: not cached, skipped", flush=True)
                continue
            O = E["options"]
            gold_all, bank_gold = ds.parts["dev"].labels.astype(int), bank_lab
            keep, bkeep = gold_all >= 0, bank_gold >= 0
            S_dev, S_bank = E["dev"][keep] @ O.T, E["bank"] @ O.T
            T = M.fit_temperature(S_bank[bkeep], bank_gold[bkeep])
            P = {"dev": softmax(S_dev / T, axis=1), "bank": softmax(S_bank / T, axis=1)}
            gold = gold_all[keep]
            correct, start = {}, len(rows)
            for c, fn in METHODS.items():
                S = fn(P["dev"], P["bank"], pi=pi) if c in X.NEEDS_PRIOR else fn(P["dev"], P["bank"])
                pred = np.asarray(S).argmax(1)
                correct[c] = pred == gold
                hm = M.hub_metrics(pred, gold, S.shape[1])
                rows.append({"dataset": name, "encoder": enc, "method": c, "K": int(S.shape[1]), "T": T,
                             "family": ("prior-aware" if c in X.PRIOR_REGISTRY else
                                        "extension" if c in X.EXT_REGISTRY else "original"),
                             "n_dev": int(len(gold)), "n_bank": int(len(S_bank)), "acc": float(correct[c].mean()),
                             "busiest_ratio": hm.get("busiest_ratio"), "max_pick_over_true": hm.get("max_pick_over_true")})
            pv = {}
            for r in rows[start:]:
                c = r["method"]
                if c == "raw":
                    continue
                mc = stats.mcnemar(correct["raw"], correct[c])
                bs = stats.paired_bootstrap(lambda x: x.mean(), correct["raw"].astype(float), correct[c].astype(float))
                r.update(gain=bs["diff"], gain_lo=bs["lo"], gain_hi=bs["hi"], fixes=mc["b_only"], breaks=mc["a_only"],
                         p=mc["p"])
                pv[c] = mc["p"]
            adj = stats.holm(pv)
            for r in rows[start:]:
                r["p_holm"] = adj.get(r["method"], np.nan)
            best = max((r for r in rows[start:] if r["method"] != "raw"), key=lambda r: r["acc"])
            print(f"{name} {enc}: raw {100 * correct['raw'].mean():.1f}, best {best['method']} "
                  f"{100 * best['acc']:.1f} (T {T:.4f}, n {len(gold)})", flush=True)
            # write as we go: a later dataset can take a while
            pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
