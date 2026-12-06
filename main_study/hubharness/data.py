"""Dataset loaders. Every dataset is returned in one shape:

  options        sorted list of in-scope intent ids (the full option set, K_max)
  train_text     unlabelled pool from which the bank is drawn (OOS training rows included)
  val_text/label labelled split for temperature scaling only (Phase 2)
  test_in_text/label  in-scope test queries; label = index into options
  test_oos_text  out-of-scope test queries (CLINC150 only)

Sources are pinned to Hugging Face revisions (see REVISIONS). Datasets without an official
validation split get a fixed 10% stratified slice of train (seed VAL_SEED), removed from train.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

VAL_SEED = 20261130

REVISIONS = {
    "clinc/clinc_oos": "155b9c710419136e17307b80d0a13e68cd46b4ec",
    "PolyAI/banking77": "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
    "DeepPavlov/hwu64": "0dd289ccdeb185ec065d1ebcf5de1c443cd1620f",
    "SetFit/amazon_massive_intent_en-US": "f7672a018e8ceb37fc0184dcfbb7e665155ffea6",
}


@dataclass
class IntentDataset:
    name: str
    options: list
    train_text: list
    train_label: list          # option index, -1 for OOS (never used by corrections)
    val_text: list
    val_label: list
    test_in_text: list
    test_in_label: list
    test_oos_text: list


def _ld(repo, *args):
    from datasets import load_dataset
    return load_dataset(repo, *args, revision=REVISIONS[repo])


def _carve_val(texts, labels, frac=0.1):
    rng = np.random.default_rng(VAL_SEED)
    labels = np.asarray(labels)
    val = np.zeros(len(labels), bool)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        n = max(1, int(round(frac * len(idx))))
        val[rng.choice(idx, n, replace=False)] = True
    tr = np.flatnonzero(~val)
    va = np.flatnonzero(val)
    return ([texts[i] for i in tr], labels[tr].tolist(), [texts[i] for i in va], labels[va].tolist())


def _build(name, options, tr_t, tr_l, va_t, va_l, te_t, te_l, oos_label=None):
    o2i = {o: i for i, o in enumerate(options)}
    m = lambda ls: [o2i.get(l, -1) for l in ls]
    tr_l, va_l, te_l = m(tr_l), m(va_l), m(te_l)
    te_in = [(t, l) for t, l in zip(te_t, te_l) if l >= 0]
    oos = [t for t, l in zip(te_t, te_l) if l < 0]
    return IntentDataset(name, options, list(tr_t), tr_l, list(va_t), va_l,
                         [t for t, _ in te_in], [l for _, l in te_in], oos)


@lru_cache(maxsize=None)
def load(name: str) -> IntentDataset:
    if name == "clinc150":
        d = _ld("clinc/clinc_oos", "plus")
        names = d["train"].features["intent"].names
        lab = lambda s: [names[i] for i in d[s]["intent"]]
        options = sorted(n for n in names if n != "oos")
        return _build(name, options, d["train"]["text"], lab("train"),
                      d["validation"]["text"], lab("validation"), d["test"]["text"], lab("test"))
    if name == "banking77":
        d = _ld("PolyAI/banking77")
        names = d["train"].features["label"].names
        tr_t, tr_l, va_t, va_l = _carve_val(d["train"]["text"], [names[i] for i in d["train"]["label"]])
        return _build(name, sorted(names), tr_t, tr_l, va_t, va_l,
                      d["test"]["text"], [names[i] for i in d["test"]["label"]])
    if name == "hwu64":
        import pandas as pd
        from huggingface_hub import hf_hub_download
        d = _ld("DeepPavlov/hwu64")
        p = hf_hub_download("DeepPavlov/hwu64", "intents/intents-00000-of-00001.parquet",
                            repo_type="dataset", revision=REVISIONS["DeepPavlov/hwu64"])
        id2name = dict(zip(*pd.read_parquet(p)[["id", "name"]].values.T))
        tr_t, tr_l, va_t, va_l = _carve_val(d["train"]["utterance"], [id2name[i] for i in d["train"]["label"]])
        return _build(name, sorted(id2name.values()), tr_t, tr_l, va_t, va_l,
                      d["test"]["utterance"], [id2name[i] for i in d["test"]["label"]])
    if name == "massive_en":
        d = _ld("SetFit/amazon_massive_intent_en-US")
        options = sorted(set(d["train"]["label_text"]))
        return _build(name, options, d["train"]["text"], d["train"]["label_text"],
                      d["validation"]["text"], d["validation"]["label_text"],
                      d["test"]["text"], d["test"]["label_text"])
    raise KeyError(name)


DATASETS = ("clinc150", "banking77", "hwu64", "massive_en")
