"""Dataset loading and frozen splits.

Each dataset yields four parts, all with fixed, hashed id lists:
  bank  - unlabelled past traffic sampled from the train split (labels discarded)
  dev   - labelled validation split: temperature scaling and pre-registered tuning only
  test  - in-scope test queries (confirmatory runner only; never exported to discovery/)
  oos   - out-of-scope test queries, where the dataset has them
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"

# Hugging Face sources, verified in Phase 0 (2026-12-01; see docs/phase0_log.md).
# label_text: column holding the label name when `label` is an integer without ClassLabel names.
SOURCES = {
    "clinc150": dict(hf="clinc/clinc_oos", config="plus", text="text", label="intent",
                     train="train", dev="validation", test="test", oos_name="oos"),
    # canonical PolyAI release (10,003 train / 3,080 test); no validation split -> dev carved from train
    "banking77": dict(hf="PolyAI/banking77", config=None, text="text", label="label",
                      train="train", dev=None, test="test", oos_name=None),
    # 64 intents, string labels; train identical to DeepPavlov/hwu64; validation and test disjoint
    "hwu64": dict(hf="FastFit/hwu_64", config=None, text="text", label="label",
                  train="train", dev="validation", test="test", oos_name=None),
    # MASSIVE en-US, 60 intents (test covers 59)
    "massive_en": dict(hf="SetFit/amazon_massive_intent_en-US", config=None, text="text", label="label",
                       label_text="label_text", train="train", dev="validation", test="test", oos_name=None),
    # --- unsaturated-dataset pilot (2026-12-02, dev only; reports/Unsaturated datasets for decision models.md) ---
    # LEDGAR contract provisions, 100 labels (LexGLUE parquet)
    "ledgar": dict(hf="coastalcph/lex_glue", config="ledgar", text="text", label="label",
                   train="train", dev="validation", test="test", oos_name=None),
    # MASSIVE in two low-resource locales, same 60 intents as massive_en
    "massive_sw": dict(hf="SetFit/amazon_massive_intent_sw-KE", config=None, text="text", label="label",
                       label_text="label_text", train="train", dev="validation", test="test", oos_name=None),
    "massive_am": dict(hf="SetFit/amazon_massive_intent_am-ET", config=None, text="text", label="label",
                       label_text="label_text", train="train", dev="validation", test="test", oos_name=None),
    # MTOP English intents (all 6 languages ship in one file; keep lang == en_XX); names like IN:GET_WEATHER
    "mtop_en": dict(hf="tasksource/mtop", config=None, text="question", label="intent", where=("lang", "en_XX"),
                    pretty="mtop", train="train", dev="validation", test="test", oos_name=None),
    # Web of Science abstracts, 134 research areas
    "wos": dict(hf="river-martin/web-of-science-with-label-texts", config=None, text="abstract", label="area",
                train="train", dev="validate", test="test", oos_name=None),
    # EmpatheticDialogues situation -> one of 32 emotions
    "empathetic": dict(hf="bdotloh/empathetic-dialogues-contexts", config=None, text="situation", label="emotion",
                       train="train", dev="validation", test="test", oos_name=None),
}


@dataclass
class Part:
    texts: list[str]
    labels: np.ndarray  # -1 where unlabelled or OOS


@dataclass
class Dataset:
    name: str
    option_names: list[str]
    parts: dict[str, Part] = field(default_factory=dict)


def _hf_load(src: dict):
    from datasets import load_dataset
    ds = load_dataset(src["hf"], src["config"]) if src["config"] else load_dataset(src["hf"])
    if src.get("where"):
        col, val = src["where"]
        ds = ds.filter(lambda r: r[col] == val)
    return ds


def _named_labels(ds, split: str, src: dict) -> list[str]:
    """Label of every row as a name string, whatever the source's label format."""
    d = ds[split]
    feat = d.features[src["label"]]
    if hasattr(feat, "names"):
        return [feat.names[i] for i in d[src["label"]]]
    if src.get("label_text"):
        return list(d[src["label_text"]])
    return [str(v) for v in d[src["label"]]]


def _option_order(ds, src: dict, train_names: list[str]) -> list[str]:
    """ClassLabel order when the source has one (keeps CLINC150 caches stable), else sorted."""
    feat = ds[src["train"]].features[src["label"]]
    names = list(feat.names) if hasattr(feat, "names") else sorted(set(train_names))
    return [n for n in names if n != src["oos_name"]]


def prettify(name: str, style: str | None = None) -> str:
    if style == "mtop":  # IN:GET_WEATHER -> get weather
        name = name.split(":", 1)[-1].lower()
    return " ".join(name.replace("_", " ").split())


def load(name: str, bank_size: int = 5000, seed: int = 20261119, dev_from_train: int = 0) -> Dataset:
    """Load a dataset and materialise frozen splits (written once to splits/<name>.json)."""
    src = SOURCES[name]
    ds = _hf_load(src)
    def rows(split):
        return list(ds[split][src["text"]]), np.asarray(_named_labels(ds, split, src), dtype=object)

    tr_x, tr_y = rows(src["train"])
    te_x, te_y = rows(src["test"])
    if src["dev"]:
        dv_x, dv_y = rows(src["dev"])
    else:  # no validation split: carve a labelled dev set from train, disjoint from the bank
        dev_from_train = dev_from_train or 1000
        dv_x, dv_y = None, None

    split_file = SPLITS / f"{name}.json"
    if split_file.exists():
        spec = json.loads(split_file.read_text())
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(tr_x))
        dev_idx = perm[:dev_from_train].tolist() if dv_x is None else []
        bank_idx = perm[len(dev_idx): len(dev_idx) + bank_size].tolist()
        spec = {"dataset": name, "source": src["hf"], "seed": seed, "bank_idx": sorted(bank_idx),
                "dev_train_idx": sorted(dev_idx)}
        spec["sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        SPLITS.mkdir(exist_ok=True)
        split_file.write_text(json.dumps(spec))

    raw_options = _option_order(ds, src, list(tr_y))
    option_names = [prettify(n, src.get("pretty")) for n in raw_options]
    remap = {n: i for i, n in enumerate(raw_options)}
    oos_name = src["oos_name"]

    def relabel(y):
        return np.array([remap.get(v, -1) for v in y], dtype=int)

    out = Dataset(name, option_names)
    out.parts["bank"] = Part([tr_x[i] for i in spec["bank_idx"]], np.full(len(spec["bank_idx"]), -1))
    if dv_x is None:
        out.parts["dev"] = Part([tr_x[i] for i in spec["dev_train_idx"]], relabel(tr_y[spec["dev_train_idx"]]))
    else:
        keep = [i for i, v in enumerate(dv_y) if v != oos_name]
        out.parts["dev"] = Part([dv_x[i] for i in keep], relabel(dv_y[keep]))
        if oos_name is not None:  # dev-side OOS, for exploratory runs that must not touch test
            dko = [i for i, v in enumerate(dv_y) if v == oos_name]
            out.parts["dev_oos"] = Part([dv_x[i] for i in dko], np.full(len(dko), -1))
    ins = [i for i, v in enumerate(te_y) if v != oos_name]
    out.parts["test"] = Part([te_x[i] for i in ins], relabel(te_y[ins]))
    if oos_name is not None:
        oos = [i for i, v in enumerate(te_y) if v == oos_name]
        out.parts["oos"] = Part([te_x[i] for i in oos], np.full(len(oos), -1))
    return out


def option_texts(ds: Dataset, variant: str) -> list[str]:
    """Option text condition: 'name', 'name_def_short', 'name_def_long'.

    Definitions live in definitions/<dataset>.json (LLM-drafted once, 10% hand-checked,
    then frozen and hashed in Phase 0).
    """
    if variant == "name":
        return ds.option_names
    defs = json.loads((ROOT / "definitions" / f"{ds.name}.json").read_text())
    key = {"name_def_short": "short", "name_def_long": "long"}[variant]
    return [f"{n}: {defs[n][key]}" for n in ds.option_names]
