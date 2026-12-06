"""EXPLORATORY datasets for the extension (research_notes/extension/DESIGN.md section 6). Not prereg-v1.

`install()` makes hubharness.data.load() also serve these names at run time, so the frozen runner
and frozen data module are used unchanged. Sources are pinned to a revision.

  mtop_en       MTOP English intents (Li et al. 2021), K = 113, strongly imbalanced (test CV of class
                counts 2.06). train -> bank pool, validation -> val, test -> test. No OOS set.
  jobbert_esco  JobBERT evaluation set (Decorte et al. 2021): real vacancy job titles -> ESCO occupation,
                K = number of distinct ESCO titles. The released validation half is the unlabelled bank
                pool (10% carved off as labelled val); the released test half is test. No OOS set.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from hubharness import data as D

REV = {
    "mteb/mtop_intent": "9a200bf94b01afa0438a39c54f6a3aceaf78856f",
    "TechWolf/JobBERT-evaluation-dataset": "cb5e49559e23a7439484a9e4f60d41aa0f2868fb",
}
EXT_DATASETS = ("mtop_en", "jobbert_esco", "jobbert_esco_bal")
BAL_SEED, BAL_BANK_CAP, BAL_TEST_CAP = 20261201, 5, 3


def _get(repo, fname):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fname, repo_type="dataset", revision=REV[repo])


@lru_cache(maxsize=None)
def load_ext(name: str) -> D.IntentDataset:
    if name == "mtop_en":
        s = {k: pd.read_json(_get("mteb/mtop_intent", f"en/{k}.jsonl"), lines=True)
             for k in ("train", "validation", "test")}
        options = sorted(s["train"].label_text.unique())
        return D._build(name, options, s["train"].text.tolist(), s["train"].label_text.tolist(),
                        s["validation"].text.tolist(), s["validation"].label_text.tolist(),
                        s["test"].text.tolist(), s["test"].label_text.tolist())
    if name == "jobbert_esco":
        va = pd.read_csv(_get("TechWolf/JobBERT-evaluation-dataset", "jobbert_ds_val.csv"))
        te = pd.read_csv(_get("TechWolf/JobBERT-evaluation-dataset", "jobbert_ds_test.csv"))
        options = sorted(set(va.esco_job_title) | set(te.esco_job_title))
        tr_t, tr_l, v_t, v_l = D._carve_val(va.vacancy_job_title.tolist(), va.esco_job_title.tolist())
        return D._build(name, options, tr_t, tr_l, v_t, v_l,
                        te.vacancy_job_title.tolist(), te.esco_job_title.tolist())
    if name == "jobbert_esco_bal":
        # same options and queries as jobbert_esco, but at most BAL_BANK_CAP bank-pool and BAL_TEST_CAP test
        # queries per option (seeded), so option traffic is close to balanced (DESIGN.md section 8, P3)
        import numpy as np
        full = load_ext("jobbert_esco")
        rng = np.random.default_rng(BAL_SEED)

        def cap(texts, labels, m):
            labels = np.asarray(labels)
            keep = np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:m] for c in np.unique(labels)])
            keep.sort()
            return [texts[i] for i in keep], labels[keep].tolist()
        tr_t, tr_l = cap(full.train_text, full.train_label, BAL_BANK_CAP)
        te_t, te_l = cap(full.test_in_text, full.test_in_label, BAL_TEST_CAP)
        return D.IntentDataset(name, full.options, tr_t, tr_l, full.val_text, full.val_label, te_t, te_l, [])
    raise KeyError(name)


def install():
    """Route the extension names through hubharness.data.load (runtime only; no file is edited)."""
    if getattr(D.load, "_ext_installed", False):
        return
    orig = D.load

    def load(name):
        return load_ext(name) if name in EXT_DATASETS else orig(name)
    load._ext_installed = True
    D.load = load
