"""Share of the 5,000-query bank (seed 0) whose training label lies outside each K subset (mean over the frozen subsets).

Run with the hub-options venv (needs `datasets`):  HF_DATASETS_OFFLINE=1 <venv python> research_notes/api_unsat/bank_offsubset_share.py
-> research_notes/api_unsat/bank_offsubset_share.json. Label -1 = CLINC150 out-of-scope training utterances."""
import sys, json
import numpy as np
sys.path.insert(0, r"C:\Users\user\OneDrive\Papers\hubness")
from hubharness import data as D
from hubharness.run import bank_indices
from hubharness.subsets import load_subsets
out = {}
for d in ["clinc150", "banking77", "hwu64", "massive_en"]:
    ds = D.load(d)
    lab = np.asarray(ds.train_label)[bank_indices(len(ds.train_text), 5000, 0)]
    subs = load_subsets(d)
    names = {n: i for i, n in enumerate(ds.options)}
    res = {}
    for K, sets in sorted(subs.items()):
        sh = [1 - np.isin(lab, [names[n] for n in s]).mean() for s in sets]
        res[K] = float(np.mean(sh))
    out[d] = res
    print(d, {k: round(v, 3) for k, v in res.items()}, "oos in bank:", float((lab == -1).mean()))
json.dump(out, open(r"C:\Users\user\OneDrive\Papers\hubness\research_notes\api_unsat\bank_offsubset_share.json", "w"), indent=1)
