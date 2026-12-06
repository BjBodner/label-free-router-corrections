"""Metric suite (pre-registered in PREREGISTRATION.md).

All functions take integer arrays over the *current* option set (0..K-1).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import skew
from sklearn.metrics import roc_auc_score
from scipy.special import softmax, log_softmax
from scipy.optimize import minimize_scalar

TOP_N_HUBS = 10


def accuracy(pred, gold):
    return float((pred == gold).mean())


def pick_counts(pred, K):
    return np.bincount(pred, minlength=K)


def _safe_skew(x):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(skew(x)) if np.ptp(x) > 0 else 0.0


def concentration(pred, gold, K, top_n: int = TOP_N_HUBS):
    """Hub concentration on in-scope queries.

    busiest_picks       picks of the most-picked option
    busiest_ratio       busiest_picks / (n / K)   (expected picks under a balanced set)
    busiest_true        true count of that option
    busiest_vs_true     busiest_picks / busiest_true  (the pilot's "3x its true rate")
    max_vs_true         max over options with >= 5 true queries of picks / true
                        (imbalance-robust; used for HWU64 and MASSIVE)
    top_err_share       share of errors whose predicted option is among the top_n most-picked
    even_share          top_n / K  (share expected if errors spread evenly)
    pick_skew           skewness of the pick-count distribution (k-occurrence skewness)
    """
    picks = pick_counts(pred, K)
    true = np.bincount(gold, minlength=K)
    j = int(picks.argmax())
    n = len(pred)
    top = np.argsort(-picks, kind="stable")[: min(top_n, K)]
    err = pred != gold
    top_err = float(np.isin(pred[err], top).mean()) if err.any() else float("nan")
    return {
        "busiest_picks": int(picks[j]),
        "busiest_true": int(true[j]),
        "busiest_ratio": float(picks[j] / (n / K)),
        "busiest_vs_true": float(picks[j] / max(true[j], 1)),
        "max_vs_true": float((picks[true >= 5] / true[true >= 5]).max()) if (true >= 5).any() else float("nan"),
        "top_err_share": top_err,
        "even_share": float(min(top_n, K) / K),
        "pick_skew": _safe_skew(picks),
        "top_options": top.tolist(),
    }


def oos_metrics(scores_in, scores_oos, top_options):
    """OOS AUROC (in-scope = positive, confidence = max score) and the share of
    OOS queries whose argmax falls on the top in-scope hubs."""
    conf_in = scores_in.max(axis=1)
    conf_oos = scores_oos.max(axis=1)
    y = np.r_[np.ones(len(conf_in)), np.zeros(len(conf_oos))]
    auroc = float(roc_auc_score(y, np.r_[conf_in, conf_oos]))
    absorbed = float(np.isin(scores_oos.argmax(axis=1), top_options).mean())
    return {"oos_auroc": auroc, "oos_absorbed": absorbed}


# ---------------------------------------------------------------- calibration (Phase 2)
def fit_temperature(scores, gold):
    """Fit a single temperature T on labelled validation scores (min NLL)."""
    def nll(logT):
        lp = log_softmax(scores / np.exp(logT), axis=1)
        return -lp[np.arange(len(gold)), gold].mean()
    r = minimize_scalar(nll, bounds=(-8, 4), method="bounded")
    return float(np.exp(r.x))


def ece(probs, gold, n_bins: int = 15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == gold[m]).mean() - conf[m].mean())
    return float(e)


def hub_error_confidence(probs, gold, top_options):
    """H4: confidence of errors that land on a hub vs confidence of correct answers."""
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    hub_err = (pred != gold) & np.isin(pred, top_options)
    correct = pred == gold
    return {
        "conf_hub_err": conf[hub_err],
        "conf_correct": conf[correct],
    }


def probs_from_scores(scores, T):
    return softmax(scores / T, axis=1)
