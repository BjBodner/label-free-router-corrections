"""Metric suite from the proposal: accuracy, hub concentration, OOS, calibration, H4."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from scipy.stats import skew
from sklearn.metrics import roc_auc_score


def pick_counts(pred: np.ndarray, K: int) -> np.ndarray:
    return np.bincount(pred, minlength=K)


def hub_metrics(pred: np.ndarray, gold: np.ndarray, K: int, top: int = 10) -> dict:
    """Concentration of picks on in-scope queries.

    busiest_picks: picks of the most-picked option; busiest_ratio: that / expected
    (expected = mean true count per option). top_err_share: share of errors whose
    predicted option is among the `top` most-picked options.
    """
    counts = pick_counts(pred, K)
    true_counts = np.bincount(gold, minlength=K)
    expected = true_counts[true_counts > 0].mean()
    order = np.argsort(-counts, kind="stable")
    hubs = order[: min(top, K)]
    err = pred != gold
    top_err = float(np.isin(pred[err], hubs).mean()) if err.any() else 0.0
    present = true_counts > 0
    over = counts[present] / true_counts[present]
    return {
        "busiest_picks": int(counts.max()),
        "busiest_ratio": float(counts.max() / expected),
        # imbalance-safe concentration (HWU64, MASSIVE): picks / true count per option
        "max_pick_over_true": float(over.max()),
        "top10_pick_over_true": float(np.sort(over)[::-1][: min(top, len(over))].mean()),
        "top_err_share": top_err,
        "even_share": min(top, K) / K,
        "pick_skew": float(skew(counts)),
        "hubs": hubs,
    }


def accuracy(pred, gold) -> float:
    return float((pred == gold).mean())


def oos_metrics(S_in: np.ndarray, S_oos: np.ndarray, hubs: np.ndarray) -> dict:
    """In-scope vs OOS AUROC from the row max score, and the share of OOS absorbed by hubs."""
    s = np.concatenate([S_in.max(1), S_oos.max(1)])
    y = np.concatenate([np.ones(len(S_in)), np.zeros(len(S_oos))])
    return {
        "oos_auroc": float(roc_auc_score(y, s)),
        "oos_absorbed": float(np.isin(S_oos.argmax(1), hubs).mean()),
    }


def fit_temperature(S: np.ndarray, gold: np.ndarray) -> float:
    """Temperature T so that softmax(S / T) minimises NLL on labelled dev data."""
    S = S - S.max(1, keepdims=True)

    def nll(logT):
        lp = log_softmax(S / np.exp(logT), axis=1)
        return -lp[np.arange(len(gold)), gold].mean()

    res = minimize_scalar(nll, bounds=(-8, 8), method="bounded")
    return float(np.exp(res.x))


def ece(probs: np.ndarray, gold: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(1)
    correct = probs.argmax(1) == gold
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def calibrated_probs(S: np.ndarray, T: float) -> np.ndarray:
    return np.exp(log_softmax(S / T, axis=1))


def hub_error_confidence(probs: np.ndarray, gold: np.ndarray, hubs: np.ndarray) -> dict:
    """H4: confidence of errors that land on hubs vs confidence of correct answers."""
    pred = probs.argmax(1)
    conf = probs.max(1)
    hub_err = (pred != gold) & np.isin(pred, hubs)
    corr = pred == gold
    return {
        "conf_hub_errors": float(conf[hub_err].mean()) if hub_err.any() else float("nan"),
        "conf_correct": float(conf[corr].mean()) if corr.any() else float("nan"),
        "n_hub_errors": int(hub_err.sum()),
    }
