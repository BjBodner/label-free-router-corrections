"""Toy 2-D router used by the concept figure (fig2_hub_concept.py). Not measured data.

Scene: six intents whose queries form clusters on a ring. Each option sits a little outside its cluster (option text is
cleaner than real queries), except the hub option H, whose text is generic and lands near the centre of all queries.
Score = -||q - o||^2 / 2, which for unit vectors equals cos(q, o) - 1, so 'closest option' is the raw-cosine router.

Corrections, computed exactly as in the paper but on the toy bank (the queries themselves):
- inverted softmax: score/T - log sum_bank exp(score/T)   (per-option offset: 'handicap busy options')
- Sinkhorn: balanced transport plan on the bank; route by score/T + log v_j, v_j = column scaling (per-option offset)
- Sinkhorn + prior: same, with the column target = the true traffic share instead of 1/K
Every correction here is a per-option offset added to the raw score, so each option's territory is a power diagram.
"""
from __future__ import annotations

import numpy as np

K = 6
ANG = np.deg2rad(90 + 60 * np.arange(K))          # intent 0 at the top
CENT = np.c_[np.cos(ANG), np.sin(ANG)]            # cluster centres on the unit ring
HUB = 0                                           # the generic option
NAMES = ["H", "B", "C", "D", "E", "F"]
SD = 0.20
OPT_R = 1.8
T_IS = 0.3        # inverted-softmax temperature in the toy (score units)
T_SINK = 0.05     # Sinkhorn temperature in the toy
EVEN = [15] * K                  # panels a-c: 90 queries, fair share 15
SKEW = [9, 9, 9, 45, 9, 9]       # panel d: intent D is half the traffic
SEED_EVEN, SEED_SKEW = 3, 5
HUB_POS = np.array([0.0, 0.15])


def options():
    o = CENT * OPT_R
    o[HUB] = HUB_POS
    return o


def queries(counts, seed=3):
    rng = np.random.default_rng(seed)
    q, y = [], []
    for j, n in enumerate(counts):
        q.append(CENT[j] + SD * rng.standard_normal((n, 2)))
        y += [j] * n
    return np.vstack(q), np.array(y)


def score(q, o):
    return -0.5 * ((q[:, None, :] - o[None, :, :]) ** 2).sum(-1)


def offsets_raw(bank, o):
    return np.zeros(len(o))


def offsets_is(bank, o, T=0.15):
    s = score(bank, o) / T
    m = s.max(0)
    return -T * (m + np.log(np.exp(s - m).sum(0)))      # in score units


def offsets_sinkhorn(bank, o, T=0.05, target=None, iters=500):
    s = score(bank, o) / T
    n = len(bank)
    b = np.full(len(o), 1 / len(o)) if target is None else np.asarray(target, float) / np.sum(target)
    logu, logv = np.zeros(n), np.zeros(len(o))
    for _ in range(iters):
        logu = -np.log(np.exp(s + logv[None, :] - (s + logv[None, :]).max(1, keepdims=True)).sum(1)) \
            - (s + logv[None, :]).max(1) + np.log(1 / n)
        a = s + logu[:, None]
        logv = np.log(b) - (np.log(np.exp(a - a.max(0)).sum(0)) + a.max(0))
    return T * logv


def route(q, o, off):
    return np.argmax(score(q, o) + off[None, :], 1)


def summary(q, y, o, off):
    p = route(q, o, off)
    return {"picks": np.bincount(p, minlength=len(o)).tolist(), "correct": int((p == y).sum()), "n": int(len(y)),
            "stolen_by_hub": int(((p == HUB) & (y != HUB)).sum())}


if __name__ == "__main__":
    o = options()
    q, y = queries([15] * K)
    for name, f in [("raw", offsets_raw), ("IS", offsets_is), ("sinkhorn", offsets_sinkhorn)]:
        print(name, summary(q, y, o, f(q, o)))
    cnt = [9, 9, 9, 45, 9, 9]
    q2, y2 = queries(cnt, seed=5)
    print("skew raw", summary(q2, y2, o, offsets_raw(q2, o)))
    print("skew IS", summary(q2, y2, o, offsets_is(q2, o)))
    print("skew sink even", summary(q2, y2, o, offsets_sinkhorn(q2, o)))
    print("skew sink prior", summary(q2, y2, o, offsets_sinkhorn(q2, o, target=cnt)))
