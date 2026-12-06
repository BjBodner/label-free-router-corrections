"""Discovery candidate: one training-free scoring function for K-way option choice.

Only the code between the EVOLVE-BLOCK markers may change. Everything else is hashed by
the evaluator, and any edit outside the block is rejected.
"""
import numpy as np


# EVOLVE-BLOCK-START
from scipy.special import logsumexp


def score(Q, O, B):
    """Q: (n, d) queries, O: (K, d) options, B: (m, d) unlabelled past queries.
    All rows are L2-normalised. Return an (n, K) array; the pick is argmax over axis 1.
    Must be deterministic and must not use any labels (there are none here).

    Seed: inverted softmax / querybank normalisation with beta = 20.
    """
    beta = 20.0
    S = Q @ O.T
    return beta * S - logsumexp(beta * (B @ O.T), axis=0)[None, :]
# EVOLVE-BLOCK-END
