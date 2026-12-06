# Discovery program (read by the mutation model on every call)

You improve ONE Python function, `score(Q, O, B)`, used to pick one of K options for each query.

- `Q` (n, d): query embeddings. `O` (K, d): option embeddings. `B` (m, d): a bank of past, unlabelled queries. Every row is L2-normalised.
- Return an (n, K) float array. The pick for each query is the argmax of its row.
- The known failure mode is **hubness**: a few options sit close to many queries and get picked far too often. Good scores reduce it using only `B` and `O`.
- Known baselines are centring, whitening, the PMI option prior, CSLS, inverted softmax / querybank normalisation, nearest neighbour normalisation and Sinkhorn balancing. Combining, tempering or generalising them is fine.

## Hard rules (the evaluator rejects violations)

1. Only `numpy`, `scipy.special` and `math` may be imported. No file, network, process, `eval`/`exec`, dunder access or global state.
2. The function must be deterministic, with no randomness.
3. It must run in seconds for n ≈ 3,000, K ≈ 150, m ≈ 5,000 and d ≈ 1,024.
4. Return the **entire** EVOLVE-BLOCK, markers included, and nothing outside it.
5. The function must not depend on the order of the queries in `Q`. Each query must be scored the same way whether it comes alone or in a batch.

## Output format

Reply with exactly:

IDEA: <one line, what you changed and why>
```python
# EVOLVE-BLOCK-START
...
# EVOLVE-BLOCK-END
```
