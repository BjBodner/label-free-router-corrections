# How each phase uses the harness and the agent

This plan follows the research report *Autoresearch successors for hubness* (`OneDrive/Papers/hubness/reports/`). The rule is that **confirmatory numbers come only from `scripts/run_grid.py`**, a deterministic runner driven by a hashed config, with no LLM in the path. Agents build the code, run the sealed discovery sidecar and draft text. They never choose among confirmatory analyses.

| Phase | What runs | Agent's role | LLM tokens |
|---|---|---|---|
| 0 Setup | `run_grid.py configs/pilot.yaml` (reproduction gate); unit tests; definitions drafted once, then frozen | builds the harness against `tests/` | one-off |
| 1 Replicate | `run_grid.py configs/phase1_confirmatory.yaml`, after its sha256 is in `docs/preregistration.md` | none; it may fix harness bugs against the tests only, and any fix means a re-run under a new config hash | 0 |
| 2 Harm | same results folder: `ece`, `conf_hub_errors` vs `conf_correct` (H4), `oos_auroc` and `oos_absorbed` (H5) at max K | none | 0 |
| 3 Fixes | `configs/phase3_pool.yaml` (H7 pool-size curve, `gain_share`). Optional discovery sidecar: `export_discovery.py`, then `driver.py`, then `freeze.py`, then the H10 amendment, then one held-out run | the sidecar mutates one `score()` on dev data only | ≤ `total_budget_usd` (default $5) |
| 4 Scale | tool set (1,000+ options) added to `hubopt/data.py`; Arm B uses `corrections.PROBS_REGISTRY` on cached API probabilities | builds the loaders and the API cache under tests | one-off |
| 5 Write-up | `scripts/check_numbers.py docs/numbers.yaml <draft>`; independent verifier reads `results/`, `attempts.jsonl` and the code | drafting; the verifier is a separate agent; Benjy does the final edit | moderate |

## Still to build (tracked here, not done yet)

- **Phase 0, done on 2026-12-01:** sources, encoders, definitions and the pre-registration draft. Still waiting on Benjy: the 10% definition check, the hyper-parameter policy and the pre-registration commit (`docs/phase0_checklist.yaml`).
- **Phase 0 / Arm A:** embed the datasets with the closed embedding APIs and cache the vectors. This needs API keys and a spend decision.
- **Phase 3:** an online EMA version of inverted softmax with a simulated drift in the query mix, and a cold-start test (10 options that get no traffic).
- **Phase 4:** a tool-set loader (ToolRet or one built in-house), the Arm B API caching client with model and version logging, and a re-score of a 200-query probe set.

## Discovery sidecar in one paragraph

`discovery/driver.py` makes one fresh, tool-less `claude -p` call per candidate (Haiku by default, with UCB1 moving calls to Sonnet when Sonnet's children win). It uses a short system prompt, low effort and a per-call budget cap. The model sees only `program.md`, a fixed-size `memory.md` and one parent program. The sealed `eval_dev.py` sees only `discovery/data/` (dev splits of the discovery partition) and does the following:
- rejects edits outside the EVOLVE-BLOCK, imports other than numpy and scipy.special, file or network access, dunder attributes, randomness and transductive scoring;
- runs each candidate twice in a child process.

The driver alone writes `attempts.jsonl`. A gain counts only if it beats the champion by more than 2 SE across evaluation units; small gains must also hold on a second set of seeds. `freeze.py` applies the pre-declared rule and drafts the H10 amendment, which Benjy reviews and commits before the single held-out run.
