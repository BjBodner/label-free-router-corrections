# hub-options

Harness for *Hub Options in Large-Option Decision Models* (proposal 2026-11-19). The study grid is encoder × dataset × option text × K × training-free correction. It runs on a laptop CPU from cached embeddings.

- `hubopt/` holds the data splits, the embedding cache, the corrections (including NNN and Sinkhorn/DBSN, plus Arm B corrections on probabilities only), the metrics, the statistics and the deterministic runner.
- `configs/` holds one YAML per phase. A config is binding once its sha256 is in `docs/preregistration.md`.
- `discovery/` is the sealed, token-efficient sidecar that evolves a new `score()` (Phase 3, optional).
- `docs/PHASES.md` says what runs in each phase and what is still to build.
- `.claude/skills/hub-autoresearch/` holds the rules for agents working in this repo.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install sentence-transformers datasets numpy scipy scikit-learn pandas pyyaml pytest optuna
.venv\Scripts\python -m pytest -q tests
.venv\Scripts\python scripts\run_grid.py configs\pilot.yaml
```
