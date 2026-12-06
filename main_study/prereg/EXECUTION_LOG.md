# Execution log (confirmatory runs under prereg-v1)

This file is not part of the frozen set. It records how the frozen code was run, so that
a reader can tell execution logistics apart from analysis choices.

- **2026-12-01 12:03.** Started the confirmatory chain (Phase 1 → analysis → Phase 2 → Phase 3 online →
  cold start) as one process per phase.
- **2026-12-01, shortly after 13:40.** Phase 1 died with `MemoryError` after 18 of 96 (dataset × encoder × option text)
  cells, all on CLINC150. The machine was shared with an embedding job and other work, and `run.py`
  holds its rows in memory until the end, so no rows were written. No results were looked at.
- **Restart.** `scripts/run_confirmatory.py` (new, not frozen) runs each frozen script once per encoder
  through its own `--encoders` / `--out` flags and retries a failed encoder. It then merges the parts
  in the single-process row order, and computes verdicts with the frozen scripts' own functions. No frozen
  file was edited. All steps are deterministic (fixed subsets, fixed bootstrap seeds, string-hashed stream
  seeds), so the merged result equals a single-process run.
- **Determinism check.** The 144 CLINC150 per-query correctness arrays written by the crashed run are kept in
  `results/_crash_check/` and compared with the rerun's arrays.
