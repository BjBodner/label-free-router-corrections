# Arm B: hub corrections on closed decision models

The design, the H9 decision rule and the follow-up predictions are in
[`research_notes/arm_b/DESIGN.md`](../research_notes/arm_b/DESIGN.md). They are hashed in `prereg/ARMB.sha256`
before any call.

## Keys (in the gitignored `.env` at the repo root)

```
GEMINI_API_KEY=...      # already set (Arm A): gemini-decision-1
OPENAI_API_KEY=...      # already set (Arm A): gpt-6-luna Decisions API
OPENROUTER_API_KEY=...  # NEW: Jev (typesafe/jev-1.14) and Microsoft-Decision-1
```

Gemini and OpenAI need the Decisions API enabled on the account that owns the existing keys.

## Run (repo root, project venv)

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe -m armb.run --dry-run
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe -m armb.run --probe
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe -m armb.run --all
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe -m armb.run --drift
```

```powershell
C:\Users\user\.venvs\hubness\Scripts\python.exe -m armb.analyse
```

**Outputs**
- `results/arm_b/<model>/<cell>.jsonl`: one line per call. Probabilities are keyed by intent name, and each line
  logs the model id, timestamp, tokens and cost.
- `results/arm_b/run_log.jsonl`: spend per batch.
- `results/arm_b/cells.csv` and `results/arm_b/verdicts.json`.

`--all` is resumable: rerunning skips every call that already succeeded.

## Tests (offline, fake API)

```powershell
$env:HF_HUB_OFFLINE='1'; C:\Users\user\.venvs\hubness\Scripts\python.exe -m pytest -q armb/tests
```
