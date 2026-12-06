"""One isolated, tool-less, history-less `claude -p` call. Used by the definitions drafter and
the discovery driver.

Isolation matters for cost. A plain `claude -p --tools "" --system-prompt X` call still loaded
~161k tokens of user context (CLAUDE.md, skills, MCP tool schemas, memory) and cost $0.65 for
a one-line answer on Sonnet (measured 2026-12-01). With the flags below, run from an empty
working directory, the same call is ~1k tokens. A guard aborts if context leaks back in.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

MAX_CONTEXT_TOKENS = 20_000
_EMPTY_CWD = Path(tempfile.gettempdir()) / "hubopt_claude_empty_cwd"


def claude_call(prompt: str, model: str, system: str, max_budget_usd: float = 0.25,
                effort: str = "low", timeout: int = 600) -> dict:
    """Returns {"text", "cost_usd", "input_tokens", "output_tokens", "context_tokens", "error"}."""
    _EMPTY_CWD.mkdir(exist_ok=True)
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--tools", "",
           "--no-session-persistence", "--system-prompt", system,
           "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
           "--max-budget-usd", str(max_budget_usd), "--effort", effort]
    out = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                         timeout=timeout, cwd=_EMPTY_CWD)
    try:
        j = json.loads(out.stdout)
    except Exception:
        return {"text": "", "cost_usd": 0.0, "error": (out.stderr or out.stdout)[-300:]}
    mu = next(iter(j.get("modelUsage", {}).values()), {})
    ctx = mu.get("inputTokens", 0) + mu.get("cacheCreationInputTokens", 0) + mu.get("cacheReadInputTokens", 0)
    res = {"text": j.get("result", "") or "", "cost_usd": float(j.get("total_cost_usd") or 0.0),
           "input_tokens": mu.get("inputTokens", 0), "output_tokens": mu.get("outputTokens", 0),
           "context_tokens": ctx, "error": j.get("errors") if j.get("is_error") else None}
    if ctx > MAX_CONTEXT_TOKENS:
        raise RuntimeError(f"context leak: {ctx} tokens in one call (limit {MAX_CONTEXT_TOKENS}); "
                           "check the isolation flags before spending more")
    return res
