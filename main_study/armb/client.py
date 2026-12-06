"""HTTP clients for hosted decision models (Arm B). Plain urllib, no SDKs.

Each provider turns (query, [(option_id, description)]) into a request for one `choice` question and parses the
response into {option_id: probability} plus usage. Schemas follow the official docs read on 2026-12-01
(research_notes/arm_b/DESIGN.md section 1); `--probe` checks them against live responses before the full run.
API keys come from the environment or the project's gitignored .env and are never logged.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTIONS = ("Which intent does the user's message express? "
                "Choose the option whose description best matches the message.")
QNAME = "intent"


@dataclass(frozen=True)
class ModelSpec:
    key: str            # short id used in file names
    provider: str       # gemini | openai | openrouter | fake
    model: str          # model id sent in the request
    env: str            # API key variable
    usd_per_m_input: float


MODELS = {
    "gemini": ModelSpec("gemini", "gemini", "gemini-decision-1", "GEMINI_API_KEY", 0.10),
    "openai": ModelSpec("openai", "openai", "gpt-6-luna", "OPENAI_API_KEY", 0.10),
    "jev": ModelSpec("jev", "openrouter", "typesafe/jev-1.14", "OPENROUTER_API_KEY", 0.042),
    "msd": ModelSpec("msd", "openrouter", "microsoft/microsoft-decision-1", "OPENROUTER_API_KEY", 0.042),
}

URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/decisions",
    "openai": "https://api.openai.com/v1/decisions",
    "openrouter": "https://openrouter.ai/api/alpha/decisions",
}


@dataclass
class Result:
    probs: dict[str, float] | None          # option_id -> probability (None if missing)
    input_tokens: int | None = None
    cost_usd: float | None = None
    model_reported: str | None = None
    error: str | None = None
    raw_answer: dict = field(default_factory=dict)


def _dotenv(var: str) -> str | None:
    f = ROOT / ".env"
    if not f.exists():
        return None
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        name, sep, val = line.partition("=")
        if sep and name.strip() == var:
            return val.strip().strip('"').strip("'") or None
    return None


def api_key(var: str) -> str | None:
    return os.environ.get(var) or _dotenv(var)


def _post(url: str, body: dict, headers: dict, tries: int = 7, timeout: int = 90) -> dict:
    data = json.dumps(body).encode()
    last = None
    for attempt in range(tries):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:400]
            last = f"HTTP {e.code}: {msg}"
            if e.code in (408, 409, 425, 429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(min(60, 2 ** attempt + 1))
                continue
            raise RuntimeError(last) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"network: {e}"
            if attempt < tries - 1:
                time.sleep(min(60, 2 ** attempt + 1))
                continue
            raise RuntimeError(last) from None
    raise RuntimeError(last or "unknown error")


def _probs_from(ans) -> dict[str, float] | None:
    """Accept a map {id: p} or a list [{value, probability}] (OpenAI)."""
    p = ans.get("probabilities") if isinstance(ans, dict) else None
    if isinstance(p, dict):
        return {str(k): float(v) for k, v in p.items()}
    if isinstance(p, list):
        return {str(x.get("value")): float(x.get("probability")) for x in p}
    return None


def build_request(spec: ModelSpec, query: str, options: list[tuple[str, str]]) -> tuple[str, dict, dict]:
    key = api_key(spec.env) if spec.provider != "fake" else "fake"
    if not key:
        raise RuntimeError(f"{spec.env} is not set (add it to .env)")
    if spec.provider == "gemini":
        body = {"model": spec.model, "input": query,
                "questions": {QNAME: {"type": "choice", "instructions": INSTRUCTIONS,
                                      "criteria": {i: d for i, d in options}}}}
        return URLS["gemini"], body, {"x-goog-api-key": key}
    if spec.provider == "openai":
        body = {"model": spec.model, "input": query,
                "questions": [{"type": "choice", "name": QNAME, "instructions": INSTRUCTIONS,
                               "choices": [{"value": i, "description": d} for i, d in options]}]}
        return URLS["openai"], body, {"Authorization": f"Bearer {key}"}
    if spec.provider == "openrouter":
        body = {"model": spec.model, "state": query,
                "questions": {QNAME: {"type": "choice", "instructions": INSTRUCTIONS,
                                      "criteria": {i: d for i, d in options}}}}
        return URLS["openrouter"], body, {"Authorization": f"Bearer {key}"}
    raise ValueError(spec.provider)


def parse_response(spec: ModelSpec, resp: dict) -> Result:
    ans = resp.get("answers")
    if isinstance(ans, list):
        ans = next((a for a in ans if a.get("name") == QNAME), ans[0] if ans else None)
    elif isinstance(ans, dict):
        ans = ans.get(QNAME)
    usage = resp.get("usage") or {}
    tok = usage.get("total_input_tokens", usage.get("input_tokens"))
    cost = usage.get("cost") if spec.provider == "openrouter" else None
    if cost is None and tok is not None:
        cost = tok * spec.usd_per_m_input / 1e6
    model_rep = resp.get("model") or spec.model
    if not ans or (isinstance(ans, dict) and ans.get("type") == "refusal"):
        return Result(None, tok, cost, model_rep, error=f"no answer / refusal: {str(ans)[:200]}")
    probs = _probs_from(ans)
    if not probs:
        return Result(None, tok, cost, model_rep, error=f"no probabilities: {str(ans)[:200]}")
    return Result(probs, tok, cost, model_rep,
                  raw_answer={"choice": ans.get("choice"), "confidence": ans.get("confidence")})


def decide(spec: ModelSpec, query: str, options: list[tuple[str, str]], fake=None) -> Result:
    if spec.provider == "fake":
        return fake(query, options)
    url, body, headers = build_request(spec, query, options)
    try:
        resp = _post(url, body, headers)
    except RuntimeError as e:
        return Result(None, error=str(e)[:400])
    return parse_response(spec, resp)
