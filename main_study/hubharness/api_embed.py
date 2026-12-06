"""Arm A: closed embedding APIs (OpenAI, Gemini) over plain HTTPS (stdlib only).

Keys come from the environment or the gitignored .env (OPENAI_API_KEY, GEMINI_API_KEY) and are never
written to disk or logs. Every call appends one line to results/arm_a/costs.jsonl with
the model id, date, number of texts, tokens (reported by the API where it reports them,
otherwise estimated) and the list price in force, so the paper can state cost and date.

Prices are list prices checked on 2026-12-01 (standard, not batch):
  OpenAI text-embedding-3-large  $0.13 / 1M tokens   (developers.openai.com/api/docs/pricing)
  OpenAI text-embedding-3-small  $0.02 / 1M tokens
  Google gemini-embedding-2      $0.20 / 1M tokens   (aistudio.google.com/docs/pricing)
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COST_LOG = ROOT / "results" / "arm_a" / "costs.jsonl"
PRICE_PER_M = {"text-embedding-3-large": 0.13, "text-embedding-3-small": 0.02,
               "gemini-embedding-2": 0.20}
BATCH = {"openai": 512, "gemini": 100}
OPENAI_URL = "https://api.openai.com/v1/embeddings"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:batchEmbedContents"


def estimate_tokens(texts: list[str]) -> int:
    """Rough count for budgeting (about 1.3 BPE tokens per whitespace word, at least 1 per text)."""
    return int(sum(max(1, round(1.3 * len(t.split()))) for t in texts))


def _post(url: str, body: dict, headers: dict, tries: int = 8) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(tries):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(min(60, 2 ** attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code} from {url.split('?')[0]}: {msg}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt < tries - 1:
                time.sleep(min(60, 2 ** attempt + 1))
                continue
            raise


def _dotenv(var: str) -> str | None:
    """Read VAR=value from the project's .env (gitignored). Values are never logged."""
    f = ROOT / ".env"
    if not f.exists():
        return None
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        name, sep, val = line.partition("=")
        if sep and name.strip() == var:
            return val.strip().strip('"').strip("'") or None
    return None


def _key(var: str) -> str:
    k = os.environ.get(var) or _dotenv(var)
    if not k and os.name == "nt":   # set with [Environment]::SetEnvironmentVariable(..., 'User') after this process started
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
                k = winreg.QueryValueEx(h, var)[0]
        except OSError:
            k = None
    if not k:
        raise RuntimeError(f"{var} is not set; Arm A needs it in the environment")
    return k


def _openai(model: str, texts: list[str]) -> tuple[np.ndarray, int]:
    key, out, tokens = _key("OPENAI_API_KEY"), [], 0
    for i in range(0, len(texts), BATCH["openai"]):
        chunk = texts[i:i + BATCH["openai"]]
        r = _post(OPENAI_URL, {"model": model, "input": chunk, "encoding_format": "float"},
                  {"Authorization": f"Bearer {key}"})
        rows = sorted(r["data"], key=lambda d: d["index"])
        out += [d["embedding"] for d in rows]
        tokens += int(r.get("usage", {}).get("prompt_tokens", 0))
    return np.asarray(out, dtype=np.float32), tokens


def _gemini(model: str, texts: list[str]) -> tuple[np.ndarray, int]:
    key, out = _key("GEMINI_API_KEY"), []
    url = GEMINI_URL.format(m=model)
    for i in range(0, len(texts), BATCH["gemini"]):
        chunk = texts[i:i + BATCH["gemini"]]
        body = {"requests": [{"model": f"models/{model}", "content": {"parts": [{"text": t}]}}
                             for t in chunk]}
        r = _post(url, body, {"x-goog-api-key": key})
        out += [e["values"] for e in r["embeddings"]]
    return np.asarray(out, dtype=np.float32), 0   # batchEmbedContents reports no token usage


def embed_api(provider: str, model: str, texts: list[str], tag: str) -> np.ndarray:
    """Embed `texts` (prefixes already applied) and return L2-normalised float32."""
    if any(not t.strip() for t in texts):
        raise ValueError(f"{tag}: empty text in an API batch")
    t0 = time.time()
    X, tokens = (_openai if provider == "openai" else _gemini)(model, texts)
    if len(X) != len(texts):
        raise RuntimeError(f"{tag}: got {len(X)} embeddings for {len(texts)} texts")
    X /= np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    est = estimate_tokens(texts)
    used = tokens or est
    COST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with COST_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "provider": provider,
                            "model": model, "tag": tag, "n": len(texts), "dim": int(X.shape[1]),
                            "tokens": used, "tokens_reported": bool(tokens),
                            "price_per_m": PRICE_PER_M.get(model),
                            "usd": round(used * PRICE_PER_M.get(model, 0) / 1e6, 6),
                            "seconds": round(time.time() - t0, 1)}) + "\n")
    return X
