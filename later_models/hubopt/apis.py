"""Shared plumbing for paid APIs (Arm A embedding APIs, Arm B decision APIs). Standard library only.

Every paid call goes through `call()`, which
  1. answers from the on-disk response cache when the identical request was made before (no spend, ever, twice);
  2. otherwise asks the run's `Ledger` whether the call's estimated cost still fits under the run's hard cap
     (`max_usd`, default 0, so nothing is spent unless a budget is passed explicitly);
  3. in dry-run mode stops there and only counts the call;
  4. else POSTs with retries (429 / 5xx, honouring Retry-After), caches the raw response and books its cost.

Keys come from the environment or from `<repo>/.env` (gitignored). They are never written to the cache, the ledger
or any log: the cache key is built from the URL and the JSON body only.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_CACHE = Path(os.environ.get("HUBOPT_API_CACHE", ROOT / "cache" / "api"))
# A re-score that must not reuse earlier responses (docs/wos_rescore_prereg.md) sets HUBOPT_CACHE_EPOCH: its requests
# are cached under "<namespace>__epoch-<value>", so they are new calls. Unset (the default) changes nothing.
CACHE_EPOCH = os.environ.get("HUBOPT_CACHE_EPOCH", "").strip()
_ENV_LOADED = False


class MissingKey(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def load_env(path: Path | None = None) -> None:
    """KEY=VALUE lines from .env into os.environ (existing variables win; '#' lines are ignored)."""
    global _ENV_LOADED
    path = Path(path) if path else ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v
    _ENV_LOADED = True


def key(name: str) -> str:
    if not _ENV_LOADED:
        load_env()
    v = os.environ.get(name, "").strip()
    if not v:
        raise MissingKey(f"{name} is not set. Uncomment its line in {ROOT / '.env'} and paste the key.")
    return v


def est_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English). Used only for pre-call cost caps; the
    ledger books the provider's own usage numbers when the response reports them."""
    return max(1, math.ceil(len(text) / 4))


class Ledger:
    """Hard per-run spend cap plus an append-only spend log, one file per process (cache/api/spend/<time>-<pid>.jsonl):
    on Windows, parallel appends to one shared file interleaved and broke 16 lines on 2026-12-02. The original shared
    log (cache/api/spend.jsonl) is still counted."""

    def __init__(self, max_usd: float = 0.0, label: str = "", dry_run: bool = False):
        self.max_usd, self.label, self.dry_run = float(max_usd), label, dry_run
        self.spent = 0.0                 # booked this run
        self.est_pending = 0.0           # dry run: what the uncached calls would cost
        self.calls = self.cache_hits = self.dry_calls = 0
        self._dry_seen: set[Path] = set()   # a dry run caches nothing, so it must not count one request twice
        self.path = API_CACHE / "spend" / f"{dt.datetime.now():%Y%m%dT%H%M%S}-{__import__('os').getpid()}.jsonl"

    def check(self, est_usd: float) -> None:
        if self.spent + est_usd > self.max_usd + 1e-12:
            raise BudgetExceeded(
                f"{self.label}: next call (~${est_usd:.4f}) would take this run past its cap "
                f"(${self.spent:.4f} spent of ${self.max_usd:g}). Pass a larger --max-usd to continue; "
                "cached responses are reused, so nothing already paid for is bought again.")

    def book(self, usd: float, meta: dict) -> None:
        self.spent += usd
        self.calls += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": dt.datetime.now().isoformat(timespec="seconds"), "label": self.label,
                                "usd": round(usd, 8), **meta}) + "\n")

    @staticmethod
    def total_all_time() -> float:
        """Sum of every booked call; a line damaged by an old interleaved write is skipped (each is ~$0.0001)."""
        tot = 0.0
        for p in [API_CACHE / "spend.jsonl", *sorted((API_CACHE / "spend").glob("*.jsonl"))]:
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    tot += json.loads(line)["usd"]
                except (ValueError, KeyError, TypeError):
                    pass
        return tot

    def summary(self) -> str:
        s = f"{self.label}: {self.calls} paid calls, {self.cache_hits} cache hits, ${self.spent:.4f} spent (cap ${self.max_usd:g})"
        if self.dry_run:
            s += f"; DRY RUN: {self.dry_calls} uncached calls would cost about ${self.est_pending:.4f}"
        return s


def _cache_path(ns: str, url: str, body: dict) -> Path:
    h = hashlib.sha256(json.dumps({"url": url, "body": body}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if CACHE_EPOCH:
        ns = f"{ns}__epoch-{CACHE_EPOCH}"
    return API_CACHE / ns / h[:2] / f"{h}.json"


def post_json(url: str, body: dict, headers: dict, timeout: float = 120, retries: int = 6) -> dict:
    data = json.dumps(body).encode()
    hdr = {"Content-Type": "application/json", **headers}
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=hdr, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:600]
            if e.code in (408, 409, 429, 500, 502, 503, 504) and attempt < retries:
                wait = float(e.headers.get("Retry-After") or 0) or min(60.0, 2 ** attempt + random.random())
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code} from {url.split('?')[0]}: {msg}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                time.sleep(min(60.0, 2 ** attempt + random.random()))
                continue
            raise RuntimeError(f"network error calling {url.split('?')[0]}: {e}") from None
    raise AssertionError("unreachable")


def call(ns: str, url: str, body: dict, headers_fn, est_usd: float, ledger: Ledger, cost_fn=None,
         transport=post_json) -> dict | None:
    """One cached, budget-checked POST. `headers_fn` is called only when a network call is really made (so a dry run
    or a fully cached run needs no key). Returns the parsed response, or None in dry-run mode for an uncached call."""
    p = _cache_path(ns, url, body)
    if p.exists():
        ledger.cache_hits += 1
        return json.loads(p.read_text(encoding="utf-8"))["response"]
    if ledger.dry_run:
        if p in ledger._dry_seen:
            return None
        ledger._dry_seen.add(p)
        ledger.dry_calls += 1
        ledger.est_pending += est_usd
        return None
    ledger.check(est_usd)
    resp = transport(url, body, headers_fn())
    usd = cost_fn(resp) if cost_fn else est_usd
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps({"url": url.split("?")[0], "body": body, "response": resp,
                               "saved": dt.datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, p)
    ledger.book(usd, {"ns": ns, "est_usd": round(est_usd, 8)})
    return resp
