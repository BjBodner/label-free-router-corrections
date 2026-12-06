"""Arm B: closed decision-model APIs (one probability per option, no vectors), behind the same interface as
`hubopt.decision.PointerModel`, so scripts/run_decision.py and scripts/analyze_decision.py treat them alike.

    m = APIDecisionModel("gemini-decision-1", ledger=Ledger(max_usd=2, label="gemini clinc150"))
    z = m.score_shuffled(state, options, seed)   # log-probabilities in canonical option order (T = 1)

Design (proposal, Arm B): every query sees all K options in a seeded per-query shuffled order, undone before saving,
so position effects average out instead of looking like hubs. A provider adapter only has to (a) build one request
for (state, instructions, shown options) and (b) read the per-option probabilities back in shown order. Everything
else (shuffle, cache, spend cap, dry run, version logging) lives here and in hubopt/apis.py.

K above a provider's per-question cap raises: chunking changes the task, so it would need its own pre-registered
design (backlog K3).
"""
from __future__ import annotations

import numpy as np

from . import apis
from .decision import INSTRUCTIONS


class Refusal(RuntimeError):
    """The API declined to answer one query (e.g. OpenAI on the bare utterance "approved"). The runner records the
    query as an abstention (a NaN row); the analysis leaves it out of the bank and scores it wrong for every
    correction, so paired gains are unaffected."""


class Provider:
    """One vendor's request/response format. Subclasses set NAME and implement build() and parse()."""
    NAME = "base"
    MAX_OPTIONS = 255

    def __init__(self, spec: dict):
        self.spec = spec

    def build(self, state: str, options: list[str], instructions: str) -> tuple[str, dict]:
        """-> (url, json body). No secrets in either: they go in headers()."""
        raise NotImplementedError

    def headers(self) -> dict:
        raise NotImplementedError

    def parse(self, resp: dict, k: int) -> np.ndarray:
        """-> probabilities (k,) for the options in the order they were SHOWN."""
        raise NotImplementedError

    def version(self, resp: dict) -> str | None:
        return None

    def cost(self, resp: dict, est_in_tokens: int) -> float:
        """USD for one response: provider-reported input tokens if present, else the estimate."""
        used = self.used_tokens(resp)
        return (used if used is not None else est_in_tokens) * self.spec["usd_per_m_in"] / 1e6

    def used_tokens(self, resp: dict) -> int | None:
        return None


class MockProvider(Provider):
    """Offline stand-in for tests and dry runs of the plumbing. Probabilities depend on option TEXT only (character
    trigram overlap with the state) plus a fixed boost for options whose text contains `hub_word`, so a correct
    un-shuffle gives seed-independent canonical scores and the corrections have a hub to find."""
    NAME = "mock"

    def build(self, state, options, instructions):
        return "mock://decide", {"model": self.spec["model_id"], "state": state, "instructions": instructions,
                                 "options": list(options)}

    def headers(self):
        return {}

    def parse(self, resp, k):
        p = np.asarray(resp["probs"], float)
        assert p.shape == (k,)
        return p

    def used_tokens(self, resp):
        return resp.get("usage", {}).get("input_tokens")

    def version(self, resp):
        return resp.get("model_version")

    @staticmethod
    def transport(hub_word: str = "balance"):
        def tri(s):
            s = f"  {s.lower()} "
            return {s[i:i + 3] for i in range(len(s) - 2)}

        def fake(url, body, headers):
            st = tri(body["state"])
            s = np.array([len(st & tri(o)) / (1 + len(tri(o))) * 8 + (1.5 if hub_word in o else 0.0)
                          for o in body["options"]])
            p = np.exp(s - s.max())
            p /= p.sum()
            return {"probs": p.tolist(), "model_version": "mock-1",
                    "usage": {"input_tokens": sum(apis.est_tokens(o) for o in body["options"]) + apis.est_tokens(body["state"])}}
        return fake


PROVIDERS: dict[str, type[Provider]] = {"mock": MockProvider}

# Registry of Arm B API models. Prices are USD per 1M input tokens from reports/K1000 models datasets and costs.md
# (checked 2026-12-01); output is not billed or is negligible for one probability vector. Adapters for the real
# vendors are added in hubopt/decision_providers.py once their documented formats are confirmed.
API_DECISION: dict[str, dict] = {
    "mock-decision": dict(provider="mock", model_id="mock-decision", usd_per_m_in=0.10, env=None),
}


def register(key: str, provider: type[Provider], **spec) -> None:
    PROVIDERS[provider.NAME] = provider
    API_DECISION[key] = dict(provider=provider.NAME, **spec)


class APIDecisionModel:
    """Drop-in for PointerModel: .T, .revision, .score_shuffled(). Returns None per query in dry-run mode."""

    def __init__(self, key: str, ledger: apis.Ledger, transport=None):
        if key not in API_DECISION:
            from . import decision_providers  # noqa: F401  (registers the real vendors)
        if key not in API_DECISION:
            raise KeyError(f"unknown decision model {key!r}; API models: {sorted(API_DECISION)}")
        spec = API_DECISION[key]
        self.key, self.spec, self.ledger = key, spec, ledger
        self.p = PROVIDERS[spec["provider"]](spec)
        self.transport = transport or (MockProvider.transport() if spec["provider"] == "mock" else apis.post_json)
        self.T = 1.0                         # z = log p, so softmax(z / 1) gives back the API's probabilities
        mid = spec["model_id"]
        self.revision = mid() if callable(mid) else mid   # replaced by the version the API reports, if it reports one
        self.versions: set[str] = set()

    def logits(self, state: str, options: list[str], instructions: str = INSTRUCTIONS) -> np.ndarray | None:
        k = len(options)
        cap = self.spec.get("max_options", self.p.MAX_OPTIONS)
        if k > cap:
            raise ValueError(f"{self.key} takes at most {cap} options per question; got {k}. "
                             "Chunking is not part of the pre-registered Arm B design (backlog K3).")
        url, body = self.p.build(state, options, instructions)
        est_in = apis.est_tokens(state) + apis.est_tokens(instructions) + sum(apis.est_tokens(o) + 8 for o in options)   # +8: key, JSON; calibrated on live calls 2026-12-01
        est_usd = est_in * self.spec["usd_per_m_in"] / 1e6
        resp = apis.call(f"decision/{self.key}", url, body, self.p.headers, est_usd, self.ledger,
                         cost_fn=lambda r: self.p.cost(r, est_in), transport=self.transport)
        if resp is None:
            return None
        v = self.p.version(resp)
        if v:
            self.versions.add(v)
            self.revision = v if len(self.versions) == 1 else "+".join(sorted(self.versions))
        p = self.p.parse(resp, k)
        # vendors round (Jev to ~2 decimals), so the sum can drift from 1; anything far off is a parsing error
        if not (np.all(np.isfinite(p)) and np.all(p >= 0) and 0.5 < p.sum() < 1.5):
            raise ValueError(f"{self.key}: response is not a probability vector over the {k} options (sum {p.sum():.4f})")
        return np.log(np.clip(p / p.sum(), 1e-12, None))

    def score_shuffled(self, state: str, options: list[str], seed: int) -> np.ndarray | None:
        perm = np.random.default_rng(seed).permutation(len(options))
        z = self.logits(state, [options[i] for i in perm])
        if z is None:
            return None
        out = np.empty(len(options))
        out[perm] = z
        return out
