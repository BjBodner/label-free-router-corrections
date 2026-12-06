"""Vendor adapters for Arm B decision APIs. Importing this module registers them in hubopt.decision_api.

Formats follow the vendors' documentation as read on 2026-12-01 (URLs and verbatim examples in
OneDrive/Papers/hubness/research_notes/api_clients/decision_apis.md).

Option keys. Every adapter sends option i of the SHOWN (seeded, shuffled) order under the neutral key "o{i:03d}", with
the option text as its description. Gemini sorts option keys alphabetically before evaluating, so JSON order alone
cannot move an option; positional keys make the shown position identical on every vendor. Jev and Microsoft document
order effects (Jev "leans toward the option that comes first"), which the per-query shuffle averages out.

No vendor exposes logits, temperature or a seed: each returns normalised probabilities, read back by key.
"""
from __future__ import annotations

import numpy as np

from . import apis
from .decision_api import Provider, Refusal, register


def _keys(k: int) -> list[str]:
    return [f"o{i:03d}" for i in range(k)]


def _from_map(probs: dict, k: int) -> np.ndarray:
    """Probabilities keyed o000..o{k-1}; a missing key counts as 0 (rounded away)."""
    extra = set(probs) - set(_keys(k))
    if extra:
        raise ValueError(f"response has unknown option keys {sorted(extra)[:5]}")
    return np.array([float(probs.get(key, 0.0)) for key in _keys(k)])


def _question(resp: dict, name: str = "intent") -> dict:
    a = resp.get("answers", {})
    a = a.get(name) if isinstance(a, dict) else next((x for x in a if x.get("name") == name), None)
    if a is not None and a.get("type") == "refusal":
        raise Refusal(f"refused question {name!r}: {str(a)[:200]}")
    if a is None:
        raise RuntimeError(f"no answer for question {name!r} in response: {str(resp)[:200]}")
    return a


class GeminiDecision(Provider):
    """POST https://generativelanguage.googleapis.com/v1beta/decisions, header x-goog-api-key. 2-255 options.
    No model version in the response; the request date is kept in the response cache."""
    NAME = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

    def build(self, state, options, instructions):
        return self.URL, {"model": self.spec["model_id"], "input": state, "questions": {"intent": {
            "type": "choice", "instructions": instructions, "criteria": dict(zip(_keys(len(options)), options))}}}

    def headers(self):
        return {"x-goog-api-key": apis.key(self.spec["env"])}

    def parse(self, resp, k):
        return _from_map(_question(resp)["probabilities"], k)

    def used_tokens(self, resp):
        return resp.get("usage", {}).get("total_input_tokens")


class OpenAIDecision(Provider):
    """POST https://api.openai.com/v1/decisions, Bearer key. choices = [{value, description}], 2-255 unique;
    answers come back as an array in question order with probabilities [{value, probability}]."""
    NAME = "openai"
    URL = "https://api.openai.com/v1/decisions"

    def build(self, state, options, instructions):
        return self.URL, {"model": self.spec["model_id"], "input": state, "questions": [{
            "type": "choice", "name": "intent", "instructions": instructions,
            "choices": [{"value": key, "description": o} for key, o in zip(_keys(len(options)), options)]}]}

    def headers(self):
        return {"Authorization": f"Bearer {apis.key(self.spec['env'])}"}

    def parse(self, resp, k):
        return _from_map({d["value"]: d["probability"] for d in _question(resp)["probabilities"]}, k)

    def version(self, resp):
        return resp.get("model")

    def used_tokens(self, resp):
        return resp.get("usage", {}).get("input_tokens")

    def cost(self, resp, est_in_tokens):
        u = resp.get("usage", {})
        if "input_tokens" not in u:
            return super().cost(resp, est_in_tokens)
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
        return ((u["input_tokens"] - cached) * self.spec["usd_per_m_in"] + cached * self.spec["usd_per_m_cached"]) / 1e6


class SystemOne(Provider):
    """TypeSafe System One shape: POST .../v1/systemone with {model, state, questions: {name: {type: choice,
    instructions, criteria: {key: description}}}}. Used by Jev (TypeSafe) and Microsoft-Decision-1 / 1.1 (Foundry).
    Jev reports probabilities to about 2 decimals (3rd-party), so exact zeros and ties occur; sums are renormalised."""
    NAME = "systemone"

    def build(self, state, options, instructions):
        return self.spec["url"](), {"model": self.spec["model_id"](), "state": state, "questions": {"intent": {
            "type": "choice", "instructions": instructions, "criteria": dict(zip(_keys(len(options)), options))}}}

    def headers(self):
        return self.spec["auth"]()

    def parse(self, resp, k):
        pr = _question(resp)["probabilities"]
        if isinstance(pr, list):            # some System One hosts return [{value, probability}]
            pr = {str(x.get("value", x.get("label"))): x["probability"] for x in pr}
        return _from_map(pr, k)

    def version(self, resp):
        return resp.get("model")

    def used_tokens(self, resp):
        return resp.get("usage", {}).get("input_tokens")


class OpenRouterSystemOne(SystemOne):
    """OpenRouter's System One endpoint (same wire as Jev) with no silent fallback to another host, and the served model
    pinned: the response must name the dated canonical slug (or the id sent), else the run stops. Ported from
    decision-levers (jev_prompt_lab/backends/decision_vendors.py, docs read 2026-11-09); billed cost from usage.cost."""
    NAME = "openrouter"

    def build(self, state, options, instructions):
        url, body = super().build(state, options, instructions)
        body["provider"] = {"allow_fallbacks": False}
        return url, body

    def parse(self, resp, k):
        served = str(resp.get("model", ""))
        if served not in {self.spec["pin"], self.spec["model_id"]()}:
            raise RuntimeError(f"pinned {self.spec['pin']}, OpenRouter served {served or '?'}")
        return super().parse(resp, k)

    def version(self, resp):
        return f"{resp.get('model', '')}|{resp.get('provider', '')}"

    def cost(self, resp, est_in_tokens):
        c = (resp.get("usage") or {}).get("cost")
        return float(c) if c is not None else super().cost(resp, est_in_tokens)


def _env_or(name: str, default: str) -> str:
    try:
        return apis.key(name)
    except apis.MissingKey:
        return default


def _ms(deploy_env: str, model: str) -> dict:
    """Microsoft Foundry: endpoint + deployment name from .env; api-key header, or an Entra bearer token if no key."""
    def auth():
        try:
            return {"api-key": apis.key("MS_DECISION_API_KEY")}
        except apis.MissingKey:
            return {"Authorization": f"Bearer {apis.key('MS_DECISION_ENTRA_TOKEN')}"}

    def url():
        try:
            return apis.key("MS_DECISION_ENDPOINT").rstrip("/") + "/providers/microsoft/v1/systemone"
        except apis.MissingKey:          # dry runs need no endpoint; a real call fails later in headers()
            return "https://<MS_DECISION_ENDPOINT>/providers/microsoft/v1/systemone"
    return dict(url=url, model_id=lambda: _env_or(deploy_env, model), auth=auth, env="MS_DECISION_API_KEY")


register("gemini-decision-1", GeminiDecision, model_id="gemini-decision-1", env="GEMINI_API_KEY",
         usd_per_m_in=0.10)
register("openai-decisions", OpenAIDecision, model_id="gpt-6-luna", env="OPENAI_API_KEY",
         usd_per_m_in=0.10, usd_per_m_cached=0.01)
register("jev-1.14", SystemOne, env="TYPESAFE_API_KEY", usd_per_m_in=0.042,
         url=lambda: "https://api.typesafe.ai/v1/systemone", model_id=lambda: "jev-1.14.0",   # pinned, not jev-latest
         auth=lambda: {"Authorization": f"Bearer {apis.key('TYPESAFE_API_KEY')}"})
# Microsoft-Decision-1 (Qwen3.5-9B, Preview, retires 2027-02-04) and its successor 1.1 (Gemma 4 26B-A4B, GA
# 2026-11-18) are different base models; each needs its own Foundry deployment. No official response sample exists,
# so the parser assumes the System One shape: check it on the first real response.
register("ms-decision-1", SystemOne, usd_per_m_in=0.042, **_ms("MS_DECISION_1_DEPLOYMENT", "Microsoft-Decision-1"))
register("ms-decision-1.1", SystemOne, usd_per_m_in=0.042, **_ms("MS_DECISION_1_1_DEPLOYMENT", "Microsoft-Decision-1.1"))

# Perplexity Decisions API (System One wire; unknown top-level fields are rejected; the response echoes the model name
# SENT, so there is no served-version check). Ported from decision-levers (backends/perplexity.py, config.py).
for _k, _m, _usd in [("pplx-decider", "pplx-decider-v1.2", 0.02), ("pplx-decider-flash", "pplx-decider-flash-v1.2", 0.01)]:
    register(_k, SystemOne, env="PERPLEXITY_API_KEY", usd_per_m_in=_usd,
             url=lambda: "https://api.perplexity.ai/v1/decisions", model_id=(lambda m=_m: m),
             auth=lambda: {"Authorization": f"Bearer {apis.key('PERPLEXITY_API_KEY')}"})

# OpenRouter-hosted decision models: one OPENROUTER_API_KEY. Ids, dated pins and prices from OpenRouter's decisions
# catalogue as recorded in decision-levers (model_registry.py, 2026-11-09). Clef-flash answers only on the Alpha endpoint.
_OR = "https://openrouter.ai/api/v1/systemone"
for _k, _id, _pin, _usd, _url in [
        ("or-ms-decision-1", "microsoft/microsoft-decision-1", "microsoft/microsoft-decision-1-20261009", 0.042, _OR),
        ("or-d1-ultra", "liquid/d1-ultra", "liquid/d1-ultra-20261015", 0.042, _OR),
        ("or-jev-1.14", "typesafe/jev-1.14", "typesafe/jev-1.14-20261014", 0.042, _OR),
        ("or-kev-4b", "jaredpalmer/kev-4b", "jaredpalmer/kev-4b-20260924", 0.042, _OR),
        ("or-solar-decide", "upstage/solar-decide", "upstage/solar-decide-20260928", 0.05, _OR),
        ("or-drex-v2", "nace-ai/drex-v2.0", "nace-ai/drex-v2.0-20261009", 0.06, _OR),
        ("or-clef-flash", "cloudflare/clef-flash", "cloudflare/clef-flash", 0.038, "https://openrouter.ai/api/alpha/decisions")]:
    register(_k, OpenRouterSystemOne, env="OPENROUTER_API_KEY", usd_per_m_in=_usd, pin=_pin,
             # Solar Decide's route answered HTTP 422 on 2026-12-02: "150 candidates exceed the 26 single-token labels"
             **({"max_options": 26} if _k == "or-solar-decide" else {}),
             url=(lambda u=_url: u), model_id=(lambda i=_id: i),
             auth=lambda: {"Authorization": f"Bearer {apis.key('OPENROUTER_API_KEY')}"})
