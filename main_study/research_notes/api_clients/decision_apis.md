# Hosted decision-model APIs: integration notes

Compiled 2026-12-01 from public docs (WebSearch + WebFetch; no accounts, no keys, no requests sent).
Rule used: each fact has a URL. **"not found"** means I could not find it on an official page, so treat it as unknown.
"(3rd-party)" marks facts that only came from a non-vendor source.

Caveat on quoting: WebFetch returns pages through a summariser. The JSON examples marked **verbatim** were returned as raw page text (Microsoft Learn pages came back as raw markdown) or were confirmed in a second fetch. The ones marked **schema-derived** follow the documented field names, but may not match the page's exact example values.

---

## Summary table

| | gemini-decision-1 | OpenAI Decisions (gpt-6-luna) | Jev 1.14 (TypeSafe) | Microsoft-Decision-1 / 1.1 (Foundry) |
|---|---|---|---|---|
| Endpoint | `POST https://generativelanguage.googleapis.com/v1beta/decisions` | `POST https://api.openai.com/v1/decisions` (Azure: `https://<res>.openai.azure.com/openai/v1/decisions`) | `POST https://api.typesafe.ai/v1/systemone` | `POST <foundry-resource-endpoint>/providers/microsoft/v1/systemone` |
| Auth header | `x-goog-api-key: $GEMINI_API_KEY` | `Authorization: Bearer $OPENAI_API_KEY` | `Authorization: Bearer $TYPESAFE_API_KEY` | `Authorization: Bearer <Entra token>` (scope `https://cognitiveservices.azure.com/.default`) or `api-key: $AZURE_API_KEY` |
| Model ID to send | `gemini-decision-1` | `gpt-6-luna` (only model) | `jev-1.14.0` (pinned) or `jev-latest` (alias) | your **deployment name** (catalog model `Microsoft-Decision-1` v1 or `Microsoft-Decision-1.1` v1) |
| SDK | `google-genai` "SDK 3.2 or later", `client.decisions.create` (needs `api_version="v1beta"`) | `openai` `client.decisions.create` (Azure doc: `openai>=3.26.0`) | `typesafe-sdk` (latest v0.7.6), `TypeSafeClient(...).system_one(...)` | none; plain REST (+ `azure-identity` for the token) |
| Input field | `input` | `input` | `state` | `state` |
| Question container | `questions`: **map** key→question | `questions`: **array**, each has `name` | `questions`: **map** | `questions`: **map** |
| Choice options | `criteria`: map `{option_id: description}` | `choices`: `[{value, description?}]` | `criteria`: map `{option: description|null}` | `criteria`: map `{option: description}` |
| Max options / question | 2–255 | 2–255 | 1–255 (OpenAPI `maxProperties: 255`) | **not found** |
| Max questions / request | 1–1,000 | 1–400 | not found | not found |
| Context | 262,144 tokens | gpt-6-luna model: 1.05M window, 922K max input (Decisions-specific limit not found) | 64K/request, 32K/question by default; 262K with header | 32,768 (Decision-1); 32,767 (1.1 catalog) |
| Per-option probabilities | `answers.<q>.probabilities` map, sums to 1 | `answers[i].probabilities` array of `{value, probability}` | `answers.<q>.probabilities` map, "sum to 1" | `answers.<q>.probabilities` (shape not documented verbatim) |
| Logits exposed | no (not found) | no (not found) | no (not found) | no (not found) |
| Option order | **keys sorted alphabetically (UTF-8 bytes) before evaluation; JSON order ignored** | not documented | **documented first-position bias** | "Scores can change based on how you ... order questions and options" |
| Temperature / seed params | not found | not found | not found | not found |
| Determinism | not found | not found | not found | Decision-1: "Not fully deterministic" |
| Model version in response | not found (response = `answers` + `usage`) | `model` | `model` (e.g. `jev-1.14.0`) | `model` (underlying model, e.g. `microsoft-decision-1.1`) |
| Usage field | `usage.total_input_tokens`, `input_tokens_by_modality`, `total_output_tokens` (=0), `total_tokens` | `usage.input_tokens`, `.input_tokens_details.cached_tokens`, `.cache_write_tokens`, `output_tokens`, `total_tokens` | `usage.input_tokens`, `usage.output_tokens` (free) | "token usage" (field names not documented) |
| Caching | **not supported** | supported, implicit breakpoint at end of `input` (≥1,024 tokens); questions are outside the prefix | not found | not found |
| Batch API | **not supported** | `/v1/decisions` **not** in the Batch endpoint list | not found | not found |
| Price (input / 1M) | $0.10, output $0 | $0.10, cached $0.01, output $0 | $0.042, output free | $0.042 (blogs); official pricing page shows "$-" for Decision-1 |
| Status | launched 2026-11-11, `v1beta` | GA 2026-10-22 | Jev 1.14 released 2026-10-14 | Decision-1: **Preview, retires 2027-02-04**; 1.1: GA 2026-11-18 |

---

## 1. Google `gemini-decision-1` (Gemini Decisions API)

**Primary sources**
- API doc: https://aistudio.google.com/docs/decisions-api (the old `ai.google.dev/gemini-api/docs/decisions` 301-redirects to `aistudio.google.com/docs/decisions`, which returned 404. The `decisions-api` path is the live page.)
- Launch blog (2026-11-11): https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/
- Rate limits: https://aistudio.google.com/docs/rate-limits
- Pricing: https://aistudio.google.com/docs/pricing

**Endpoint and auth** ([decisions-api](https://aistudio.google.com/docs/decisions-api))
- `POST https://generativelanguage.googleapis.com/v1beta/decisions`, `Content-Type: application/json`
- Header `x-goog-api-key: $GEMINI_API_KEY`. The env var is `GEMINI_API_KEY`.
- SDK: the page says "Requires SDK 3.2 or later (`pip install -U google-genai` or `npm install @google/genai@latest`)". Python: `genai.Client(http_options={"api_version": "v1beta"})`, then `client.decisions.create(model=..., input=..., questions=...)`. JS: `ai.decisions.create` with `apiVersion: "v1beta"`.
- Model ID: `gemini-decision-1`. No snapshot or revision IDs found.
- Vertex AI / Google Cloud: "coming soon" ([blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/)).

**Request** ([decisions-api](https://aistudio.google.com/docs/decisions-api))
- `model` (string), `input` (string | Content | Content[], must not be empty; uses the same Content block format as the Interactions API), `questions` (map, 1–1,000 entries; keys match `[A-Za-z0-9_-]+`, max 64 chars).
- Question: `type` ∈ {`noul`, `choice`, `score`}, `instructions` (text only), `criteria`.
  - `choice.criteria`: object mapping **option IDs → descriptions** (empty string allowed). **2–255 options**; option keys are 1–128 chars.
  - `score.criteria`: ordered array of non-empty level descriptions, 2–255 (2–10 recommended).
  - `noul.criteria` (optional): `{true_description, false_description}`.
- Media blocks: `text`, `image`, `audio`, `video`, `document`; `resolution` ∈ {low, medium, high, ultra_high}; inline limit 100 MB (50 MB PDF).
- Temperature, calibration, seed: **not found**. The page's request fields are only `model`, `input`, `questions`.
- Context: **262,144 tokens** across the shared input and all questions. (The blog says "256K", and its latency section mentions "16K"; the API doc figure is the one to trust.)

**Response** ([decisions-api](https://aistudio.google.com/docs/decisions-api))
- `answers`: map keyed by your question keys.
  - choice: `choice` (top option), `probabilities` (map option→prob), `confidence`.
  - score: `score` (probability-weighted mean of 0-based level indices), `legend`, `probabilities`, `confidence`.
  - noul: `noul` (P(yes), **clamped to 0.01–0.99**), `confidence`.
- Normalisation: choice and score probabilities **sum to 1**. Confidence = the top outcome's probability, or `max(noul, 1−noul)`.
- Ordering: "Before evaluation, the API sorts option keys alphabetically in UTF-8 byte order." Key order in your JSON does not change positions. "exact probability ties break to the alphabetically first key." The response map order is not specified. Read the probabilities by key.
- `usage`: `total_input_tokens`, `input_tokens_by_modality[] {modality, tokens}`, `total_output_tokens` (always 0), `total_tokens`.
- Model version or revision field in the response: **not found**.
- Errors: HTTP 400 with an `error {code, message}` object, for safety blocks and limit violations.

**Position bias / determinism**
- Shuffling the JSON order of options is a **no-op**, because the server re-sorts the keys. To vary or test position, you have to change the **key names** (for example, opaque or random IDs). A bias note beyond the sorting rule: **not found**.
- Seed or determinism statements: **not found**.

**Rate limits, batch, caching, pricing**
- Rate limits per project for Gemini Decision 1 ([rate-limits](https://aistudio.google.com/docs/rate-limits)): Free 200 RPM / 50,000 TPM / 10,000 RPD; Tier 1 1,500 / 1,000,000 / 50,000; Tier 2 5,000 / 4,000,000 / unlimited; Tier 3 15,000 / 10,000,000 / unlimited. RPD resets at midnight Pacific.
- Batch API: **not supported** ([rate-limits](https://aistudio.google.com/docs/rate-limits), [pricing](https://aistudio.google.com/docs/pricing)).
- Context caching: **not supported**. "Repeated input across requests counts in full" ([decisions-api](https://aistudio.google.com/docs/decisions-api); the pricing page shows caching "Not available"). Shuffling therefore cannot break a cache, because there isn't one.
- Pricing ([pricing](https://aistudio.google.com/docs/pricing)): paid input **$0.10 / 1M** (text, image, video, audio, PDF); output not applicable (0 tokens); a free tier exists. Shared input is billed once per request, and each question adds its own tokens ([blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/)).

**Example request (verbatim REST from the API doc)**
```bash
curl -X POST "https://generativelanguage.googleapis.com/v1beta/decisions" \
  -H "x-goog-api-key: $GEMINI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"gemini-decision-1","input":"Order #1042 arrived with a cracked lid.",
       "questions":{"department":{"type":"choice","instructions":"Which team should handle this?",
         "criteria":{"billing":"Payments and refunds.","shipping":"Delivery problems.","other":""}}}}'
```
(Condensed to the choice question. The doc's example also includes a `noul` and a `score` question.)

**Example response (schema-derived; only the `is_damaged` fragment was confirmed verbatim: `"is_damaged": { "type": "noul", "noul": 0.99, "confidence": 0.99 }`)**
```json
{"answers":{"department":{"type":"choice","choice":"shipping",
   "probabilities":{"billing":0.02,"other":0.01,"shipping":0.97},"confidence":0.97}},
 "usage":{"total_input_tokens":120,"input_tokens_by_modality":[{"modality":"text","tokens":120}],
   "total_output_tokens":0,"total_tokens":120}}
```

---

## 2. OpenAI Decisions API (`gpt-6-luna`)

**Primary sources**
- Guide: https://developers.openai.com/api/docs/guides/decisions (markdown: https://developers.openai.com/api/docs/guides/decisions.md)
- API reference: https://developers.openai.com/api/reference/resources/decisions/methods/create/
- Announcement (GA 2026-10-22): https://openai.com/index/decisions-api/
- Model page: https://developers.openai.com/api/docs/models/gpt-6-luna
- Batch guide: https://developers.openai.com/api/docs/guides/batch
- Azure variant: https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/decisions

**Endpoint and auth**
- `POST /v1/decisions` (base `https://api.openai.com`). Header `Authorization: Bearer $OPENAI_API_KEY`. The env var is `OPENAI_API_KEY` ([guide](https://developers.openai.com/api/docs/guides/decisions.md)).
- SDK: Python and TS `client.decisions.create(...)`; Go `client.Decisions.New`; Java `client.decisions().create`; C# `DecisionsClient.CreateDecisionAsync` ([guide](https://developers.openai.com/api/docs/guides/decisions.md)). The OpenAI docs give no minimum SDK version (**not found**). Azure Learn requires **`openai>=3.26.0`** (Python), `openai@>=7.30.0` (JS), and OpenAI .NET 2.15.0 ([Azure how-to](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/decisions)).
- Model ID: **`gpt-6-luna`**, "the only currently supported model". It is the only listed snapshot ([model page](https://developers.openai.com/api/docs/models/gpt-6-luna)).
- Azure: `POST https://<resource>.openai.azure.com/openai/v1/decisions`, header `api-key: $AZURE_OPENAI_API_KEY` (or Entra ID). `model` is your **deployment name**. No `api-version` query is used (it is a v1 path). The rollout excludes East US 2 ([Azure how-to](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/decisions)).

**Request** ([reference](https://developers.openai.com/api/reference/resources/decisions/methods/create/))
- `model` (required), `input` (required: a string up to 10,485,760 chars, or an ordered array of up to 131,072 items: messages, function or custom tool calls and outputs), `questions` (required array, **1–400**).
- Question types:
  - `predicate`: `instructions`, optional `name`.
  - `choice`: `instructions`, `choices` = **2–255 unique** objects `{value: string|boolean, description?}` (not plain strings), optional `name`.
  - `score`: `instructions`, `levels` = 2–10 objects `{label, description?}`, ordered low→high.
- `instructions`: a string, or an array of 1–16,384 `input_text` / `input_image` parts.
- Optional: `prompt_cache_key` (≤64 chars), `prompt_cache_options {mode: implicit|explicit, ttl: "30m"}`, `safety_identifier` (≤128 chars). Content parts can carry `prompt_cache_breakpoint`.
- Temperature, seed, calibration params: **not found** (they are not in the reference).
- Context: the model page gives a 1,050,000 window and 922,000 max input; >272K input tokens costs 2× input ([model page](https://developers.openai.com/api/docs/models/gpt-6-luna)). A Decisions-specific limit is **not found**.

**Response** ([reference](https://developers.openai.com/api/reference/resources/decisions/methods/create/))
- `answers`: array **in question order**. Each item has `type` and `name`.
  - predicate: `probability`.
  - choice: `choice` (string|bool), `confidence`, `probabilities: [{value, probability}]`.
  - score: `score`, `confidence`, `probabilities: [{value(int index), label, probability}]`.
  - `refusal`: `{name, type:"refusal"}`, applies to one question only.
- `model` (string). `usage`: `input_tokens`, `output_tokens`, `total_tokens`, `input_tokens_details {cached_tokens, cache_write_tokens}`, `output_tokens_details {reasoning_tokens}`.
- Normalisation: not stated explicitly. The examples sum to 1. Order of `probabilities`: the examples list choices in the order supplied, but no rule is stated (**not found**). Match by `value`.
- Confidence formula: **not found**. (In the Azure example, top prob 0.95 gives confidence 0.93, so it is not simply p_max.)

**Position bias / determinism**: no statement on choice order, position bias, seed or determinism (**not found**) ([guide](https://developers.openai.com/api/docs/guides/decisions.md), [announcement](https://openai.com/index/decisions-api/)).

**Rate limits, batch, caching, pricing**
- Rate limits: the gpt-6-luna model page lists Build 5,000 RPM / 2M TPM; Launch 10,000 / 10M; Grow 30,000 / 180M ([model page](https://developers.openai.com/api/docs/models/gpt-6-luna)). Whether `/v1/decisions` shares these limits is **not found**. That page's endpoint table does not list `v1/decisions`.
- Batch: `/v1/decisions` is **not** among the Batch API endpoints ([batch guide](https://developers.openai.com/api/docs/guides/batch)).
- Caching: there is an implicit breakpoint at the end of the shared `input`, and the reusable prefix must be ≥1,024 tokens. "Question content, including question images, is outside the reusable prefix" ([guide](https://developers.openai.com/api/docs/guides/decisions.md)). Shuffling `choices` therefore should not affect cache hits on `input`. This is my inference; the docs do not state it.
- Pricing: input **$0.10 / 1M**, cached input **$0.01 / 1M**, no output charge ([announcement](https://openai.com/index/decisions-api/)). Cache writes are billed at the gpt-6-luna rate, $0.125 / 1M ([model page](https://developers.openai.com/api/docs/models/gpt-6-luna)). Regional (+10%) and long-context multipliers apply.
- Usage reporting: `GET /v1/organization/usage/decisions` (admin key) ([guide](https://developers.openai.com/api/docs/guides/decisions.md)).

**Example request (verbatim, from Azure Learn REST tab; the OpenAI body is identical, with Bearer auth)**
```bash
curl -X POST https://YOUR-RESOURCE-NAME.openai.azure.com/openai/v1/decisions \
  -H "Content-Type: application/json" -H "api-key: $AZURE_OPENAI_API_KEY" \
  -d '{"model":"gpt-6-luna","input":"I was charged twice for my order.",
       "questions":[{"type":"choice","name":"department",
         "instructions":"Which department should handle this complaint?",
         "choices":[{"value":"billing","description":"Payments and refunds."},
                    {"value":"technical","description":"Product problems."},
                    {"value":"shipping","description":"Delivery and tracking."},
                    {"value":"other","description":"All other requests."}]}]}'
```
**Example answer (verbatim, "illustrative", [Azure how-to](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/decisions))**
```json
{"type":"choice","name":"department","choice":"billing",
 "probabilities":[{"value":"billing","probability":0.95},{"value":"technical","probability":0.02},
                  {"value":"shipping","probability":0.01},{"value":"other","probability":0.02}],
 "confidence":0.93}
```
Full-response envelope (verbatim, predicate example, same page): `{"model":"<model>","answers":[{"type":"predicate","name":"refund_requested","probability":0.95}],"usage":{"input_tokens":162,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},"output_tokens":0,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":162}}`

---

## 3. Jev 1.14 (TypeSafe)

**Primary sources (official TypeSafe docs exist)**
- Quickstart: https://docs.typesafe.ai/introduction/quickstart
- Endpoint reference: https://docs.typesafe.ai/api/system-one.md
- OpenAPI: https://api.typesafe.ai/openapi.json (info.version 0.2.0)
- Models / pricing / context: https://docs.typesafe.ai/models
- Choice primitive: https://docs.typesafe.ai/primitives/choice
- Limits and errors: https://docs.typesafe.ai/api/errors.md
- Known limitations: https://docs.typesafe.ai/model-jaggedness.md
- Confidence: https://docs.typesafe.ai/confidence.md
- Python SDK changelog: https://docs.typesafe.ai/sdk/python/changelog.md

**Endpoint and auth** ([quickstart](https://docs.typesafe.ai/introduction/quickstart))
- `POST https://api.typesafe.ai/v1/systemone`. Header `Authorization: Bearer $TYPESAFE_API_KEY`. The env var is **`TYPESAFE_API_KEY`**.
- `GET /v1/models` lists models with `name`, `description`, `release_date` ([OpenAPI](https://api.typesafe.ai/openapi.json)).
- SDK: Python `typesafe-sdk` (`pip install typesafe-sdk`), `TypeSafeClient(model=...)`, `.system_one(state=..., questions=...)`, with question classes `Noul`, `Choice`. Latest version is **v0.7.6 (2026-11-25)** ([changelog](https://docs.typesafe.ai/sdk/python/changelog.md)). JS: `@typesafe-ai/sdk`, `client.systemOne`.
- Model IDs ([models](https://docs.typesafe.ai/models)): pinned **`jev-1.14.0`** (released 2026-10-14) and `jev-1.13.0`. Aliases `jev-latest` and `jev-preview` both currently point to 1.14.0. "To keep results stable, send a versioned ID." Note: `typesafe/jev-1.14` is an aggregator-style ID from AIMLAPI/OpenRouter (3rd-party), not the TypeSafe ID.

**Request** ([system-one](https://docs.typesafe.ai/api/system-one.md), [OpenAPI](https://api.typesafe.ai/openapi.json))
- `model` (required), `state` (required; string | object | array), `questions` (required map, ≥1), `assets` (optional images, needs the header `TypeSafe-Danger-Zone-Images: true`).
- choice: `instructions` + `criteria` = map option→description (description may be null), **min 1, max 255** (`maxProperties: 255`).
- score: `criteria` ordered array of 1–10 items. noul: optional `criteria {true, false}`. box: image localisation (1.14 only).
- **The OpenAPI spec defines no temperature, seed or other sampling properties.**
- Max questions per request, key pattern: **not found**. Body ≤32 MiB, gzip/zstd accepted, nesting ≤64 ([errors](https://docs.typesafe.ai/api/errors.md)).
- Context: 64K tokens per request and 32K per question by default. The header `TypeSafe-Danger-Zone-Long-Context: true` raises both to 262K ("slower and less accurate") ([models](https://docs.typesafe.ai/models)). Overflow gives 400 `max_tokens_exceeded` ([errors](https://docs.typesafe.ai/api/errors.md)).

**Response**
- `model` (the versioned ID that answered, e.g. `jev-1.14.0`) ([models](https://docs.typesafe.ai/models)). (The system-one reference example shows `"jev-latest"` here, while the quickstart shows `"jev-1.14.0"`. The docs are inconsistent; log the field either way.)
- `answers.<q>`: choice → `choice`, `confidence`, `probabilities` (map option→prob). "The sum of all values is 1" ([choice](https://docs.typesafe.ai/primitives/choice)); "summing to about 1" ([system-one](https://docs.typesafe.ai/api/system-one.md)).
- `usage`: `input_tokens` (billed), `output_tokens` (free) ([OpenAPI](https://api.typesafe.ai/openapi.json)).
- Confidence (choice) = (p_max − 1/n)/(1 − 1/n). Noul returns no confidence ([confidence](https://docs.typesafe.ai/confidence.md)).
- Probability precision: not on the official pages. A 3rd-party arXiv paper reports 2 decimals for hosted Jev (https://arxiv.org/pdf/2611.03759) (3rd-party). The documented examples (1.0/0.0, 0.15/0.8/0.05) are consistent with coarse rounding. **Plan for ties and zeros.**
- Order of keys in `probabilities`: **not found**.

**Position bias / determinism**
- Official: "the order of a Choice's options can affect the answer, and Jev leans toward the option that comes first". It suggests reordering to check consistency ([model-jaggedness](https://docs.typesafe.ai/model-jaggedness.md)). **Map order in your JSON matters.**
- Seed or determinism: **not found** in the official API docs. The self-consistency cookbook adds a per-request `uid` to `state` so "no cache along the way can hand back an earlier answer" (https://docs.typesafe.ai/cookbooks/consistency_choice_cookbook.md). That implies identical requests might be served from a cache somewhere; the mechanism is not documented.

**Rate limits, batch, caching, pricing**
- Rate limits: per organisation, in tokens/s and requests/s, shown in the developer console. **No public numbers.** Over the limit you get 429 (SDKs retry, respecting `retry-after`). 529 means overloaded ([models](https://docs.typesafe.ai/models), [errors](https://docs.typesafe.ai/api/errors.md)).
- Batch or async endpoint: **not found**. Many questions per call are evaluated in parallel (https://docs.typesafe.ai/patterns/fan-out.md). The Python SDK has an async client.
- Prompt caching: **not found**.
- Pricing: **$0.042 / 1M input** ("$42 per Btok"), output free, and long context costs the same ([models](https://docs.typesafe.ai/models)). This confirms the reported price.

**Open replicas (secondary evidence only)**
- github.com/jaredpalmer/kev: Kev serves `POST /v1/systemone`, "matches TypeSafe's System One" so the TypeSafe SDK can point at it. Choice has 1–255 options. It notes "Changing option order can change an answer". It ships a fitted calibration temperature (`KEV_TEMPERATURE=1.0` gives raw probabilities) and a Kev-only `/v1/systemone/permute` endpoint. None of this documents Jev's hosted internals.
- github.com/alanhuangyoo/OpenJev (`wev-ai`): same request shape (`state`, `questions` with `type/instructions/criteria`). It does not expose logits; options are scored by a pointer head. The README says it was never compared against Jev (no API access).

**Example request (verbatim, [system-one](https://docs.typesafe.ai/api/system-one.md), choice part merged into the documented body)**
```json
{"model":"jev-latest",
 "state":"I was charged twice for my subscription this month. Please refund the extra charge.",
 "questions":{"tone":{"type":"choice","instructions":"What is the tone of this message?",
   "criteria":{"angry":"An upset or hostile message","calm":"A neutral or polite message",
               "excited":"An enthusiastic or eager message"}}}}
```
**Example response (verbatim, same page)**
```json
{"model":"jev-latest",
 "answers":{"tone":{"type":"choice","choice":"calm","confidence":0.7,
   "probabilities":{"angry":0.15,"calm":0.8,"excited":0.05}}},
 "usage":{"input_tokens":120,"output_tokens":12}}
```

---

## 4. Microsoft-Decision-1 (and its successor 1.1), Microsoft Foundry

**Important version note**
- **Microsoft-Decision-1** (v1): Qwen3.5-9B base, **Preview**, **retirement 2027-02-04**, no replacement listed ([retirement schedule](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule); [catalog](https://ai.azure.com/catalog/models/Microsoft-Decision-1); [intro blog 2026-10-09](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/introducing-microsoft-decision-1-in-microsoft-foundry-for-decision-and-classific/4562742)).
- **Microsoft-Decision-1.1** (v1): **GA 2026-11-18**, **Gemma 4 26B-A4B base** (not Qwen), more than 2× faster, accepts images ([1.1 blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/introducing-microsoft-decision-1-1-build-faster-more-efficient-ai-applications-w/4573877); [1.1 catalog](https://ai.azure.com/catalog/models/Microsoft-Decision-1.1)).
- The main how-to now documents 1.1, and both use the same endpoint and body: https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision

**Endpoint and auth** ([how-to](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision))
- `POST <your-foundry-resource-endpoint>/providers/microsoft/v1/systemone`. The resource endpoint looks like `https://<resource-name>.services.ai.azure.com`; use the resource endpoint, not the project endpoint ([judge how-to](https://learn.microsoft.com/en-us/azure/foundry/observability/how-to/decision-model-judge)). **No `api-version` query parameter** appears in the docs.
- Auth: `Authorization: Bearer <token>`, where the token comes from `az account get-access-token --resource https://cognitiveservices.azure.com` or `DefaultAzureCredential().get_token("https://cognitiveservices.azure.com/.default")`; **or** the header `api-key: $AZURE_API_KEY`.
- Env vars used in the docs: `AZURE_ENDPOINT`, `DEPLOYMENT_NAME` (the judge page uses `DECISION_DEPLOYMENT_NAME`), `AZURE_API_KEY`, `AZURE_ENTRA_TOKEN`.
- `model` in the body = **your deployment name**. The response `model` = the underlying model (e.g. `microsoft-decision-1.1`).
- Deploy: `az cognitiveservices account deployment create ... --model-name "Microsoft-Decision-1" | "Microsoft-Decision-1.1" --model-format Microsoft --model-version "1" --sku-name GlobalStandard|DataZoneStandard`.
- SDK: no dedicated SDK; the docs use plain `urllib` + `azure-identity`. (Evaluation-judge use goes through `azure-ai-evaluation>=1.18.11` with `{"type":"decision",...}` and is **Decision-1 only**; 1.1 is unsupported as a judge ([judge how-to](https://learn.microsoft.com/en-us/azure/foundry/observability/how-to/decision-model-judge)).)

**Request** ([how-to](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision))
- `model`, `state` (text or JSON), `questions` (map name→question), optional `assets` (1.1 images: base64 PNG/JPEG referenced as `image:<name>`).
- choice: `instructions` + `criteria` map option→description. noul: optional `criteria {true, false}`. score: `criteria` ordered array low→high.
- The docs say the request pattern is "similar to a system-one API", and it uses the same path and field names as TypeSafe's `/v1/systemone`.
- Max options per choice, max questions: **not found**.
- Temperature, seed, calibration params: **not found**.
- Context: **32,768 tokens** for Decision-1 ([catalog](https://ai.azure.com/catalog/models/Microsoft-Decision-1); [judge how-to](https://learn.microsoft.com/en-us/azure/foundry/observability/how-to/decision-model-judge): overflow gives a `context_window_exceeded` error). 1.1 catalog: 32,767 ([1.1 catalog](https://ai.azure.com/catalog/models/Microsoft-Decision-1.1)).

**Response**
- Documented in prose: an `answers` object keyed by question name, the deployed model name, and token usage. Choice returns "one selected option and the probability for each option". Noul is read as `answers.<q>.noul`. The sample code reads `answers.team.type == "choice"` and `answers.team.choice` ([how-to](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)).
- **No verbatim response JSON on official pages.** The exact names of the `probabilities`, `confidence` and `usage` fields are **not documented**. The 1.1 blog's code reads `probabilities` ([1.1 blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/introducing-microsoft-decision-1-1-build-faster-more-efficient-ai-applications-w/4573877)). Assume the TypeSafe System One shape (`probabilities` map, `confidence`, `usage.input_tokens/output_tokens`), but parse defensively and capture a real response first.
- The 1.1 blog says noul probabilities should not be normalised (across nouls).

**Position bias / determinism**
- "Scores can change based on how you phrase or order questions and options." Best practice: "Consider randomizing option order, and test whether changing the order affects results" ([how-to](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)).
- Decision-1 is "Not fully deterministic. A small number of results can change when you run the same evaluation again." Also, older eval SDKs "could send an evaluator's inputs to the model in a different order ... which can change results" ([judge how-to](https://learn.microsoft.com/en-us/azure/foundry/observability/how-to/decision-model-judge)).

**Rate limits, batch, caching, pricing**
- Microsoft-Decision-1.1 quotas (subscription tier → TPM / RPM): T1 2.16M / 2,160; T2 4.50M / 4,500; T3 6.00M / 6,000; T4 9.00M / 9,000; T5 10.20M / 10,200; T6 15.00M / 15,000 ([quotas](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/quotas-limits)). Decision-1 specific quota: **not found**. It probably falls under "Rest of models: 400,000 TPM, 1,000 RPM, 300 concurrent" on the same page, but that is unconfirmed.
- 429 → retry with backoff using `Retry-After`.
- Batch: **not found**. Caching: **not found**.
- Pricing: Decision-1 is **$0.042 / 1M input** (US and EU Datazones), output N/A ([intro blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/introducing-microsoft-decision-1-in-microsoft-foundry-for-decision-and-classific/4562742)). The official pricing page shows "Microsoft-Decision-1 | $- | N/A | N/A" (no number) (https://azure.microsoft.com/pricing/details/ai-foundry-models/microsoft/). 1.1 is $0.042 Global Standard, $0.046 US DZ, $0.050 EU and APAC DZ, with output included ([1.1 blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/introducing-microsoft-decision-1-1-build-faster-more-efficient-ai-applications-w/4573877)).

**Example request (verbatim, [how-to](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision))**
```bash
curl "$AZURE_ENDPOINT/providers/microsoft/v1/systemone" \
  -H "Content-Type: application/json" -H "Authorization: Bearer $AZURE_ENTRA_TOKEN" \
  -d '{"model":"'"$DEPLOYMENT_NAME"'","state":"The API returns 500 on every call.",
       "questions":{"team":{"type":"choice","instructions":"Which team should handle this ticket?",
         "criteria":{"billing":"Charges, invoices, and refunds",
                     "engineering":"Bugs, errors, and outages",
                     "support":"How-to and account questions"}}}}'
```
**Example response: not shown on any official page (not found).**

---

## Client-design implications

1. **Option-ID mapping differs.** Gemini, Jev and Microsoft key options by **map key**. OpenAI uses `choices[].value` in an array. Keep an internal `option_id → text` table and send the text as the description, so key strings stay neutral.
2. **Order manipulation.**
   - Gemini ignores JSON order (it sorts by key bytes). To permute positions, permute the key **names**, e.g. zero-padded random IDs like `o_017`.
   - Jev and Microsoft have documented order effects. Send the permuted map order (Python dicts keep insertion order) and log the order you sent.
   - OpenAI: undocumented, so send the permuted array order and log it.
3. **No temperature or seed anywhere.** Every API returns normalised probabilities only, with no logits. To get pseudo-logits, use `log(p)`, but expect clamping (Gemini noul 0.01–0.99) and coarse rounding (Jev reported 2 dp, 3rd-party). Exact zeros need an epsilon.
4. **Log `model`** from OpenAI, Jev and Microsoft. Gemini returns no version field, so log the request date.
5. **Batching** means many questions per call, which share one input (Gemini ≤1,000, OpenAI ≤400). None of the four offers an async Batch API for decisions (Gemini and OpenAI explicitly do not; Jev and Microsoft: not found).
6. **Caching**: only OpenAI caches, and only the `input` prefix; questions and choices sit outside it.

## Blockers / open items
- **Microsoft-Decision-1 (Qwen3.5-9B) is Preview and retires 2027-02-04.** Its successor 1.1 has a **different base model (Gemma 4 26B-A4B)**. Decide which one the study means, and finish any Decision-1 runs before February 2027.
- Microsoft: no official response JSON, max-options cap or Decision-1 quota table. Capture one real response before freezing the parser.
- OpenAI: no stated SDK minimum on openai.com (the Azure doc says Python `openai>=3.26.0`), no Decisions-specific rate limits, no confidence formula.
- Gemini: the meaning of "SDK 3.2 or later" is ambiguous (package version unclear). The endpoint is `v1beta`.
- Jev: no public rate-limit numbers, no stated max questions per request, probability precision not officially stated.
