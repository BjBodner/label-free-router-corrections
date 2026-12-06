# Closed embedding APIs: integration notes (OpenAI, Gemini, Voyage, Cohere)

Compiled 2026-12-01 from official documentation fetched that day. Every fact cites its source URL. "Not found" means the official docs fetched did not state it. Some facts come from third-party sites; those are marked **(3rd-party)**. No accounts were created and no API calls were made, so none of this has been checked empirically yet. See "Things to verify with a first live call" at the end.

Use case: short texts (5–30 tokens, user utterances, plus intent names and short definitions), embedded once and cached.

---

## Summary table

| | OpenAI | Google Gemini | Voyage AI | Cohere |
|---|---|---|---|---|
| Model IDs | `text-embedding-3-small`, `text-embedding-3-large` (nothing newer found) | `gemini-embedding-2` (Stable) | `voyage-4-large`, `voyage-4-lite` (also `voyage-4`) | `embed-v5.0-pro`, `embed-v5.0-fast` |
| Endpoint | `POST https://api.openai.com/v1/embeddings` | `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent` / `:batchEmbedContents` | `POST https://api.voyageai.com/v1/embeddings` | `POST https://api.cohere.com/v2/embed` |
| Auth header | `Authorization: Bearer $OPENAI_API_KEY` | `x-goog-api-key: $GEMINI_API_KEY` | `Authorization: Bearer $VOYAGE_API_KEY` | `Authorization: Bearer <key>` |
| SDK env var | `OPENAI_API_KEY` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` (GOOGLE wins if both set) | `VOYAGE_API_KEY` | `CO_API_KEY` (`COHERE_API_KEY` not documented) |
| Python SDK | `openai` 3.62.2, `client.embeddings.create` | `google-genai` 3.6.1, `client.models.embed_content` | `voyageai` 0.6.0, `vo.embed` | `cohere` 7.3.2, `cohere.ClientV2().embed` |
| Input field | `input` (str or list) | `contents` (SDK) / `requests[].content.parts[].text` (REST) | `input` (REST) / `texts` (SDK) | `texts` (or `inputs`) |
| Max items / request | 2048 | not stated (legacy docs: 100) | 1,000 | 96 |
| Max tokens / item | 8192 | 8,192 (silently truncated) | 32,000 | 128k context |
| Max tokens / request | 300,000 | not stated | 120K (4-large), 1M (4-lite) | not stated |
| Query/doc switch | none | **no `task_type`**: prompt prefixes in the text, e.g. `task: classification \| query: {content}` | `input_type` = `query` / `document` / null | `input_type` = `search_query` / `search_document` / `classification` / `clustering` / `image` (**required**) |
| Dim param, default | `dimensions`; 1536 (small), 3072 (large) | `output_dimensionality`; 3072 (128–3072; rec. 768/1536/3072) | `output_dimension`; 1024 (256/512/1024/2048) | `output_dimension`; 2048 (256/512/768/1024/1536/2048) |
| Output dtypes | `float`, `base64` | float only (not found otherwise) | `float`, `int8`, `uint8`, `binary`, `ubinary` (+ `encoding_format: base64`) | `float`, `int8`, `uint8`, `binary`, `ubinary`, `base64` |
| L2-normalised? | Yes ("normalized to length 1") | Yes at 3072, and auto-normalised when truncated | Yes ("normalized to length 1") | **Not stated** (docs compute full cosine) |
| Vectors at | `data[i].embedding` (+ `index`) | `embeddings[i].values` | `data[i].embedding` (+ `index`); SDK `.embeddings` | `embeddings.float[i]` |
| Order guarantee | `index` field per item | "same order as provided" (batchEmbedContents) | `index` field per item | not explicit (one entry per input) |
| Usage field | `usage.prompt_tokens`, `usage.total_tokens` | `usageMetadata.promptTokenCount` | `usage.total_tokens` | `meta.billed_units.input_tokens` |
| Model version field | `model` (echo; one snapshot only) | not found | `model` (echo) | `meta.api_version` (API version, not model) |
| Price / 1M text tokens | $0.02 (small), $0.13 (large) | $0.20 (paid), free tier available | $0.12 (4-large), $0.02 (4-lite); 200M free tokens each | $0.12 (Pro), $0.08 (Fast) |
| Batch / async | Batch API, 50% off, 24h window | Batch API (`asyncBatchEmbedContent`), 50% off ($0.10) | Batch API, 33% off, 12h window (Public Preview) | Embed Jobs: docs say "v3.0 models only"; no discount found |
| Rate limits | Tier 1 ("Build"): 5,000 RPM / 1M TPM | shown only in AI Studio | 4-large 3M TPM / 2000 RPM; 4-lite 16M TPM / 2000 RPM (Basic and Tier 1) | 2,000 inputs/min (trial and prod); trial keys limited to 1,000 calls/month |

---

## 1. OpenAI: `text-embedding-3-small`, `text-embedding-3-large`

### Is anything newer?
No. The create-embedding API reference enumerates only `text-embedding-ada-002`, `text-embedding-3-small`, `text-embedding-3-large` (https://developers.openai.com/api/reference/resources/embeddings/methods/create). The pricing page lists only those three embedding models (https://developers.openai.com/api/docs/pricing). The embeddings guide calls the `-3` models the current third generation and names no newer model (https://developers.openai.com/api/docs/guides/embeddings). Each model page lists a single snapshot equal to the alias (`text-embedding-3-small`, `text-embedding-3-large`), so there are no dated snapshot IDs to pin (https://developers.openai.com/api/docs/models/text-embedding-3-small, https://developers.openai.com/api/docs/models/text-embedding-3-large). Third-party 2026 comparisons agree that nothing new has shipped since Jan 2024 **(3rd-party)**: https://reintech.io/blog/embedding-models-comparison-2026-openai-cohere-voyage-bge.

### Endpoint, SDK, auth
- `POST https://api.openai.com/v1/embeddings` (https://developers.openai.com/api/reference/resources/embeddings/methods/create)
- Header `Authorization: Bearer $OPENAI_API_KEY`, plus `Content-Type: application/json` (same URL).
- Python SDK: `openai` 3.62.2 on PyPI (dated 2026-12-02 on PyPI, so probably a UTC timestamp), Python ≥ 3.10. Call `OpenAI().embeddings.create(input=..., model=...)` (https://pypi.org/project/openai/, https://developers.openai.com/api/docs/guides/embeddings). The SDK reads `OPENAI_API_KEY` (https://pypi.org/project/openai/).

### Request fields (https://developers.openai.com/api/reference/resources/embeddings/methods/create)
- `input`: a string, a list of strings, or token arrays. **Max 8192 tokens per input.** No empty strings. Arrays may hold 1 to **2048 items**. **Total ≤ 300,000 tokens summed across inputs per request.**
- `model` (required).
- `dimensions` (int ≥ 1, optional; `text-embedding-3` and later only).
- `encoding_format`: `float` (default) or `base64`.
- `user` (optional).
- Query/document distinction: **none.**
- Default dimensions: 1536 for small, 3072 for large (https://developers.openai.com/api/docs/guides/embeddings).
- Tokenizer: `cl100k_base` (https://developers.openai.com/api/docs/guides/embeddings).

### Normalisation
"OpenAI embeddings are normalized to length 1" (FAQ, https://developers.openai.com/api/docs/guides/embeddings). The guide says to re-normalise only if you shorten vectors **manually**. With the `dimensions` API parameter the docs do not say explicitly, though the reference example's 3-d output `[0.267, 0.535, 0.802]` has unit norm (https://developers.openai.com/api/reference/resources/embeddings/methods/create).

### Response (https://developers.openai.com/api/reference/resources/embeddings/methods/create)
```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "embedding": [0.26726124, 0.53452248, 0.80178373], "index": 0}
  ],
  "model": "text-embedding-3-small",
  "usage": {"prompt_tokens": 2, "total_tokens": 2}
}
```
- Vectors are at `data[i].embedding`. `index` gives each item's position in the input list. **Sort by `index` rather than assuming order.**
- Usage: `usage.prompt_tokens`, `usage.total_tokens`. Version field: `model` only.

### Example request (same URL)
```bash
curl https://api.openai.com/v1/embeddings \
  -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": "Hello world", "model": "text-embedding-3-small", "encoding_format": "float", "dimensions": 3}'
```

### Rate limits, batch, price
- Default per-model rate limits, identical for small and large (https://developers.openai.com/api/docs/models/text-embedding-3-small, https://developers.openai.com/api/docs/models/text-embedding-3-large):

  | Tier | RPM | TPM | Batch queue |
  |---|---|---|---|
  | Free | 100 (2,000 RPD) | 40,000 | – |
  | Build | 5,000 | 1,000,000 | 20,000,000 |
  | Launch | 10,000 | 5,000,000 | 500,000,000 |
  | Grow | 10,000 | 10,000,000 | 4,000,000,000 |

- Price per 1M tokens: $0.02 (small), $0.13 (large), $0.10 (ada-002) (https://developers.openai.com/api/docs/pricing).
- Batch API: "50% cost discount", `/v1/embeddings` supported, 24h completion window, up to 50,000 requests per batch, 200 MB input file, and "a maximum of 50,000 embedding inputs across all requests in the batch" (https://developers.openai.com/api/docs/guides/batch). Each JSONL line is `{"custom_id", "method", "url", "body"}`. The pricing page does not list a separate batch price for embeddings.

---

## 2. Google `gemini-embedding-2` (Gemini Developer API)

Note: `ai.google.dev/gemini-api/docs/*` now 301-redirects to `aistudio.google.com/docs/*`.

### Status
- Model code `gemini-embedding-2`, "Stable", latest update "April 2026". Input 8,192 tokens. Output dims 128–3072, recommended 768, 1536 or 3072. Accepts text, image, video, audio and PDF (https://aistudio.google.com/docs/models/gemini-embedding-2).
- Only `gemini-embedding-2` and `gemini-embedding-001` are listed on the embeddings guide (https://aistudio.google.com/docs/embeddings). A separate `gemini-embedding-2-preview` page exists (https://ai.google.dev/gemini-api/docs/models/gemini-embedding-2-preview). Use the stable ID.
- The Gemini Developer API works, so Vertex is not required. Vertex (now "Gemini Enterprise Agent Platform") also hosts it (https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/text-embeddings-api).

### Endpoint, SDK, auth
- `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent` for one input, and `...:batchEmbedContents` for several separate inputs in one call (https://aistudio.google.com/docs/embeddings, https://aistudio.google.com/api-reference/embeddings/batch-embed-contents).
- Header `x-goog-api-key: $GEMINI_API_KEY` (https://aistudio.google.com/docs/embeddings, https://aistudio.google.com/docs/api-key).
- Env var: the SDK reads `GEMINI_API_KEY` or `GOOGLE_API_KEY`, and "If both are set, `GOOGLE_API_KEY` takes precedence" (https://aistudio.google.com/docs/api-key, https://pypi.org/project/google-genai/).
- Python SDK: `google-genai` 3.6.1 (2026-11-18), Python ≥ 3.11. Call `genai.Client().models.embed_content(model=, contents=, config=types.EmbedContentConfig(...))` (https://pypi.org/project/google-genai/, https://aistudio.google.com/docs/embeddings).

### Request fields
- REST `batchEmbedContents` body: `requests[]`, where each item is `{"model": "models/gemini-embedding-2", "content": {"parts": [{"text": ...}]}, "embedContentConfig": {...}}`. Each request's model must match the URL model. **A maximum count is not stated** in current docs (https://aistudio.google.com/api-reference/embeddings/batch-embed-contents). Legacy docs said 100 texts (https://ai.google.dev/api/python/google/ai/generativelanguage/BatchEmbedTextRequest), so cap client batches at 100 until tested.
- `EmbedContentConfig` fields: `taskType`, `title`, `outputDimensionality` ("excessive values ... are truncated from the end"), `autoTruncate`, `documentOcr`, `audioTrackExtraction` (https://aistudio.google.com/api-reference/embeddings/batch-embed-contents).
- **Gotcha 1 (aggregation):** "Adding multiple inputs directly to the `contents` parameter produces one aggregated embedding for all inputs." To get one vector per text, wrap each text in its own `types.Content(...)`, or use REST `batchEmbedContents` (https://aistudio.google.com/docs/embeddings).
- **Gotcha 2 (no `task_type`):** the embeddings guide says `task_type` cannot be used with `gemini-embedding-2`, only with `gemini-embedding-001`. Instead, put the task in the text (https://aistudio.google.com/docs/embeddings). The API reference still lists `taskType` generically, and the older Vertex page lists task types for v2. Treat the AI Studio guide as authoritative.
  - Retrieval queries: `task: search result | query: {content}` (also `question answering`, `fact checking`, `code retrieval`).
  - Retrieval documents: `title: {title} | text: {content}` (`title: none` if there is no title).
  - Symmetric tasks (same format for both sides): `task: classification | query: {content}`, `task: clustering | query: {content}`, `task: sentence similarity | query: {content}`.
  - For our study: utterance→intent matching could use either `search result` (asymmetric) or `classification` / `sentence similarity` (symmetric). Pre-register the choice.
- Token limit: "The overall maximum input tokens limit is 8192 tokens", and "The system silently truncates inputs that exceed this limit" (https://aistudio.google.com/docs/embeddings).
- Default dimension 3072 (https://aistudio.google.com/docs/embeddings).
- Output dtype: only float `values` are documented. Other dtypes: not found.

### Normalisation
The 3072-dim default is normalised, and "Gemini Embedding 2 also auto-normalizes truncated dimensions (e.g., 768, 1536)". Only `gemini-embedding-001` needs manual normalisation (https://aistudio.google.com/docs/embeddings).

### Response
- `embedContent` returns `embedding.values` plus `usageMetadata` (https://aistudio.google.com/api-reference/embeddings).
- `batchEmbedContents` returns `embeddings[]` (each `{values, shape}`), "in the same order as provided in the batch request", plus `usageMetadata.promptTokenCount` and `promptTokenDetails[].{modality, tokenCount}` (https://aistudio.google.com/api-reference/embeddings/batch-embed-contents).
- Python: `result.embeddings[i].values` (https://aistudio.google.com/docs/embeddings).
- Model version field: not found. No example response JSON is shown in the docs.

### Example (Python, from https://aistudio.google.com/docs/embeddings)
```python
from google import genai
from google.genai import types
client = genai.Client()
result = client.models.embed_content(
    model="gemini-embedding-2",
    contents="What is the meaning of life?",
    config=types.EmbedContentConfig(output_dimensionality=768),
)
[embedding_obj] = result.embeddings
print(len(embedding_obj.values))  # 768
```
For separate vectors, pass `contents=[types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]` (pattern from the same page).

### Rate limits, batch, price
- RPM/TPM/RPD are not published. The docs say they "can be viewed in Google AI Studio". Batch enqueued tokens for "Gemini Embedding": Tier 1 500,000; Tier 2 5,000,000; Tier 3 10,000,000 (https://aistudio.google.com/docs/rate-limits).
- Price per 1M tokens for `gemini-embedding-2` (https://aistudio.google.com/docs/pricing):
  - Text: $0.20 standard paid; $0.10 batch paid; free tier "Free of charge"; batch not available on the free tier.
  - Image: $0.45. Audio: $6.50. Video: $12.00.
  - **The free tier's data is used to improve products ("Yes"); the paid tier's is not.** For a research dataset, use a paid-tier key.
- Batch API: `POST /v1beta/models/{model}:asyncBatchEmbedContent`, which creates `batches/{id}` with states PENDING → SUCCEEDED, FAILED, CANCELLED or EXPIRED (https://aistudio.google.com/api-reference/embeddings). Docs give "50% of the default Embedding price" (https://aistudio.google.com/docs/embeddings).

---

## 3. Voyage AI: `voyage-4-large`, `voyage-4-lite`

### Endpoint, SDK, auth
- `POST https://api.voyageai.com/v1/embeddings`, header `Authorization: Bearer $VOYAGE_API_KEY` (https://docs.voyageai.com/reference/embeddings-api).
- Python SDK: `voyageai` 0.6.0 (2026-11-10), Python ≥ 3.9 and < 3.15 (https://pypi.org/project/voyageai/). Call `voyageai.Client().embed(texts, model, input_type=None, truncation=None, output_dimension=None, output_dtype="float")`. The client reads `VOYAGE_API_KEY` (https://docs.voyageai.com/docs/embeddings).

### Models (https://docs.voyageai.com/docs/embeddings)
- `voyage-4-large` (best quality), `voyage-4`, `voyage-4-lite` (latency and cost). All have a 32,000-token context and dims 1024 (default), 256, 512 or 2048.
- "4-series models are compatible with each other", meaning a shared embedding space.

### Request fields (https://docs.voyageai.com/reference/embeddings-api)
- `input`: a string or list. **≤ 1,000 items.** Total tokens per request: **120K for `voyage-4-large`**, 320K for `voyage-4`, **1M for `voyage-4-lite`**.
- `model`.
- `input_type`: `null` (default), `query` or `document`. Voyage prepends "Represent the query for retrieving supporting documents: " or "Represent the document for retrieval: ". Vectors with and without `input_type` are compatible (https://docs.voyageai.com/docs/embeddings).
- `truncation`: default `true`. If `false`, over-length inputs raise an error.
- `output_dimension`: 2048, 1024 (default), 512 or 256.
- `output_dtype`: `float` (default), `int8`, `uint8`, `binary`, `ubinary`. Binary types are bit-packed, 1/8 of the dimension.
- `encoding_format`: `null` or `base64` (Base64-encoded NumPy array).

### Normalisation
"Voyage AI embeddings are normalized to length 1" (https://docs.voyageai.com/docs/faq). The FAQ does not say explicitly whether this holds at reduced `output_dimension`. Verify with a test call.

### Response (https://docs.voyageai.com/reference/embeddings-api)
```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "embedding": [-0.016709786, 0.026996311, "..."], "index": 0},
    {"object": "embedding", "embedding": [0.003613521, 0.026428301, "..."], "index": 1}
  ],
  "model": "voyage-4-large",
  "usage": {"total_tokens": 8}
}
```
- `index` is the position in the input list. Usage is `usage.total_tokens`. The SDK returns `EmbeddingsObject.embeddings` and `.total_tokens` (https://docs.voyageai.com/docs/embeddings).
- Model version field: `model` echo only.

### Example request (https://docs.voyageai.com/docs/embeddings)
```bash
curl https://api.voyageai.com/v1/embeddings -H "Content-Type: application/json" \
  -H "Authorization: Bearer $VOYAGE_API_KEY" \
  -d '{"input": ["Sample text 1", "Sample text 2"], "model": "voyage-4-large", "input_type": "document"}'
```

### Rate limits, batch, price
- Rate limits (https://docs.voyageai.com/docs/rate-limits). Tier 2 = 2× Tier 1 and Tier 3 = 3× Tier 1. Tier 1 requires a payment method.

  | Model | Basic / Tier 1 |
  |---|---|
  | `voyage-4-large` | 3M TPM / 2000 RPM |
  | `voyage-4-lite` | 16M TPM / 2000 RPM |

- Price per 1M tokens: `voyage-4-large` $0.12, `voyage-4` $0.06, `voyage-4-lite` $0.02. **200M free tokens per 4-series model** (https://docs.voyageai.com/docs/pricing).
- Batch API: "33% discount", 12-hour window, `/v1/embeddings` supported, ≤ 100K inputs per batch, ≤ 100 in-flight jobs and ≤ 1B tokens in flight. The flow is `POST /v1/files` (purpose=batch), then `POST /v1/batches`, with JSONL lines `{"custom_id": ..., "body": {"input": [...]}}`. The Batch API is in **Public Preview**, and "Free token credits do not apply to Batch API usage" (https://docs.voyageai.com/docs/batch-inference, https://docs.voyageai.com/docs/pricing).
- Data: users can opt out of Voyage storing and training on their data. This needs an org Admin with a payment method, and cannot be reversed from the dashboard (https://docs.voyageai.com/docs/faq).

---

## 4. Cohere Embed 5: `embed-v5.0-pro`, `embed-v5.0-fast`

### Model IDs and release
- Exact IDs are `embed-v5.0-pro` and `embed-v5.0-fast` (https://docs.cohere.com/changelog/embed-v5, https://docs.cohere.com/docs/cohere-embed).
- The blog post is dated "Sep 30, 2026" (https://cohere.com/blog/embed-5).
- Pro and Fast share an embedding space; Cohere recommends indexing with Pro and querying with Fast. Pro has about 2.4B parameters and Fast about 1B. Both have a 128k context and support 100+ languages (https://docs.cohere.com/docs/cohere-embed).
- Azure catalogue names such as `cohere-embed-5-pro` are platform-specific **(3rd-party)**: https://cloudprice.net/models/cohere-embed-5-pro.

### Endpoint, SDK, auth
- `POST https://api.cohere.com/v2/embed`, header `Authorization: Bearer <token>`, optional `X-Client-Name` (https://docs.cohere.com/reference/embed).
- Python SDK: `cohere` 7.3.2 (2026-11-19), Python ≥ 3.10 (https://pypi.org/project/cohere/).
- Env var: the README documents **`CO_API_KEY`**. `COHERE_API_KEY` is not mentioned (https://pypi.org/project/cohere/). The README's env-var tip refers to `cohere.Client()`, and the docs pass `api_key=` explicitly to `ClientV2` (https://docs.cohere.com/docs/embeddings). The safe choice is `cohere.ClientV2(api_key=os.environ["CO_API_KEY"])`.

### Request fields (https://docs.cohere.com/reference/embed)
- `model` (required).
- `input_type`: **required for v3+**. Values: `search_document`, `search_query`, `classification`, `clustering`, `image`.
- `texts`: **≤ 96 per call.**
- `inputs`: ≤ 96 per call, mixed text and image, 20 MB payload.
- `max_tokens`: per-input truncation.
- `truncate`: `NONE`, `START` or `END` (default `END`).
- `output_dimension`: v4+ only.
- `embedding_types`: default `["float"]`; also `int8`, `uint8`, `binary`, `ubinary`, `base64`.
- `priority`: int, default 0.
- Dimensions: 256, 512, 768, 1024, 1536, **2048 (default)** for both v5 models (https://docs.cohere.com/docs/cohere-embed).
- Max tokens per request: not found. Context per input is 128k.

### Normalisation
**Not stated** in Cohere's docs. The official examples compute the full cosine, `dot/(‖a‖‖b‖)` (https://docs.cohere.com/docs/embeddings, https://cohere.com/blog/embed-5). L2-normalise client-side and record the raw norms.

### Response (https://docs.cohere.com/reference/embed)
- `id`.
- `embeddings`: an object keyed by type, e.g. `embeddings.float`, with **one array per input**. An ordering guarantee is not stated explicitly.
- `texts`: echoes the inputs. Use it to assert alignment.
- `meta.api_version`, `meta.billed_units.input_tokens`, `meta.tokens`, `meta.cached_tokens`, `meta.warnings`.
- Model version field: not found beyond the `api_version` of the API itself.
- The reference example response for `embed-v5.0-fast` shows `meta.api_version.is_experimental: true` and an experimental-version warning. Log `meta.warnings`.
- Python attribute: the docs use `res.embeddings.float` for text and `.float_` in a mixed-input example (https://docs.cohere.com/docs/embeddings). Read it defensively, e.g. `getattr(e, "float_", None) or e.float`.

### Example request (https://docs.cohere.com/reference/embed)
```json
POST https://api.cohere.com/v2/embed
{"model": "embed-v5.0-fast", "input_type": "search_document", "texts": ["hello", "goodbye"], "embedding_types": ["float"]}
```
Python (https://docs.cohere.com/docs/embeddings):
```python
co = cohere.ClientV2(api_key=...)
res = co.embed(texts=phrases, model="embed-v5.0-pro", input_type="search_query",
               output_dimension=1024, embedding_types=["float"])
vecs = res.embeddings.float
```

### Rate limits, batch, price
- Rate limits: Embed 2,000 inputs/min (trial and production); Embed (images) 5/min trial and 400/min production; EmbedJob 5 req/min trial and 50 req/min production. **"Trial keys ... are limited to 1,000 API calls a month"** (https://docs.cohere.com/docs/rate-limits). Trial keys are also "not permitted to be used for production or commercial purposes" (https://cohere.com/pricing).
- Price per 1M tokens (https://cohere.com/blog/embed-5):
  - Pro: $0.12 text, $0.40 image.
  - Fast: $0.08 text, $0.40 image.
  - The cohere.com/pricing page fetched did not show embed prices.
- Batch: Embed Jobs (`POST https://api.cohere.ai/v2/datasets`, then `POST https://api.cohere.ai/v2/embed-jobs`). The docs say "The Embed Jobs API is only compatible with our embed v3.0 models" (https://docs.cohere.com/docs/embed-jobs-api), and the models table lists Embed Jobs only for v3 models (https://docs.cohere.com/docs/cohere-embed). The Embed 5 blog says "Batch embedding is available" (https://cohere.com/blog/embed-5). This contradiction is unresolved. No batch discount was found.

---

## Client-design implications for the hubness study

1. **Cache key** should include provider, model ID, input_type or task prefix string, output dimension, dtype, SDK version, request date, and the response `model` or `api_version` field. Only OpenAI, Voyage and Cohere echo something, and no provider exposes a dated model snapshot, so silent backend updates cannot be detected from responses. Store a small fixed "canary" set and re-embed it periodically to detect drift.
2. **Query/document asymmetry differs by provider.**
   - OpenAI: none.
   - Voyage: `query` / `document` / null.
   - Cohere: required `input_type` (`classification` / `clustering` / `search_*`).
   - Gemini 2: textual prefixes.
   
   Pre-register the mapping: for example utterances as query and intents as document, or a symmetric condition across all four.
3. **Normalisation:** OpenAI, Voyage and Gemini 2 state unit norm. Cohere does not. Always L2-normalise after caching raw vectors, and log the raw norms.
4. **Batch sizes for short texts:** OpenAI 2048, Voyage 1000, Cohere 96, Gemini ≤ 100 (assumed). Token caps will not bind at 5–30 tokens per item.
5. **Gemini aggregation trap:** passing a list of strings to `contents` may return a single aggregated vector. Use per-item `Content` objects or REST `batchEmbedContents`, and assert `len(embeddings) == len(inputs)`.

## Blockers / open questions
- **Cohere trial key:** 1,000 calls/month and no commercial use. Research-scale caching needs a production key. Embed Jobs (async batch) may not support v5.
- **Gemini:** a free-tier key lets Google use the data for product improvement, so use a paid key. Per-model RPM/TPM are only visible in AI Studio. The `batchEmbedContents` max is undocumented.
- **Cohere normalisation** and **Gemini output ordering in SDK multi-`Content` calls** are undocumented. Verify on a first call.
- `openai` PyPI shows 3.62.2 dated 2026-12-02, one day ahead of the fetch date, likely a UTC timestamp. Pin the exact versions used.

## Things to verify with a first live call (not done; no accounts created)
- Norms at reduced dims for each provider.
- Cohere default dimension of 2048 when `output_dimension` is omitted.
- The Gemini `batchEmbedContents` item cap.
- Whether `gemini-embedding-2` rejects or ignores `taskType`.
- Determinism: embed the same text twice and compare.
