"""Download the pinned 2026 CPU models into the HF cache (weights + configs only), log sizes and revisions."""
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download, HfApi

MODELS = ["codefuse-ai/F2LLM-v2-80M", "codefuse-ai/F2LLM-v2-160M", "codefuse-ai/F2LLM-v2-330M", "codefuse-ai/F2LLM-v2-0.6B",
          "Qwen/Qwen3-Embedding-0.6B", "microsoft/harrier-oss-v1-0.6b", "google/embeddinggemma-2",
          "ibm-granite/granite-embedding-311m-multilingual-r2", "Qwen/Qwen3-Reranker-0.6B"]
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.py", "*.md", "1_Pooling/*", "2_Dense/*", "3_Dense/*", "*/config.json"]
api = HfApi()
log = {}
for m in MODELS:
    info = api.model_info(m)
    p = snapshot_download(m, revision=info.sha, allow_patterns=ALLOW)
    size = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
    log[m] = {"revision": info.sha, "bytes": size}
    print(f"{m} {info.sha[:8]} {size/1e9:.2f} GB", flush=True)
Path("docs/model_downloads.json").write_text(json.dumps(log, indent=1))
