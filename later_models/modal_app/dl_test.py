"""Download-speed check on a CPU-only container (cents): HF -> local disk vs HF -> the hub-hf-cache Volume.

    .venv\\Scripts\\modal.exe run modal_app/dl_test.py

W0 (2026-12-04) spent ~24 min fetching bge-large (1.3 GB) into the Volume and then stalled on F2LLM-0.6B. This tells
whether the Volume or the HF side is slow, before any GPU time is spent again.
"""
import modal

app = modal.App("hub-dl-test")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==2.5.0")
vol = modal.Volume.from_name("hub-hf-cache", create_if_missing=True)


@app.function(image=image, volumes={"/cache": vol}, cpu=2, memory=4096, timeout=1800,
              secrets=[modal.Secret.from_name("huggingface")])
def check(repo: str = "codefuse-ai/F2LLM-v2-0.6B") -> dict:
    import shutil
    import time
    from pathlib import Path
    from huggingface_hub import snapshot_download
    out = {}
    for name, where in [("local_disk", "/tmp/hf"), ("volume", "/cache/dltest")]:
        shutil.rmtree(where, ignore_errors=True)
        t = time.time()
        p = snapshot_download(repo, cache_dir=where, allow_patterns=["*.safetensors", "*.json"])
        s = time.time() - t
        gb = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e9
        out[name] = dict(seconds=round(s, 1), gb=round(gb, 2), mb_per_s=round(1000 * gb / max(s, 1e-6)))
        print(name, out[name], flush=True)
    shutil.rmtree("/cache/dltest", ignore_errors=True)
    vol.commit()
    return out


@app.local_entrypoint()
def main(repo: str = "codefuse-ai/F2LLM-v2-0.6B"):
    print(check.remote(repo))
