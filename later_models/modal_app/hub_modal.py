"""Run the GPU waves of modal_app/manifest.py on Modal, in parallel, with the same harness code as the laptop.

    modal run modal_app/hub_modal.py                                  # dry run of W0: plan and cost, nothing starts
    modal run modal_app/hub_modal.py --wave W0 --run --max-usd 2      # the parity gate (must pass before anything else)
    modal run --detach modal_app/hub_modal.py --wave W2,W3 --run --max-usd 25
    python scripts/pull_modal.py                                      # copy results from the Volume into cache/

Safety rails:
- Dry run unless --run. With --run, --max-usd must be at least 2x the wave's estimate (manifest.cost) or it refuses.
  Also set a workspace budget in the Modal dashboard: that is the hard cap; this one is a sanity check.
- W0 is a gate: every other wave refuses until /out/jobs/w0__parity.json on the Volume says pass.
- Encoders marked `unverified` in hubopt/encoders_gpu.py refuse unless --allow-unverified.
- Jobs only encode or score dev/bank (decision) parts; no accuracy is computed here. Outputs keep the laptop's
  cache file names, so scoring later runs locally, unchanged.
- float32 unless the job says otherwise; TF32 off. The parity job checks GPU float32 against CPU float32.
- Finished jobs are skipped (marker /out/jobs/<id>.done); finished files inside a job are skipped by the cache.

Volumes: `hub-hf-cache` (model weights and HF datasets, /cache) and `hub-out` (emb/, decision/, jobs/, /out).
Secret: `huggingface` with HF_TOKEN (EmbeddingGemma is gated; accept its licence on the HF website yourself first).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO_LOCAL = HERE.parent
REPO = "/root/hub-options"

app = modal.App("hub-options")
hf_vol = modal.Volume.from_name("hub-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("hub-out", create_if_missing=True)

# Versions match the laptop's .venv (2026-12-04) so tokenisers and model code are the same.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "torchvision", "transformers==5.24.1", "sentence-transformers==6.3.0",
                 "safetensors==0.8.0", "tokenizers==0.23.3", "datasets==5.2.0", "huggingface_hub==2.5.0",
                 "numpy==2.5.5", "pandas==3.1.2", "scipy==1.18.1", "scikit-learn==1.9.1", "pyyaml")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_CACHE": "/cache/hf/hub", "HUBOPT_DEVICE": "cuda",
          "HUBOPT_EMB_CACHE": "/out/emb", "HUBOPT_DECISION_CACHE": "/out/decision", "TOKENIZERS_PARALLELISM": "false"})
    # code only: no cache/, results/, .env or keys go into the image
    .add_local_dir(REPO_LOCAL / "hubopt", f"{REPO}/hubopt", ignore=["__pycache__"])
    .add_local_dir(REPO_LOCAL / "splits", f"{REPO}/splits")
    .add_local_dir(REPO_LOCAL / "definitions", f"{REPO}/definitions")
    .add_local_file(REPO_LOCAL / "scripts" / "run_decision.py", f"{REPO}/scripts/run_decision.py")
    .add_local_file(REPO_LOCAL / "docs" / "model_downloads.json", f"{REPO}/docs/model_downloads.json")
)
COMMON = dict(image=image, volumes={"/cache": hf_vol, "/out": out_vol},
              secrets=[modal.Secret.from_name("huggingface")])
MAX_GPUS = {"H100": 6, "L4": 4}          # Starter plan: 10 GPUs at once in total

# GPU jobs never download. W0's first try (2026-12-04) sat ~40 min of H100 time on a stalled weight download, so every
# model and dataset is fetched first by `--prefetch` on cheap CPU containers, and GPU containers run offline: a missing
# file fails in seconds instead of billing GPU time while it waits.
OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
SKIP = ["onnx/*", "openvino/*", "*.onnx", "*.gguf", "*.msgpack", "*.h5", "*.ot", "*.tflite", "coreml/*", "*.mlmodel"]

# Jeva-4B (LIQIIIII/Jeva-4B, Apache-2.0) runs through its authors' own package, pinned to a commit, in its own image:
# its dependencies pin torch 2.9.1 and transformers 5.17.0, which must not leak into the image the encoders use.
# The accelerated kernels in its requirements.txt (causal-conv1d, tilelang, ...) are left out; transformers falls back
# to its PyTorch path for the linear-attention layers. Data loading and query selection happen in the main image
# (jeva_prep), so this image needs only torch, transformers and the jeva package.
JEVA_REPO, JEVA_CODE = "LIQIIIII/Jeva-4B", "e2104e0720100f979f2cdd456a1cbbee96da0abd"
JEVA_FILES = ["config.yaml", "head.pt", "metadata.json", "README.md", "LICENSE*", "backbone/*.json",
              "backbone/*.safetensors", "backbone/*.model", "backbone/merges.txt", "backbone/vocab.*",
              "backbone/tokenizer*", "tokenizer/*", "backbone_adapter/*.json", "backbone_adapter/*.safetensors"]
jeva_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.9.1", "transformers==5.17.0", "peft==0.21.2", "accelerate==1.12.0",
                 "huggingface-hub>=1.5,<2", "safetensors>=0.8,<1", "numpy>=1.26,<3", "PyYAML>=6,<7", "tqdm>=4.66,<5",
                 "einops==0.8.1")
    .pip_install(f"jeva-model @ git+https://github.com/LiQiiiii/Jeva@{JEVA_CODE}", extra_options="--no-deps")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_CACHE": "/cache/hf/hub", **OFFLINE})
)


def _env():
    os.environ.update(OFFLINE)
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch


def _versions(torch) -> dict:
    import sentence_transformers
    import transformers
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__}


def _commit():
    hf_vol.commit()
    out_vol.commit()


# Repos whose weights are text-only but whose tokenizer_config.json names a multimodal processor. harrier-oss-v1-27b
# (W3 failure, 2026-12-04): Gemma3TextModel weights, "processor_class": "Gemma3Processor", no preprocessor_config.json,
# so sentence-transformers' AutoProcessor call raises. For these repos the tokenizer alone is loaded, which is what
# AutoProcessor returns for any text-only model.
TEXT_ONLY = ("harrier-oss-v1-27b",)


def _text_only_processors() -> None:
    import transformers
    if getattr(transformers.AutoProcessor, "_hub_text_only", False):
        return
    orig = transformers.AutoProcessor.from_pretrained.__func__

    def from_pretrained(cls, name, *a, **k):
        if any(t in str(name).replace("--", "/") for t in TEXT_ONLY):
            return transformers.AutoTokenizer.from_pretrained(name, *a, **k)
        return orig(cls, name, *a, **k)
    transformers.AutoProcessor.from_pretrained = classmethod(from_pretrained)
    transformers.AutoProcessor._hub_text_only = True


def _embed(job: dict, torch) -> dict:
    from hubopt import data, encoders, encoders_gpu, runner
    encoders_gpu.install()
    _text_only_processors()
    enc = job["encoder"]
    spec = encoders.ENCODERS[enc]
    spec["dtype"] = job.get("dtype", "float32")   # never the fp16 default that encoders.py uses for a T4
    revs = {}
    for d in job["datasets"]:
        ds = data.load(d)
        for v in job["variants"]:
            t = time.time()
            runner.embed_dataset({"eval_part": job["eval_part"]}, enc, ds, v)
            print(f"[{job['id']}] {d} {v}: {time.time() - t:.0f}s", flush=True)
        m = encoders._models.get(spec["hf"])
        revs[spec["hf"]] = getattr(getattr(m, "model_card_data", None), "base_model_revision", None) if m else "cached"
        _commit()                                  # keep progress if the container is preempted
    return {"dtype": spec["dtype"], "revisions": revs}


def _decision(job: dict) -> dict:
    out = []
    for r in job["runs"]:
        for sh in r.get("shards", range(r["nshards"])):   # a job may take a subset of the shards (W8)
            cmd = [sys.executable, "scripts/run_decision.py", "--model", job["model"], "--dataset", r["dataset"],
                   "--parts", *r["parts"], "--dev-n", str(r["dev_n"]), "--bank-n", str(r["bank_n"]),
                   "--shard", str(sh), "--nshards", str(r["nshards"]), "--device", "cuda", "--threads", "4"]
            p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
            print(p.stdout[-600:], flush=True)
            if p.returncode:
                raise RuntimeError(p.stderr[-3000:])
            out.append(json.loads(p.stdout.strip().splitlines()[-1]))   # {"model", "revision", "T"}
            _commit()
    return {"runs": out}


def _parity(job: dict, torch) -> dict:
    """GPU float32 vs CPU float32 in the same container. Pass: min cosine >= 0.9999 per encoder, and identical
    argmax with max |dp| < 1e-3 for every decision query."""
    import numpy as np
    from scipy.special import softmax
    from sentence_transformers import SentenceTransformer
    from hubopt import data, encoders
    from hubopt.decision import PointerModel
    ds = data.load("clinc150")
    texts = ds.parts["dev"].texts[:512]
    res = {"encoders": {}, "decision": {}}
    for e in job["encoders"]:
        spec = encoders.ENCODERS[e]
        full = [spec.get("query_prefix", "") + t for t in texts]
        X = {}
        for dev in ("cpu", "cuda"):
            m = SentenceTransformer(spec["hf"], device=dev, revision=spec.get("revision"),
                                    model_kwargs={"dtype": torch.float32})
            X[dev] = m.encode(full, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
            del m
            torch.cuda.empty_cache()
        cos = (X["cpu"] * X["cuda"]).sum(1)
        res["encoders"][e] = {"min_cos": float(cos.min()), "mean_cos": float(cos.mean())}
    opts = data.option_texts(ds, "name")
    for mk in job["models"]:
        Z = {}
        for dev in ("cpu", "cuda"):
            pm = PointerModel(mk, threads=4, device=dev)
            Z[dev] = np.array([pm.score_shuffled(ds.parts["dev"].texts[i], opts, seed=i) for i in range(5)])
            T = pm.T
            del pm
            torch.cuda.empty_cache()
        dp = np.abs(softmax(Z["cpu"] / T, 1) - softmax(Z["cuda"] / T, 1)).max()
        res["decision"][mk] = {"argmax_equal": bool((Z["cpu"].argmax(1) == Z["cuda"].argmax(1)).all()),
                               "max_abs_dz": float(np.abs(Z["cpu"] - Z["cuda"]).max()), "max_abs_dp": float(dp)}
    res["pass"] = bool(all(v["min_cos"] >= 0.9999 for v in res["encoders"].values()) and
                       all(v["argmax_equal"] and v["max_abs_dp"] < 1e-3 for v in res["decision"].values()))
    return res


def _run(job: dict, git: str) -> dict:
    torch = _env()
    mark = Path("/out/jobs")
    mark.mkdir(parents=True, exist_ok=True)
    t = time.time()
    try:
        if job["kind"] == "embed":
            info = _embed(job, torch)
        elif job["kind"] == "decision":
            info = _decision(job)
        elif job["kind"] == "parity":
            info = _parity(job, torch)
        else:
            raise ValueError(f"not runnable: {job['kind']}")
        rec = {"id": job["id"], "seconds": round(time.time() - t), "git": git, **_versions(torch), **info}
        if job["kind"] == "parity":
            (mark / "w0__parity.json").write_text(json.dumps(rec, indent=1))
        if job["kind"] != "parity" or info["pass"]:
            (mark / f"{job['id']}.done").write_text(json.dumps(rec, indent=1))
        out_vol.commit()
        return {"id": job["id"], "ok": job["kind"] != "parity" or info["pass"], "seconds": rec["seconds"]}
    except Exception:
        (mark / f"{job['id']}.failed").write_text(f"{git}\n" + traceback.format_exc())
        out_vol.commit()
        return {"id": job["id"], "ok": False, "seconds": round(time.time() - t),
                "error": traceback.format_exc().splitlines()[-1]}


@app.function(gpu="H100", cpu=4, memory=32768, timeout=3 * 3600, max_containers=MAX_GPUS["H100"], **COMMON)
def run_h100(job: dict, git: str) -> dict:
    return _run(job, git)


@app.function(gpu="L4", cpu=2, memory=16384, timeout=2 * 3600, max_containers=MAX_GPUS["L4"], **COMMON)
def run_l4(job: dict, git: str) -> dict:
    return _run(job, git)


@app.function(image=image, volumes={"/cache": hf_vol}, cpu=2, memory=8192, timeout=2400, retries=2,
              secrets=[modal.Secret.from_name("huggingface")])
def prefetch(item: dict) -> dict:
    """CPU container (cents): download one model repo (or load one dataset) into the hub-hf-cache Volume."""
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"     # a stalled connection raises, and Modal retries the call
    if item.get("no_xet"):                           # F2LLM-v2-4B stalled twice under Xet (2026-12-04): plain HTTP
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    t = time.time()
    if "dataset" in item:
        os.chdir(REPO)
        sys.path.insert(0, REPO)
        from hubopt import data
        data.load(item["dataset"])
        hf_vol.commit()
        return {"dataset": item["dataset"], "seconds": round(time.time() - t)}
    from huggingface_hub import list_repo_files, snapshot_download

    def get(repo, rev, allow=None):
        ignore = list(SKIP)
        if any(f.endswith(".safetensors") for f in list_repo_files(repo, revision=rev)):
            ignore += ["pytorch_model*.bin", "*/pytorch_model*.bin"]
        kw = {"allow_patterns": allow} if allow else {"ignore_patterns": ignore}
        d = Path(snapshot_download(repo, revision=rev, **kw))
        gb = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
        return {"repo": repo, "revision": d.name, "gb": round(gb, 2)}

    out = [get(item["repo"], item.get("rev"), item.get("allow"))]
    if item.get("kind") == "kev":                    # Kev ships a LoRA + head; its base model is named in head.pt
        import torch
        snap = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + item["repo"].replace("/", "--")) / "snapshots" / \
            out[0]["revision"]
        meta = torch.load(snap / "head.pt", map_location="cpu", weights_only=True)
        out.append(get(meta["base"], meta["base_revision"]))
    hf_vol.commit()
    return {"files": out, "seconds": round(time.time() - t)}


@app.function(image=image, volumes={"/cache": hf_vol, "/out": out_vol}, cpu=2, memory=8192, timeout=1800)
def jeva_prep(job: dict) -> list[str]:
    """CPU: write the exact queries a Jeva job scores, chosen with run_decision.py's sampling rules (seeded permutation,
    first n, sorted; per-query shuffle seed from the query index and part), so Jeva sees the same samples as Kev."""
    import zlib
    import numpy as np
    _env()
    from hubopt import data
    from hubopt.decision import INSTRUCTIONS
    paths = []
    for r in job["runs"]:
        ds = data.load(r["dataset"])
        opts = data.option_texts(ds, "name")
        parts = {}
        for part in r["parts"]:
            texts = ds.parts[part].texts
            idx = np.arange(len(texts))
            take = {"bank": r.get("bank_n", 0), "dev": r.get("dev_n", 0)}.get(part, 0)
            if take:
                idx = np.sort(np.random.default_rng(20261119).permutation(len(texts))[:take])
            parts[part] = {"idx": [int(i) for i in idx], "texts": [texts[i] for i in idx],
                           "seeds": [int(i) * 100003 + zlib.crc32(part.encode()) for i in idx]}
        f = Path("/out/jeva_tasks") / f"{job['id']}__{r['dataset']}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        # A run may override the instruction (W10 ablation); its scores go to a separate file tag so the default
        # "name" files are never mixed with them.
        tag = "name" + (f"__{r['tag']}" if r.get("tag") else "")
        f.write_text(json.dumps({"dataset": r["dataset"], "option_text": tag, "options": opts,
                                 "instructions": r.get("instructions", INSTRUCTIONS), "parts": parts}))
        paths.append(str(f))
    out_vol.commit()
    return paths


def _jeva(job: dict, git: str) -> dict:
    """GPU, jeva_image: score the prepared queries with the authors' package and write the same .npz layout as
    run_decision.py (idx, z, T, revision, model, option_text, saved). z = Jeva's decision logits, T = 1."""
    import datetime as dt
    import numpy as np
    import torch
    from jeva import Jeva
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mark = Path("/out/jobs")
    mark.mkdir(parents=True, exist_ok=True)
    t = time.time()
    try:
        jv = Jeva.from_pretrained(JEVA_REPO, device="cuda", dtype=job.get("dtype", "float32"), local_files_only=True,
                                  cache="hybrid", truncation="truncate")
        rev = jv.checkpoint_dir.name
        grab = {}
        orig = jv.model.decide_from_option_cache

        def spy(c, cache):
            o = orig(c, cache)
            grab["out"] = o
            return o
        jv.model.decide_from_option_cache = spy
        zkey = None
        for r in job["runs"]:
            task = json.loads((Path("/out/jeva_tasks") / f"{job['id']}__{r['dataset']}.json").read_text())
            opts, K = task["options"], len(task["options"])
            for part, P in task["parts"].items():
                f = Path("/out/decision") / job["model"] / f"{task['dataset']}__{part}__{task['option_text']}.npz"
                f.parent.mkdir(parents=True, exist_ok=True)
                done = dict(np.load(f)) if f.exists() else {"idx": np.array([], int), "z": np.zeros((0, K))}
                have = set(done["idx"].tolist())
                I, Z = [], []
                todo = [(i, x, s) for i, x, s in zip(P["idx"], P["texts"], P["seeds"]) if i not in have]
                for k, (i, x, s) in enumerate(todo):
                    perm = np.random.default_rng(s).permutation(K)
                    ans = jv.predict(x, task["instructions"], "choice", [opts[j] for j in perm])
                    o = grab["out"]
                    if zkey is None:
                        zkey = next((n for n in ("decision_logits", "logits") if n in o), "log_q")
                    zs = (o[zkey][0].float().cpu().numpy() if zkey != "log_q"
                          else np.log(np.maximum(np.array(ans.candidate_probabilities), 1e-300)))
                    z = np.empty(K)
                    z[perm] = zs
                    I.append(i)
                    Z.append(z)
                    if (k + 1) % 50 == 0 or k + 1 == len(todo):
                        np.savez_compressed(f, idx=np.concatenate([done["idx"], np.array(I, int)]),
                                            z=np.concatenate([done["z"], np.array(Z)]), T=1.0, revision=rev,
                                            model=job["model"], option_text=task["option_text"], zkey=zkey,
                                            saved=dt.datetime.now().isoformat(timespec="seconds"))
                        out_vol.commit()
                        print(f"[{job['id']}] {task['dataset']} {part}: {len(have) + len(I)}/{len(P['idx'])}", flush=True)
        import transformers
        rec = {"id": job["id"], "seconds": round(time.time() - t), "git": git, "gpu": torch.cuda.get_device_name(0),
               "torch": torch.__version__, "transformers": transformers.__version__, "jeva_code": JEVA_CODE,
               "dtype": job.get("dtype", "float32"), "revisions": {JEVA_REPO: rev}, "zkey": zkey}
        (mark / f"{job['id']}.done").write_text(json.dumps(rec, indent=1))
        out_vol.commit()
        return {"id": job["id"], "ok": True, "seconds": rec["seconds"]}
    except Exception:
        (mark / f"{job['id']}.failed").write_text(f"{git}\n" + traceback.format_exc())
        out_vol.commit()
        return {"id": job["id"], "ok": False, "seconds": round(time.time() - t),
                "error": traceback.format_exc().splitlines()[-1]}


@app.function(image=jeva_image, gpu="H100", cpu=4, memory=32768, timeout=3 * 3600, max_containers=2,
              volumes={"/cache": hf_vol, "/out": out_vol})
def run_jeva_h100(job: dict, git: str) -> dict:
    return _jeva(job, git)


@app.function(image=jeva_image, volumes={"/cache": hf_vol}, cpu=4, memory=32768, timeout=1800)
def jeva_smoke() -> dict:
    """CPU check (cents) that the jeva package imports and loads offline from the Volume, and scores 1 query."""
    from jeva import Jeva
    jv = Jeva.from_pretrained(JEVA_REPO, device="cpu", dtype="float32", local_files_only=True)
    a = jv.predict("I want to move money to my savings account", "Which intent does this user request express?",
                   "choice", ["transfer", "balance", "card lost", "weather"])
    return {"revision": jv.checkpoint_dir.name, "q": [round(v, 4) for v in a.candidate_probabilities],
            "choice": a.choice}


@app.function(image=image, volumes={"/out": out_vol}, timeout=120)
def status() -> dict:
    out_vol.reload()
    d = Path("/out/jobs")
    done = sorted(p.stem for p in d.glob("*.done")) if d.exists() else []
    failed = sorted(p.stem for p in d.glob("*.failed")) if d.exists() else []
    par = json.loads((d / "w0__parity.json").read_text()) if (d / "w0__parity.json").exists() else None
    return {"done": done, "failed": failed, "parity": par}


def _git() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_LOCAL, capture_output=True,
                              text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "hubopt", "scripts/run_decision.py",
                                "modal_app"], cwd=REPO_LOCAL, capture_output=True, text=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def _prefetch_items(J: list[dict], encoders) -> list[dict]:
    from hubopt.decision import MODELS
    items, seen = [], set()

    def add(it):
        k = it.get("repo") or it.get("dataset")
        if k not in seen:
            seen.add(k)
            items.append(it)
    for j in J:
        for e in ([j["encoder"]] if j.get("encoder") else []) + j.get("encoders", []):
            sp = encoders.ENCODERS[e]
            add({"repo": sp["hf"], "rev": sp.get("revision")})
        for m in ([j["model"]] if j.get("model") else []) + j.get("models", []):
            if m == "jeva-4b":
                add({"repo": JEVA_REPO, "allow": JEVA_FILES})
            else:
                add({"repo": MODELS[m]["repo"], "rev": MODELS[m]["rev"], "kind": MODELS[m]["kind"]})
        for d in j.get("datasets", []) + [r["dataset"] for r in j.get("runs", [])] + \
                (["clinc150"] if j["kind"] == "parity" else []):
            add({"dataset": d})
    return items


@app.local_entrypoint()
def main(wave: str = "W0", run: bool = False, max_usd: float = 0.0, only: str = "", redo: bool = False,
         allow_unverified: bool = False, prefetch_only: bool = False, smoke: bool = False, no_xet: bool = False):
    sys.path[:0] = [str(HERE), str(REPO_LOCAL)]
    import manifest                      # local only: the container never needs the job list
    from hubopt import encoders, encoders_gpu
    encoders_gpu.install()
    waves = [w.strip().upper() for w in wave.split(",")]
    J = [j for j in manifest.jobs() if j["wave"] in waves and (not only or only in j["id"])]
    for j in [j for j in J if j["kind"] == "blocked"]:
        print(f"[skip] {j['id']}: {j['blocked']}")
    J = [j for j in J if j["kind"] != "blocked"]
    bad = [j["id"] for j in J if j["kind"] == "embed" and encoders.ENCODERS[j["encoder"]].get("unverified")]
    if bad and not allow_unverified:
        sys.exit(f"[refuse] unverified encoder specs (hubopt/encoders_gpu.py): {bad}. Check the cards, or pass "
                 "--allow-unverified")
    if prefetch_only:
        items = [dict(i, no_xet=True) if no_xet else i for i in _prefetch_items(J, encoders)]
        print(f"prefetch: {len(items)} items on CPU containers: " + ", ".join(i.get("repo", i.get("dataset")) for i in items))
        if not run:
            print("[dry run] add --run to download (CPU only, cents)")
            return
        for r in prefetch.map(items, return_exceptions=True, order_outputs=False):
            print(r if isinstance(r, dict) else f"[exception] {r}", flush=True)
        return
    if smoke:
        print(jeva_smoke.remote())
        return
    st = status.remote()
    if any(w != "W0" for w in waves) and not (st["parity"] and st["parity"].get("pass")):
        sys.exit("[refuse] the W0 parity gate has not passed on the Volume. Run --wave W0 first.")
    todo = [j for j in J if redo or j["id"] not in st["done"]]
    est = sum(manifest.cost(j) for j in todo)
    print(manifest.summary(todo) if todo else "nothing to do")
    print(f"{len(J) - len(todo)} already done; {len(todo)} to run; est ${est:.2f}; failed before: {st['failed'] or 'none'}")
    if not run or not todo:
        print("[dry run] add --run --max-usd <cap> to start")
        return
    if max_usd < 2 * est:
        sys.exit(f"[refuse] --max-usd {max_usd} is below the safe cap ${2 * est:.2f} (2x the estimate)")
    git = _git()
    from concurrent.futures import ThreadPoolExecutor
    fns = {"H100": run_h100, "L4": run_l4, "JEVA": run_jeva_h100}
    lane = lambda j: "JEVA" if j["kind"] == "jeva" else j["gpu"]  # noqa: E731
    jv = [j for j in todo if j["kind"] == "jeva"]
    if jv:                                   # CPU: write the query lists first, so the GPU never waits on data loading
        print("jeva_prep:", list(jeva_prep.map(jv)), flush=True)

    def go(gpu):
        js = [j for j in todo if lane(j) == gpu]
        res = list(fns[gpu].map(js, kwargs={"git": git}, return_exceptions=True, order_outputs=False)) if js else []
        for r in res:
            print(r if isinstance(r, dict) else f"[exception] {r}", flush=True)
        return res

    t = time.time()
    with ThreadPoolExecutor(3) as ex:
        res = [r for f in [ex.submit(go, g) for g in fns] for r in f.result()]
    ok = sum(1 for r in res if isinstance(r, dict) and r.get("ok"))
    print(f"{ok}/{len(res)} jobs ok in {(time.time() - t) / 60:.0f} min. Next: python scripts/pull_modal.py")
