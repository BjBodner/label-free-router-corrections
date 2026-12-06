"""Shared job queue for several Colab CPU notebooks (no GPU needed).

    python scripts/make_colab_workers.py [N]   -> G:/My Drive/hubness_colab/{hub_cpu_v2_worker_1..N.ipynb, payload/}
    python scripts/make_colab_workers.py --jobs-only   -> rewrite payload/jobs.json only (workers pick it up live)

Each job is one (encoder, dataset, mode) encode through the same hubopt code as the laptop, so files land with the
exact cache names the laptop runner expects. Worker i first takes jobs i, i+N, ... and then helps with any job no other
worker has started; a job is skipped once out/jobs/<id>.done exists. Running the same job twice is harmless (same
file, same bytes). Nothing is scored on Colab: confirmatory numbers still come only from scripts/run_grid.py.

Priority 1: encoders still missing from the CLINC150 dev pilot (configs/pilot2026_dev.yaml): dev parts only.
Priority 1b: the "GPU" embedders (F2LLM-v2 1.7B and 4B, Qwen3-Embedding-4B) for the same dev pilot, one job per
            part so several workers share a model. Slow on CPU (hours per bank), but High-RAM fits them in fp32.
Priority 1c: open decision models on CPU: OpenJev-1.7B and Kev-0.8B on a seeded sample (600 dev, all 100 dev OOS,
            300 bank queries; all 150 options each), split into query shards. Kev-4B stays GPU-only.
Priority 2: Phase 1 embeddings: every CPU-sized encoder x 4 datasets x all parts x 3 option texts. Encoding is not
            scoring, so this does not look at any test result.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_colab import DRIVE, cell, main as build_payload  # noqa: E402  (payload/ + the GPU notebook)

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
N = int(ARGS[0]) if ARGS else 4
JOBS_ONLY = "--jobs-only" in sys.argv     # re-prioritise live: rewrite jobs.json atomically, leave payload/notebooks
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
VARIANTS = ["name", "name_def_short", "name_def_long"]
P1 = ["f2llm-v2-0.6b", "qwen3-embed-0.6b", "harrier-0.6b", "embeddinggemma-2", "f2llm-v2-330m", "f2llm-v2-160m"]
# smallest first inside each dataset, so finished datasets arrive early
P2 = ["bge-small", "f2llm-v2-80m", "modernbert-embed", "f2llm-v2-160m", "granite-r2-311m", "bge-large", "e5-large-v2",
      "gte-large", "f2llm-v2-330m", "embeddinggemma-2", "f2llm-v2-0.6b", "qwen3-embed-0.6b", "harrier-0.6b"]


BIG = ["f2llm-v2-1.7b", "qwen3-embed-4b", "f2llm-v2-4b"]
DEC = ["openjev-1.7b", "kev-0.8b"]
DEC_SHARDS = 10


def jobs() -> list[dict]:
    # F2LLM-330M: the laptop pilot is encoding its bank under heavy CPU contention (2026-12-01); Colab takes the
    # dev parts so the laptop finds them cached. Listed twice so a worker still on the first-claim stagger takes it.
    help_ = [dict(id=f"p1d__f2llm-v2-330m__clinc150__{p}", kind="part", enc="f2llm-v2-330m", ds="clinc150", part=p)
             for p in ["dev", "dev_oos+options"]]
    out = help_ + help_[:1]
    out += [dict(id=f"p1__{e}__clinc150__dev", enc=e, ds="clinc150", mode="dev", variants=["name"]) for e in P1]
    big = lambda es: [dict(id=f"p1b__{e}__clinc150__{part}", kind="part", enc=e, ds="clinc150", part=part)  # noqa: E731
                      for e in es for part in ["dev_oos+options", "dev", "bank"]]
    out += big(BIG[:1])                   # F2LLM-1.7B: ~2.5 h on an 8-core worker
    tail = big(BIG[1:])                   # 4B models: ~6 h each, High-RAM only -> run last (measured 2026-12-01)
    out += [dict(id=f"p1c__{m}__clinc150__s{i}of{DEC_SHARDS}", kind="decision", model=m, ds="clinc150",
                 shard=i, nshards=DEC_SHARDS) for m in DEC for i in range(DEC_SHARDS)]
    out += [dict(id=f"p2__{e}__{d}__test", enc=e, ds=d, mode="test", variants=VARIANTS) for d in DATASETS for e in P2]
    out += tail
    return out


WORKER = "exec(open('/content/hub-options/scripts/colab_worker.py').read())"


def write_jobs(J: list) -> None:
    import os
    import shutil
    pay = DRIVE / "payload"
    tmp = pay / "jobs.json.part"
    tmp.write_text(json.dumps(J, indent=1))
    os.replace(tmp, pay / "jobs.json")           # running workers re-read this before every job
    shutil.copy(Path(__file__).with_name("colab_worker.py"), pay / "scripts")


def main():
    if JOBS_ONLY:
        write_jobs(jobs())
        print(len(jobs()), "jobs written")
        return
    build_payload()                       # refresh payload/ from the repo (and the GPU notebook)
    J = jobs()
    write_jobs(J)
    for w in range(1, N + 1):
        cells = [
            cell(f"""# Hub options: CPU worker {w} (v2, dynamic queue)
Shared queue of {len(J)} jobs: the CLINC150 dev pilot encoders, then the 1.7B/4B embedders and two open decision
models on CLINC150 dev, then Phase 1 embeddings for 13 CPU-sized encoders on 4 datasets. Open as many workers as Colab lets you run at once; each takes the most important job nobody is working on,
re-reading the queue before every job. Outputs go to `MyDrive/hubness_colab/out/emb/`, progress markers to `out/jobs/`. Safe to re-run.

**Runtime -> Change runtime type -> CPU** (High-RAM on), then **Runtime -> Run all**. Keep the tab open.""", "markdown"),
            cell(f"""from google.colab import drive
drive.mount('/content/drive')
import os, shutil
BASE = '/content/drive/MyDrive/hubness_colab'
W, N = {w}, {N}
shutil.rmtree('/content/hub-options', ignore_errors=True)
shutil.copytree(f'{{BASE}}/payload', '/content/hub-options')
os.makedirs(f'{{BASE}}/out/emb', exist_ok=True)
os.makedirs(f'{{BASE}}/out/decision', exist_ok=True)
os.environ.update(HUBOPT_DEVICE='cpu', HUBOPT_EMB_CACHE=f'{{BASE}}/out/emb', HUBOPT_DECISION_CACHE=f'{{BASE}}/out/decision')
print(os.cpu_count(), 'CPUs')"""),
            cell("""!pip -q install -U "sentence-transformers>=6.1" "transformers>=5.2" datasets safetensors"""),
            cell(WORKER),
        ]
        nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
                                           "kernelspec": {"name": "python3", "display_name": "Python 3"}},
              "nbformat": 4, "nbformat_minor": 5}
        (DRIVE / f"hub_cpu_v2_worker_{w}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"{N} workers, {len(J)} jobs ->", DRIVE)


if __name__ == "__main__":
    main()
