"""Build the Colab GPU notebook + code payload in the synced Google Drive folder.

    python scripts/make_colab.py            -> G:/My Drive/hubness_colab/{hub_options_gpu.ipynb, payload/}

Benjy opens hub_options_gpu.ipynb from Drive with Colab (Runtime -> T4 GPU) and clicks Run all. The notebook runs
the SAME harness code (hubopt/) from the payload, so embeddings land with the exact cache filenames the local runner
expects. Outputs go to MyDrive/hubness_colab/out/, which Google Drive for desktop syncs back to this PC;
scripts/pull_colab.py then copies them into cache/.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("G:/My Drive/hubness_colab")
GPU_ENCODERS = ["f2llm-v2-1.7b", "f2llm-v2-4b", "qwen3-embed-4b", "embeddinggemma-2"]   # gemma: needs torchvision, absent locally
DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
# Fallback when Colab has no GPU free: a plain CPU runtime is uncontended, so it takes the 0.6B-class encoders
# of configs/pilot2026_dev.yaml off the laptop (CLINC150 dev parts only; test is never encoded).
CPU_ENCODERS = ["f2llm-v2-0.6b", "qwen3-embed-0.6b", "harrier-0.6b", "embeddinggemma-2"]
DECISION = [("kev-0.8b", "clinc150"), ("openjev-1.7b", "clinc150"), ("kev-4b", "clinc150")]


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main():
    pay = DRIVE / "payload"
    if pay.exists():
        shutil.rmtree(pay)
    for sub in ["hubopt", "splits", "definitions"]:
        shutil.copytree(ROOT / sub, pay / sub, ignore=shutil.ignore_patterns("__pycache__"))
    (pay / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "run_decision.py", pay / "scripts")
    (pay / "docs").mkdir()
    shutil.copy(ROOT / "docs" / "model_downloads.json", pay / "docs")
    cells = [
        cell("""# Hub options: GPU arm (Colab T4)
Runs the GPU-only 2026 models with the same harness code as the laptop:
- embeddings: """ + ", ".join(GPU_ENCODERS) + """ on all four intent datasets (every split and option text)
- open decision models: Kev-0.8B, OpenJev-1.7B and Kev-4B on CLINC150 dev, dev OOS and 1,000 bank queries (all 150 options, shuffled per query)

**Runtime -> Change runtime type -> T4 GPU**, then **Runtime -> Run all**. Outputs go to `MyDrive/hubness_colab/out/`.
Nothing is uploaded anywhere else. It is safe to re-run: finished files are skipped.""", "markdown"),
        cell("""from google.colab import drive
drive.mount('/content/drive')
import os, shutil, subprocess
BASE = '/content/drive/MyDrive/hubness_colab'
shutil.rmtree('/content/hub-options', ignore_errors=True)
shutil.copytree(f'{BASE}/payload', '/content/hub-options')
os.makedirs(f'{BASE}/out/emb', exist_ok=True); os.makedirs(f'{BASE}/out/decision', exist_ok=True)
os.environ.update(HUBOPT_DEVICE='cuda', HUBOPT_EMB_CACHE=f'{BASE}/out/emb', HUBOPT_DECISION_CACHE=f'{BASE}/out/decision')
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)"""),
        cell("""!pip -q install -U "sentence-transformers>=6.1" "transformers>=5.2" datasets safetensors"""),
        cell("""import sys, time, json, gc, torch
sys.path.insert(0, '/content/hub-options')
from hubopt import data, encoders, runner
ENCS = """ + json.dumps(GPU_ENCODERS) + """
DSETS = """ + json.dumps(DATASETS) + """
log = {}
for enc in ENCS:
    for dname in DSETS:
        ds = data.load(dname)          # frozen splits come from payload/splits
        for variant in ['name', 'name_def_short', 'name_def_long']:
            t = time.time()
            runner.embed_dataset({'eval_part': 'test'}, enc, ds, variant)
            print(f'{enc} {dname} {variant}: {time.time() - t:.0f}s', flush=True)
    encoders._models.clear(); gc.collect(); torch.cuda.empty_cache()
print('embeddings done')"""),
        cell("""# Open decision model on GPU (fp32 compute from bf16 weights; T4 has no bf16)
""" + "\n".join(f"!cd /content/hub-options && python scripts/run_decision.py --model {m} --dataset {d} --parts dev dev_oos bank --bank-n 1000 --device cuda" for m, d in DECISION)),
        cell("""import glob
print(len(glob.glob(f'{BASE}/out/emb/*/*.npy')), 'embedding files;', glob.glob(f'{BASE}/out/decision/*/*.npz'))"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    (DRIVE / "hub_options_gpu.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    cpu_cells = [
        cell("""# Hub options: CPU helper (Colab, no GPU needed)
Encodes """ + ", ".join(CPU_ENCODERS) + """ for the CLINC150 **dev** pilot (bank, dev, dev OOS, bare option names).
Test is never encoded. Outputs go to `MyDrive/hubness_colab/out/emb/` and sync back to the laptop, whose running
pilot then reads them from its cache instead of encoding them itself.

**Runtime -> Change runtime type -> CPU** (High-RAM on), then **Runtime -> Run all**. Safe to re-run.""", "markdown"),
        cell("""from google.colab import drive
drive.mount('/content/drive')
import os, shutil
BASE = '/content/drive/MyDrive/hubness_colab'
shutil.rmtree('/content/hub-options', ignore_errors=True)
shutil.copytree(f'{BASE}/payload', '/content/hub-options')
os.makedirs(f'{BASE}/out/emb', exist_ok=True)
os.environ.update(HUBOPT_DEVICE='cpu', HUBOPT_EMB_CACHE=f'{BASE}/out/emb')
print(os.cpu_count(), 'CPUs')"""),
        cell("""!pip -q install -U "sentence-transformers>=6.1" "transformers>=5.2" datasets safetensors"""),
        cell("""import sys, time, gc, os, torch
torch.set_num_threads(os.cpu_count())
sys.path.insert(0, '/content/hub-options')
from hubopt import data, encoders, runner
ds = data.load('clinc150')             # frozen splits from payload/splits
for enc in """ + json.dumps(CPU_ENCODERS) + """:
    t = time.time()
    runner.embed_dataset({'eval_part': 'dev'}, enc, ds, 'name')
    print(f'{enc}: {time.time() - t:.0f}s', flush=True)
    encoders._models.clear(); gc.collect()
print('cpu helper done')"""),
    ]
    nb_cpu = dict(nb, cells=cpu_cells, metadata={"colab": {"provenance": []},
                                                  "kernelspec": {"name": "python3", "display_name": "Python 3"}})
    (DRIVE / "hub_options_cpu.ipynb").write_text(json.dumps(nb_cpu, indent=1), encoding="utf-8")
    print(DRIVE / "hub_options_gpu.ipynb", sum(1 for _ in pay.rglob("*") if _.is_file()), "payload files")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        DRIVE = Path(sys.argv[1])
    main()
