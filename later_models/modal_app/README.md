# GPU runs on Modal

Everything we plan to run on a rented H100 (and some cheaper L4s), set up so it can start as soon as the Modal account
exists. Nothing here has been run on Modal yet, and no money has been spent.

| File | What it does |
|---|---|
| `modal_app/manifest.py` | Every GPU job, grouped in waves, with estimated hours and dollars. Pure Python: `python modal_app/manifest.py` |
| `modal_app/hub_modal.py` | The Modal app. Dry run by default; parity gate; cost check; parallel fan-out; resumable |
| `hubopt/encoders_gpu.py` | The encoders bigger than 4B (kept out of the pre-registered `hubopt/encoders.py`) |
| `scripts/seed_modal.py` | Uploads the local caches the jobs can reuse (about 240 MB), so finished parts are not paid for again |
| `scripts/pull_modal.py` | Downloads results from the Volume and merges them into `cache/` with the `pull_colab.py` rules |

## The waves

Estimates come from `reports/GPU compute providers for hubness runs.md` (measured H100 throughput) plus about
2 minutes of start-up per container. They are rough, especially for the decision models.

| Wave | What | Jobs | GPU | Est. | Status |
|---|---|---|---|---|---|
| W0 | **Parity gate:** GPU float32 vs CPU float32 on 512 CLINC150 dev texts for 5 encoder families, and on 5 decision queries for Kev-0.8B and OpenJev-1.7B. Passes if min cosine ≥ 0.9999 and every decision argmax matches, with max \|Δp\| < 1e-3. | 1 | H100 | $0.87 | ready |
| W1 | Finish the CLINC150 dev pilot: F2LLM-1.7B bank, F2LLM-4B, Qwen3-Embedding-4B | 3 | H100 | $1.19 | ready |
| W2 | 2026 encoders up to 4B (11 models) on all 4 intent datasets, every part, 3 option texts | 11 | 8 × L4, 3 × H100 | $5.49 | ready |
| W3 | Big encoders: Qwen3-Embedding-8B, Octen-8B, F2LLM-v2-8B and 14B, harrier-27b (BACKLOG K2, the H3 size ladders) | 5 | H100 | $4.77 | ready |
| W4 | Kev-4B, Kev-9B and Jeva-4B on CLINC150 dev (Kev-0.8B and OpenJev-1.7B are already complete from CPU runs) | 3 | H100 | $8.06 | ready |
| W5 | Kev-0.8B, OpenJev-1.7B, Kev-4B, Jeva-4B on WoS and LEDGAR **dev** (do open pointer models show the decision-API pattern?) | 4 | H100 | $17.03 | ready; rough estimate |
| W5b | Kev-9B on WoS and LEDGAR dev, one job per dataset (optional) | 2 | H100 | $19.28 | ready; re-estimate after W4 |
| W6 | K = 1,000 with Jeva-4B on O\*NET | — | H100 | — | **blocked:** needs an O\*NET loader, a Jeva-4B runner and a pre-registration amendment |

All runnable waves together: about $54 ($34 without Kev-9B). The full list of open runs, GPU and otherwise, with the
order of work and where each lands in the paper, is `research_notes/RUN_PLAN.md` in the OneDrive hubness folder. With ten GPUs in parallel,
every wave finishes in under 30 minutes except W5 (about 1.5 hours).

What is deliberately **not** here:
- The five confirmatory encoders. Their embeddings are final on the laptop, so only the parity check uses one of them.
- Any scoring. Jobs write embeddings and decision logits, never accuracies. Scoring runs locally, unchanged.
- Any test split for the decision models.

W3, W5 and W6 are exploratory until they are added to a pre-registration by dated amendment. W2's test-part embeddings
follow the existing rule that encoding is not scoring.

## Precision

- Everything runs in float32 with TF32 off, to match the laptop's CPU float32 caches. The fp16 default that
  `hubopt/encoders.py` uses on a T4 is overridden.
- harrier-27b is the one exception. Its float32 weights (108 GB) do not fit an 80 GB H100, so it runs in bfloat16,
  and its job marker records that.
- Mixed devices within one model are possible. For example, F2LLM-1.7B's dev parts came from a CPU and its bank will
  come from a GPU. The W0 gate is what makes that acceptable, so read `w0__parity.json` before scoring.

## Setup: steps only you can do

1. Create a Modal account at modal.com and add a card (GPUs need one).
2. In billing, set a **workspace budget**, for example $40. That is the hard cap; the scripts' `--max-usd` is only a
   sanity check against the estimate.
3. Create a Hugging Face read token. Accept the EmbeddingGemma licence on its model page with your HF account.
4. Install the client, `pip install modal` into `.venv`, then log in with `modal setup`. It opens a browser for you.
5. Store the HF token with `modal secret create huggingface HF_TOKEN=<token>`. Paste the token yourself; never put it in
   a file in this repo.
6. (Done 2026-12-04.) The `Octen/Octen-Embedding-8B` card was checked: public, Apache-2.0, no query instruction, and
   a `"- "` prefix before every document, which `hubopt/encoders_gpu.py` now uses.
7. `modal` is not on PATH unless the venv is active, and PowerShell may refuse `Activate.ps1`. Call
   `.venv\Scripts\modal.exe` directly; `seed_modal.py` and `pull_modal.py` already do.

## Running

GPU jobs run **offline**. Every model and dataset is downloaded first by `--prefetch-only`, on cheap CPU containers. The first W0 try
(2026-12-04) sat about 40 minutes of H100 time on a stalled weight download; stopped, about $3. Downloads run at about 400 MB/s
when they work (`modal_app/dl_test.py`), so the prefetch takes minutes. A missing file now fails a GPU job in seconds.

Jeva-4B runs through its authors' package (github.com/LiQiiiii/Jeva, pinned commit) in a separate image, because it pins
torch 2.9.1 and transformers 5.17.0. `jeva_prep` (CPU) picks the queries with `run_decision.py`'s sampling rules, so Jeva
scores the same samples as Kev. The output uses the same `.npz` layout (z = Jeva's decision logits, T = 1). `--smoke` loads it
on a CPU container and scores one query.

```powershell
python scripts/seed_modal.py --go                                         # upload reusable caches (~240 MB)
modal run modal_app/hub_modal.py --wave W0,W1,W2,W3,W4,W5 --prefetch-only --run   # downloads on CPU containers (cents)
modal run modal_app/hub_modal.py --smoke                                 # Jeva loads offline and answers (CPU)
modal run modal_app/hub_modal.py --wave W0                                # dry run: plan and cost
modal run modal_app/hub_modal.py --wave W0 --run --max-usd 2              # parity gate
modal run --detach modal_app/hub_modal.py --wave W1,W2,W3,W4 --run --max-usd 30
modal run --detach modal_app/hub_modal.py --wave W5 --run --max-usd 30
python scripts/pull_modal.py                                              # results into cache/
python scripts/modal_inventory.py                                         # what is done, missing, failed -> results/modal/
```

- `--detach` keeps a run going if the laptop sleeps.
- `modal app stop hub-options` kills a run.
- A rerun skips finished jobs (marker files), and inside a job it skips finished files, so a failure only costs the
  unfinished part.
- `--only <text>` runs the jobs whose id contains it. `--redo` ignores the markers.

## What each job leaves behind

- `/out/jobs/<id>.done` on the Volume records:
  - seconds, GPU name, and the torch, CUDA, transformers and sentence-transformers versions;
  - dtype, the model revisions and the git commit the code came from.
- Failures leave `<id>.failed` with the traceback.
- `pull_modal.py` copies the markers to `cache/_modal_staging/jobs/` for provenance.
- Copy new model revisions into `docs/model_downloads.json` before any scoring run.

## Not yet checked against a live Modal account

- The Modal calls follow the current documented API: `App`, `Image.debian_slim().pip_install().add_local_dir()`,
  `Volume.from_name`, `Secret.from_name`, `Function.map(..., kwargs=, return_exceptions=, order_outputs=)`, and the
  `modal volume put/get` CLI. They were written without a Modal install, so the first dry run may need small fixes.
- The container code paths were tested locally with a stub `modal` module: the embed path ran against the real cache,
  forced float32 and skipped cached parts. The decision and parity paths need a GPU and were not run.
