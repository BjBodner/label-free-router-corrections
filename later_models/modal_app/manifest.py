"""Every GPU job we plan to run on Modal, grouped in waves, with a cost estimate. No Modal import: runs anywhere.

    python modal_app/manifest.py                 # plan: waves, jobs, GPU, estimated hours and dollars
    python modal_app/manifest.py --wave W3       # one wave
    python modal_app/manifest.py --json          # the job list as JSON (what hub_modal.py maps over)

Rules this file encodes (see modal_app/README.md):
- W0 (parity) is a gate. hub_modal.py refuses every other wave until W0 has passed on the Volume.
- The 5 confirmatory encoders (BGE-small/large, E5-large-v2, GTE-large, ModernBERT-embed) are NOT here. Their
  embeddings are final on the laptop (docs/preregistration.md); re-encoding them on a GPU would only add doubt.
- Encoding is not scoring. Jobs write embeddings or decision logits for dev/bank/test parts; no job computes an
  accuracy. Decision models touch dev and bank only, never a test split (the WoS and LEDGAR test guards in
  run_decision.py stay in force anyway).
- dtype: float32 everywhere it fits, to match the laptop's CPU float32 caches. harrier-27b is the one exception
  (108 GB in float32 does not fit an 80 GB H100), so it runs in bfloat16 and is recorded as such.
- Waves W3, W5 and W6 are exploratory until Benjy adds them to a pre-registration (dated amendment).
"""
from __future__ import annotations

import argparse
import json

DATASETS = ["clinc150", "banking77", "hwu64", "massive_en"]
VARIANTS = ["name", "name_def_short", "name_def_long"]
# Modal list prices (2026-12-02, reports/GPU compute providers ...): GPU + a 4-core/32 GiB sidecar for H100,
# 2-core/16 GiB for L4. Per second; a container also bills its load time and a 60 s idle tail.
USD_PER_H = {"H100": 4.74, "L4": 0.96}
START_H = 2 / 60          # container start + image pull + Python/CUDA init, per job (assumed)

# 2026 open encoders up to 4B: the full Phase-1-style embedding set (4 datasets x all parts x 3 option texts).
# (encoder, GPU, est. hours per dataset incl. weight download; small models are load-bound)
SMALL = [("f2llm-v2-80m", "L4", 0.03), ("f2llm-v2-160m", "L4", 0.04), ("granite-r2-311m", "L4", 0.05),
         ("f2llm-v2-330m", "L4", 0.05), ("f2llm-v2-0.6b", "L4", 0.07), ("qwen3-embed-0.6b", "L4", 0.07),
         ("harrier-0.6b", "L4", 0.07), ("embeddinggemma-2", "L4", 0.07),
         ("f2llm-v2-1.7b", "H100", 0.04), ("f2llm-v2-4b", "H100", 0.06), ("qwen3-embed-4b", "H100", 0.06)]
# Bigger than 4B: registered in hubopt/encoders_gpu.py. One job per model covers all 4 datasets so the weights
# download once. (encoder, est. hours for all 4 datasets incl. download and load)
BIG = [("qwen3-embed-8b", 0.12), ("octen-8b", 0.12), ("f2llm-v2-8b", 0.12), ("f2llm-v2-14b", 0.18),
       ("harrier-27b", 0.30)]
# Open decision models (hubopt/decision.py). Same seeded samples and shard layout as the Colab CPU queue, so
# shards already scored on CPU are resumed, not redone.
DEC = [("kev-0.8b", 0.15), ("openjev-1.7b", 0.25), ("kev-4b", 0.45)]
# Kev-9B (added 2026-12-04, Kev v2): scaled from Kev-4B by parameter count; fp32 weights (36 GB) fit an H100.
DEC_9B = ("kev-9b", 1.0)
DEC_SHARDS = 10
# Measured on W4 (2026-12-04, H100, CLINC150 dev + dev_oos + bank, ~900 queries, K = 150): kev-4b 326 s, kev-9b
# 407 s, jeva-4b 75 s, all including model load. kev-0.8b and openjev-1.7b never ran on Modal: set at the kev-4b
# figure (an upper bound). W5/W5b scale these by the query count and x3 for the longer WoS/LEDGAR texts.
W4_H = {"kev-0.8b": 0.09, "openjev-1.7b": 0.09, "kev-4b": 326 / 3600, "kev-9b": 407 / 3600, "jeva-4b": 75 / 3600}
LONG = 3.0


def jobs() -> list[dict]:
    J = []
    # W0: parity gate. GPU float32 vs CPU float32 in the same container, on 512 texts per encoder family, and
    # decision logits for 5 queries. Pass: min cosine >= 0.9999 and identical argmax for every decision query.
    J.append(dict(id="w0__parity", wave="W0", kind="parity", gpu="H100", est_h=0.15,
                  encoders=["bge-large", "f2llm-v2-0.6b", "qwen3-embed-0.6b", "harrier-0.6b", "embeddinggemma-2"],
                  models=["kev-0.8b", "openjev-1.7b"]))
    # W1: finish the CLINC150 dev pilot (configs/pilot2026_dev.yaml). As of 2026-12-04 the laptop cache has all four
    # dev-pilot parts for every 0.6B-and-smaller encoder; F2LLM-1.7B lacks its bank, and the two 4B models have nothing.
    for e in ["f2llm-v2-1.7b", "f2llm-v2-4b", "qwen3-embed-4b"]:
        J.append(dict(id=f"w1__{e}__clinc150__dev", wave="W1", kind="embed", gpu="H100", est_h=0.05,
                      encoder=e, datasets=["clinc150"], eval_part="dev", variants=["name"]))
    # W2: 2026 encoders <= 4B, all 4 datasets, every part, 3 option texts (as the Colab "p2" jobs and the T4 notebook).
    # One job per encoder, not per dataset: parallel containers would otherwise download the same weights at once.
    for e, gpu, h in SMALL:
        J.append(dict(id=f"w2__{e}", wave="W2", kind="embed", gpu=gpu, est_h=4 * h, encoder=e, datasets=DATASETS,
                      eval_part="test", variants=VARIANTS))
    # W3: big encoders (BACKLOG K2: completes the size ladders for H3). Exploratory until pre-registered.
    for e, h in BIG:
        J.append(dict(id=f"w3__{e}", wave="W3", kind="embed", gpu="H100", est_h=h, encoder=e, datasets=DATASETS,
                      eval_part="test", variants=VARIANTS, dtype="bfloat16" if e == "harrier-27b" else "float32"))
    # W4: open decision models on CLINC150 dev (Arm B, open side): 600 dev, all dev OOS, 300 bank queries.
    # Kev-0.8B and OpenJev-1.7B are already complete in the laptop cache (scored on CPU); only Kev-4B is GPU-only.
    for m, h in DEC[2:] + [DEC_9B]:
        J.append(dict(id=f"w4__{m}__clinc150", wave="W4", kind="decision", gpu="H100", est_h=h, model=m,
                      runs=[dict(dataset="clinc150", parts=["dev", "dev_oos", "bank"], dev_n=600, bank_n=300,
                                 nshards=DEC_SHARDS)]))
    # Jeva-4B (LIQIIIII/Jeva-4B; runs through the authors' package in its own image, hub_modal.jeva_image). It encodes
    # each option once and caches it, so a query costs one state pass: much cheaper per query than Kev. Same samples.
    J.append(dict(id="w4__jeva-4b__clinc150", wave="W4", kind="jeva", gpu="H100", est_h=0.15, model="jeva-4b",
                  dtype="float32", runs=[dict(dataset="clinc150", parts=["dev", "dev_oos", "bank"], dev_n=600,
                                              bank_n=300)]))
    J.append(dict(id="w5__jeva-4b__wos+ledgar", wave="W5", kind="jeva", gpu="H100",
                  est_h=round(W4_H["jeva-4b"] * 2400 / 900 * LONG + 0.05, 2), model="jeva-4b",
                  dtype="float32", runs=[dict(dataset="wos", parts=["dev", "bank"], dev_n=1200, bank_n=300),
                                         dict(dataset="ledgar", parts=["dev", "bank"], dev_n=600, bank_n=300)]))
    # W5: the same open decision models on the two unsaturated sets where the decision APIs were tested (dev and
    # bank only, the same samples as the API pilot). Exploratory: do open pointer models show the WoS/LEDGAR pattern?
    for m, h in DEC:
        J.append(dict(id=f"w5__{m}__wos+ledgar", wave="W5", kind="decision", gpu="H100", est_h=round(W4_H[m] * 2400 / 900 * LONG, 2),
                     
                      model=m, runs=[dict(dataset="wos", parts=["dev", "bank"], dev_n=1200, bank_n=300, nshards=1),
                                     dict(dataset="ledgar", parts=["dev", "bank"], dev_n=600, bank_n=300, nshards=1)]))
    # W5b: Kev-9B on the same WoS/LEDGAR dev samples. Separate wave because it alone costs about as much as W5, and
    # one job per dataset so each stays under the 3 h container timeout (WoS 1,500 queries, LEDGAR 900, ~1.5x longer).
    m, h = DEC_9B
    for d, dev_n, q in [("wos", 1200, 1500), ("ledgar", 600, 900)]:
        J.append(dict(id=f"w5b__{m}__{d}", wave="W5b", kind="decision", gpu="H100", est_h=round(W4_H[m] * q / 900 * LONG, 2), model=m,
                      runs=[dict(dataset=d, parts=["dev", "bank"], dev_n=dev_n, bank_n=300, nshards=1)]))
    # W7 (added 2026-12-04, Benjy: "do full runs for things like JEVA"): Jeva-4B on the FULL dev (and dev_oos) and
    # bank parts of all six datasets, one job per dataset. dev_n/bank_n omitted = every row. Same per-query shuffle
    # seeds as W4/W5, and _jeva resumes by row index, so the W4/W5 sample rows are reused, not rescored. Never test.
    # Estimate: W4's 75 s per ~1,000 CLINC150 queries (load included), x LONG for WoS/LEDGAR texts.
    for d, n, long_ in [("clinc150", 8100, 1), ("banking77", 6000, 1), ("hwu64", 6076, 1), ("massive_en", 7033, 1),
                        ("wos", 12048, LONG), ("ledgar", 15000, LONG)]:
        parts = ["dev", "dev_oos", "bank"] if d == "clinc150" else ["dev", "bank"]
        J.append(dict(id=f"w7__jeva-4b__{d}__full", wave="W7", kind="jeva", gpu="H100",
                      est_h=round(W4_H["jeva-4b"] * n / 1000 * long_ + 0.05, 2), model="jeva-4b", dtype="float32",
                      runs=[dict(dataset=d, parts=parts)]))
    # W8 (added 2026-12-04, Benjy chose "Full dev (~$50-90)"; models <= 4B only): Kev-0.8B, OpenJev-1.7B and Kev-4B on
    # the FULL dev split (CLINC150 also dev_oos) of six datasets, bank 1,000 (first 1,000 of the same seeded
    # permutation, so the W4/W5 300-row banks are a subset). One job per model x dataset x shard so jobs run in
    # parallel and stay well under the 3 h timeout; run_decision.py checkpoints every 10 queries and
    # analyze_decision.py de-duplicates by query index across all shard files, so earlier sampled rows are reused.
    # Never test. Estimate: W4's measured per-query time (kev-4b; an upper bound for the two smaller models).
    for m in ["kev-0.8b", "openjev-1.7b", "kev-4b"]:
        for d, n_dev, long_, ns in [("clinc150", 3100, 1, 1), ("banking77", 1000, 1, 1), ("hwu64", 1076, 1, 1),
                                    ("massive_en", 2033, 1, 1), ("wos", 7048, LONG, 3), ("ledgar", 10000, LONG, 4)]:
            parts = ["dev", "dev_oos", "bank"] if d == "clinc150" else ["dev", "bank"]
            for sh in range(ns):
                J.append(dict(id=f"w8__{m}__{d}__full__s{sh}of{ns}", wave="W8", kind="decision", gpu="H100",
                              est_h=round(W4_H["kev-4b"] * (n_dev + 1000) / 1000 * long_ / ns + 0.03, 2), model=m,
                              runs=[dict(dataset=d, parts=parts, dev_n=0, bank_n=1000, nshards=ns, shards=[sh])]))
    # W9 (added 2026-12-04, Benjy: Modal spend is fine): the 2026 encoders <= 4B on WoS and LEDGAR, bare option
    # names, dev + bank only (eval_part "dev": runner.embed_dataset never encodes test), so the embedding side can be
    # compared with the W7/W8 decision models on the same dev split. Estimate: the per-dataset intent time x LONG.
    for e, gpu, h in SMALL:
        J.append(dict(id=f"w9__{e}__wos+ledgar", wave="W9", kind="embed", gpu=gpu, est_h=round(2 * h * LONG, 2),
                      encoder=e, datasets=["wos", "ledgar"], eval_part="dev", variants=["name"]))
    # W10 (added 2026-12-04): instruction ablation for Jeva-4B's weak WoS/LEDGAR results (raw 21.9 / 30.4 on W7).
    # Truncation and option-position bias are ruled out (max state 9,000 tokens; accuracy flat across gold
    # positions). Every decision model was asked the intent question; this reruns the first 1,000 dev rows of the
    # seeded permutation with a question that fits each dataset, written to "name__instr" files. Dev only.
    for d, q in [("wos", "Which research area is this paper abstract about?"),
                 ("ledgar", "Which type of contract provision is this clause?")]:
        J.append(dict(id=f"w10__jeva-4b__{d}__instr", wave="W10", kind="jeva", gpu="H100",
                      est_h=round(W4_H["jeva-4b"] * LONG + 0.05, 2), model="jeva-4b", dtype="float32",
                      runs=[dict(dataset=d, parts=["dev"], dev_n=1000, instructions=q, tag="instr")]))
    # W6: K = 1,000 (Jeva-4B, O*NET). Blocked: no dataset loader, no Jeva runner, no pre-registration amendment.
    J.append(dict(id="w6__k1000", wave="W6", kind="blocked", gpu="H100", est_h=1.5,
                  blocked="needs an O*NET loader in hubopt/data.py, a Jeva-4B runner in hubopt/decision.py, and a "
                          "dated pre-registration amendment (reports/K1000 ... section 6)"))
    return J


def cost(j: dict) -> float:
    return (j["est_h"] + START_H) * USD_PER_H[j["gpu"]]


def summary(J: list[dict]) -> str:
    out, waves = [], sorted({j["wave"] for j in J})
    tot = 0.0
    for w in waves:
        jw = [j for j in J if j["wave"] == w]
        c = sum(cost(j) for j in jw if j["kind"] != "blocked")
        gh = {g: sum(j["est_h"] for j in jw if j["gpu"] == g and j["kind"] != "blocked") for g in USD_PER_H}
        tot += c
        par = min(10, len(jw))
        wall = max(j["est_h"] for j in jw) if len(jw) <= 10 else sum(j["est_h"] for j in jw) / 10
        if jw[0]["kind"] == "blocked":
            out.append(f"{w}: BLOCKED, not runnable: {jw[0]['blocked']}")
            continue
        note = ""
        out.append(f"{w}: {len(jw):3d} jobs | H100 {gh['H100']:.2f} h, L4 {gh['L4']:.2f} h | est ${c:5.2f} "
                   f"(x2 for a safe cap ${2 * c:5.2f}) | wall ~{60 * (wall + START_H):.0f} min on {par} GPUs{note}")
    out.append(f"ALL runnable waves: est ${tot:.2f} (safe cap ${2 * tot:.2f}); Modal Starter includes $30/month credit")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    J = [j for j in jobs() if not a.wave or j["wave"] == a.wave]
    if a.json:
        print(json.dumps(J, indent=1))
    else:
        print(summary(J))
        for j in J:
            what = j.get("encoder") or j.get("model") or ",".join(j.get("encoders", []))
            print(f"  {j['id']:40s} {j['kind']:8s} {j['gpu']:5s} {j['est_h']:.2f} h  ${cost(j):.2f}  {what}")
