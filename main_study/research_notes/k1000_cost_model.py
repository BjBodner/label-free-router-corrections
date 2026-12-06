"""Cost and time model for a K~1,000 hubness extension (2026-12-01).

Every assumption is a named constant below; prices were checked on 2026-12-01 (sources in
reports/K1000 models datasets and costs.md). Run:  python research_notes/k1000_cost_model.py
Prints markdown tables; nothing is called or spent.
"""
from __future__ import annotations

M = 1e6

# ---------------------------------------------------------------- dataset shape
K = 1_000
PER_OPTION = 100                      # labelled queries per option (the "100k" brief)
N_LABELLED = K * PER_OPTION           # 100k: 30k test / 10k val / 60k train (bank pool)
N_TEST, N_VAL, N_TRAIN = 30_000, 10_000, 60_000
N_OOS = 3_000
OVERGEN = 1.20                        # generate 20% extra; verification drops ~10-20%

Q_TOK = 20                            # tokens per query
OPT_TOK = {"name": 5, "name_def": 25, "name_long": 80}
DEC_OPT_TOK = 28                      # name_def + delimiters inside a decision-model prompt
DEC_FIXED = 35                        # query + instruction per choice question

# ---------------------------------------------------------------- prices, USD per 1M tokens
# (input, output, batch multiplier, cache-hit input)
LLM = {
    "Claude Haiku 5.5":   (0.10, 0.50, 0.5, 0.01),
    "Claude Sonnet 5.5":  (2.00, 10.0, 0.5, 0.10),
    "Claude Opus 5.5":    (4.00, 20.0, 0.5, 0.20),
    "GPT-6-luna":         (0.10, 0.50, 0.5, 0.01),
    "GPT-6.1-terra":      (1.00, 5.00, 0.5, 0.05),
    "Gemini 3.8 Flash":   (0.75, 3.75, 0.5, 0.075),   # doubles on 2027-01-01
    "DeepSeek V4.1-Flash": (0.15, 0.60, 1.0, 0.003),  # off-peak, no batch API
}
EMBED_API = {  # per 1M input tokens (list, not batch)
    "openai text-embedding-3-small": 0.02, "openai text-embedding-3-large": 0.13,
    "gemini-embedding-2": 0.20, "voyage-4-large": 0.12, "voyage-4-lite": 0.02,
    "cohere embed-5 pro": 0.12, "cohere embed-5 fast": 0.08,
}
DECISION_API = {"Jev 1.14": 0.042, "Microsoft-Decision-1": 0.042,
                "gemini-decision-1": 0.10, "OpenAI Decisions (gpt-6-luna)": 0.10}
GPU_HR = {"H100 (RunPod community)": 2.69, "A100 80GB (RunPod community)": 1.39,
          "L4 (RunPod community)": 0.44, "T4 (Colab free)": 0.0}


def fmt(x): return f"${x:,.2f}" if x < 100 else f"${x:,.0f}"


# ================================================================ 1. generation
def generation():
    n_gen = (N_LABELLED + N_OOS) * OVERGEN
    calls_gen = n_gen / 25                                  # 25 queries per call
    gen_in, gen_out = calls_gen * 1_500, calls_gen * 900    # tool card + 5 neighbours + persona spec
    think_out = calls_gen * 1_000                           # optional extended thinking
    opt_in, opt_out = K * 1.1 * 800, K * 1.1 * 250          # write name_def / name_long per option
    ver_in, ver_out = n_gen * 2 * 700, n_gen * 2 * 8        # 2 judges, gold + 9 BM25 neighbours
    print("\n## Generation (LLM, batch API where offered)\n")
    print(f"{n_gen:,.0f} queries generated in {calls_gen:,.0f} calls; "
          f"tokens: gen {gen_in/M:.1f}M in / {gen_out/M:.1f}M out, verify {ver_in/M:.0f}M in.\n")
    print("| Generator | options + queries | + thinking | verify with 2 judges of this model |")
    print("|---|---|---|---|")
    for m, (pi, po, b, _) in LLM.items():
        g = ((gen_in + opt_in) * pi + (gen_out + opt_out) * po) / M * b
        t = think_out * po / M * b
        v = (ver_in * pi + ver_out * po) / M * b
        print(f"| {m} | {fmt(g)} | {fmt(g + t)} | {fmt(v)} |")


# ================================================================ 2. evaluation
def evaluation():
    n_q = N_LABELLED + N_OOS
    emb_tok = n_q * Q_TOK + K * sum(OPT_TOK.values())
    print(f"\n## Embedding APIs (Arm A): {emb_tok/M:.2f}M tokens per model "
          f"({n_q:,} queries + {K:,} options x 3 texts)\n")
    print("| Model | Cost |\n|---|---|")
    for m, p in EMBED_API.items():
        print(f"| {m} | {fmt(emb_tok * p / M)} |")

    # open encoders: texts/s, uncontended. Anchor: BGE-large did ~10.7k CLINC texts in ~6 min
    # on a 4-core CPU (proposal pilot) -> ~30/s. Larger models scaled ~1/params.
    n_txt = n_q + 3 * K
    cpu = {"bge-small (33M)": 250, "bge-large / e5 / gte (335M)": 30, "0.6B class": 15,
           "1.7B": 5, "4B": 2}
    gpu_h100 = {"Qwen3-Emb-8B / F2LLM-v2-8B / Octen-8B": 1_000, "F2LLM-v2-14B": 500,
                "harrier-oss-v1-27b": 280}
    print(f"\n## Open encoders: {n_txt:,} texts per model\n")
    print("| Model | Where | Throughput (texts/s) | Time | Cost |\n|---|---|---|---|---|")
    for m, r in cpu.items():
        print(f"| {m} | laptop CPU, idle | ~{r} | {n_txt/r/3600:.1f} h | $0 |")
    for m, r in gpu_h100.items():
        h = n_txt / r / 3600 + 0.5                          # +30 min load/setup
        print(f"| {m} | rented H100 | ~{r} | {h:.1f} h | {fmt(h * GPU_HR['H100 (RunPod community)'])} |")

    # decision APIs: scaled Arm B design at K in {64, 250, 1000} (250 fits the 255-option cap)
    design = [(64, 3, 1_000 + 300 + 500), (250, 3, 1_000 + 300 + 500), (1_000, 1, 1_000 + 300 + 1_000)]
    arm_b = sum(s * n * (k * DEC_OPT_TOK + DEC_FIXED) for k, s, n in design)
    n_arm_b = sum(s * n for _, s, n in design)
    full = (N_TEST + N_OOS + 5_000) * (K * DEC_OPT_TOK + DEC_FIXED)
    print(f"\n## Decision-model APIs (Arm B)\n\nScaled Arm B: {n_arm_b:,} choice questions, "
          f"{arm_b/M:.0f}M input tokens. Full test at K=1,000: {full/M:,.0f}M tokens.\n")
    print("| Model | Scaled Arm B | Full test set |\n|---|---|---|")
    for m, p in DECISION_API.items():
        print(f"| {m} | {fmt(arm_b * p / M)} | {fmt(full * p / M)} |")

    # self-hosted decision models. FLOPs ~ 2 * params * tokens; effective throughput assumed
    # 25 TFLOPS (T4 fp16) and 350 TFLOPS (H100 bf16). Jeva encodes options independently, so the
    # option memory is computed once and each question costs ~one short query pass + the head.
    eff = {"T4 (Colab free)": 25e12, "H100 (RunPod community)": 350e12}
    print("\n## Self-hosted decision models\n")
    print("| Model | Questions | GPU | Time | Cost |\n|---|---|---|---|---|")
    for m, params, tok_per_q, nq in [
            ("Jeva-4B, cached option memory, full test", 4e9, 200, N_TEST + N_OOS + 5_000),
            ("Kev-4B, joint encoding, scaled Arm B", 4e9, arm_b / n_arm_b, n_arm_b),
            ("Kev-4B, joint encoding, full test", 4e9, K * DEC_OPT_TOK + DEC_FIXED, N_TEST + N_OOS + 5_000)]:
        for g, f in eff.items():
            h = 2 * params * tok_per_q * nq / f / 3600 + 0.5
            print(f"| {m} | {nq:,} | {g} | {h:,.1f} h | {fmt(h * GPU_HR[g])} |")

    # generative LLM as classifier (argmax only; no logprobs). Options block cached.
    n_cls = N_TEST + N_OOS
    print(f"\n## Generative LLM as a {K:,}-way classifier ({n_cls:,} queries, ~{K*DEC_OPT_TOK/1000:.0f}k-token prompt)\n")
    print("| Model | Cached option block (8 fixed orders) | No caching, batch (order shuffled per query) |")
    print("|---|---|---|")
    for m, (pi, po, b, ch) in LLM.items():
        opt = K * DEC_OPT_TOK
        cached = n_cls * (opt * ch + DEC_FIXED * pi + 15 * po) / M
        nocache = n_cls * ((opt + DEC_FIXED) * pi + 15 * po) / M * b
        print(f"| {m} | {fmt(cached)} | {fmt(nocache)} |")


if __name__ == "__main__":
    generation()
    evaluation()
