"""One place for every scored result so far: every model x dataset x technique, with model type, split and gain over raw.

    python research_notes/consolidated/build_consolidated.py     -> results/consolidated/*.csv, *.png, report.html

Reads only finished result files; scores nothing, calls nothing. Sources (all already on disk, 2026-12-04):
- Embeddings, test, K sweep 8/16/32/full: results/ext_test/rows_merged.csv (option text name_def; its raw at full K equals
  phase2/cells.csv exactly in all 32 cells). Subsets averaged per K.
- 2026 open embedders, full dev, K 8/16/32/60/full, cosine-space corrections: hub-options results/dev2026_intent/*/cells.csv
  (4 intent sets), results/dev2026_topic/*/cells.csv (WoS, LEDGAR) and results/dev2026_h27/*/cells.csv (harrier-27B, 4 intent sets), bare names. The older CLINC150 pilot
  (pilot2026_dev) is kept only for its Matryoshka-256 rows.
- The same encoders with the probability-space techniques (kNN smoothing, EM prior, every "+ prior"...): hub-options
  results/embed_dev/embed_all_methods.csv, full K. Techniques the cosine grid already has (CSLS, inverted softmax,
  Sinkhorn, option prior) are taken from the grid, not from here.
- Decision models (API and open), dev 600, full K, 4 intent sets: results/api_dev/arm_b_all_methods.csv.
- Decision models, test, K 8/32/60/150 (CLINC150, MASSIVE): results/arm_b/cells.csv (Arm B, H9).
- Decision APIs off the ceiling, dev 600: results/api_dev/unsat_corrections.csv + unsat_screen.csv (raw).
- WoS dev 1,200, 7 decision APIs: results/api_dev/wos_more_models_per_model.csv (raw and CSLS only).
Gains are accuracy points over raw in the same cell (same model, dataset, K, split, sample).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
HO = Path("C:/repos/hub-options/results")
OUT = R / "consolidated"
OUT.mkdir(parents=True, exist_ok=True)

EMB_OPEN, EMB_API = "Embedding (open)", "Embedding (API)"
DEC_OPEN, DEC_API = "Decision model (open weights)", "Decision model (API)"
MODELS = {   # name: (display, type, fine-grained)
    "bge-small": ("BGE-small v1.5", EMB_OPEN, "bi-encoder, BERT-small 33M"),
    "bge-large": ("BGE-large v1.5", EMB_OPEN, "bi-encoder, BERT-large 335M"),
    "e5-large": ("E5-large v2", EMB_OPEN, "bi-encoder, BERT-large 335M"),
    "gte-large": ("GTE-large", EMB_OPEN, "bi-encoder, BERT-large 335M"),
    "modernbert": ("ModernBERT-embed", EMB_OPEN, "bi-encoder, ModernBERT-base 149M"),
    "openai-small": ("OpenAI 3-small", EMB_API, "closed, text-embedding-3-small"),
    "openai-large": ("OpenAI 3-large", EMB_API, "closed, text-embedding-3-large"),
    "gemini": ("Gemini embedding", EMB_API, "closed, Google gemini-embedding"),
    "f2llm-v2-0.6b": ("F2LLM-v2 0.6B", EMB_OPEN, "decoder-LLM embedder, Qwen3 base"),
    "f2llm-v2-0.6b-d256": ("F2LLM-v2 0.6B d256", EMB_OPEN, "decoder-LLM embedder, Matryoshka 256-d"),
    "f2llm-v2-330m-d256": ("F2LLM-v2 330M d256", EMB_OPEN, "decoder-LLM embedder, Matryoshka 256-d"),
    "f2llm-v2-160m-d256": ("F2LLM-v2 160M d256", EMB_OPEN, "decoder-LLM embedder, Matryoshka 256-d"),
    "f2llm-v2-80m-d256": ("F2LLM-v2 80M d256", EMB_OPEN, "decoder-LLM embedder, Matryoshka 256-d"),
    "granite-r2-311m": ("Granite-embed r2 311M", EMB_OPEN, "bi-encoder, ModernBERT 311M, multilingual"),
    "harrier-0.6b": ("Harrier-OSS v1 0.6B", EMB_OPEN, "decoder-LLM embedder"),
    "qwen3-embed-0.6b": ("Qwen3-Embedding 0.6B", EMB_OPEN, "decoder-LLM embedder, Qwen3"),
    "f2llm-v2-80m": ("F2LLM-v2 80M", EMB_OPEN, "decoder-LLM embedder, full dim"),
    "f2llm-v2-160m": ("F2LLM-v2 160M", EMB_OPEN, "decoder-LLM embedder, full dim"),
    "f2llm-v2-330m": ("F2LLM-v2 330M", EMB_OPEN, "decoder-LLM embedder, full dim"),
    "f2llm-v2-1.7b": ("F2LLM-v2 1.7B", EMB_OPEN, "decoder-LLM embedder, Qwen3 base"),
    "f2llm-v2-4b": ("F2LLM-v2 4B", EMB_OPEN, "decoder-LLM embedder, Qwen3 base"),
    "qwen3-embed-4b": ("Qwen3-Embedding 4B", EMB_OPEN, "decoder-LLM embedder, Qwen3"),
    "embeddinggemma-2": ("EmbeddingGemma 2", EMB_OPEN, "decoder-LLM embedder, Gemma"),
    "qwen3-embed-8b": ("Qwen3-Embedding 8B", EMB_OPEN, "decoder-LLM embedder, Qwen3; > 4B reference"),
    "octen-8b": ("Octen-Embedding 8B", EMB_OPEN, "decoder-LLM embedder; > 4B reference"),
    "f2llm-v2-8b": ("F2LLM-v2 8B", EMB_OPEN, "decoder-LLM embedder; > 4B reference"),
    "f2llm-v2-14b": ("F2LLM-v2 14B", EMB_OPEN, "decoder-LLM embedder; > 4B reference"),
    "harrier-27b": ("Harrier-OSS v1 27B", EMB_OPEN, "decoder-LLM embedder, bf16; > 4B reference"),
    "kev-0.8b": ("Kev-0.8B v1.0", DEC_OPEN, "pointer LM, LoRA on Qwen3.5-0.8B-Base, run locally"),
    "openjev-1.7b": ("OpenJev-1.7B", DEC_OPEN, "open Jev-style pointer LM, 1.7B, run locally"),
    "kev-4b": ("Kev-4B v1.0", DEC_OPEN, "pointer LM, LoRA on Qwen3.5-4B, run on Modal H100"),
    "kev-9b": ("Kev-9B v2", DEC_OPEN, "pointer LM, LoRA on Qwen3.5-9B-Base, run on Modal H100"),
    "jeva-4b": ("Jeva-4B", DEC_OPEN, "4B decision model, options encoded once and cached, run on Modal H100"),
    "or-kev-4b": ("Kev-4B (OpenRouter)", DEC_API, "open weights served by API, LoRA on Qwen3.5-4B"),
    "jev-1.14": ("Jev 1.14", DEC_API, "closed, Typesafe System One"),
    "openai-decisions": ("OpenAI Decisions", DEC_API, "closed, gpt-6-luna"),
    "gemini-decision-1": ("Gemini Decision 1", DEC_API, "closed, Google"),
    "or-ms-decision-1": ("Microsoft Decision-1", DEC_API, "Qwen3.5-9B backbone, via OpenRouter"),
    "or-d1-ultra": ("Liquid d1-ultra", DEC_API, "closed, Liquid AI, via OpenRouter"),
    "or-drex-v2": ("nace.ai DREX v2.0", DEC_API, "closed, via OpenRouter"),
    "or-clef-flash": ("Cloudflare Clef-flash", DEC_API, "Qwen3.5-9B backbone, via OpenRouter"),
    "pplx-decider": ("Perplexity Decider v1.2", DEC_API, "Perplexity decider family (27B open sibling)"),
    "pplx-decider-flash": ("Perplexity Decider-flash v1.2", DEC_API, "smaller Perplexity decider"),
}
ARMB = {"gemini": "gemini-decision-1", "jev": "jev-1.14", "openai": "openai-decisions", "msd": "ms-decision-1"}
MODELS["ms-decision-1"] = ("Microsoft Decision-1 (Foundry)", DEC_API, "Qwen3.5-9B backbone, Azure Foundry")
DATASETS = {"clinc150": ("CLINC150", "intent"), "banking77": ("BANKING77", "intent"), "hwu64": ("HWU64", "intent"),
            "massive_en": ("MASSIVE en", "intent"), "wos": ("Web of Science", "topic"), "ledgar": ("LEDGAR", "contract clause"),
            "mtop_en": ("MTOP en", "intent"), "empathetic": ("EmpatheticDialogues", "emotion"),
            "massive_am": ("MASSIVE am", "intent"), "massive_sw": ("MASSIVE sw", "intent")}
TECH = {  # canonical name: display
    "raw": "Raw", "centring": "Centring", "whitening": "Whitening", "csls": "CSLS", "inverted_softmax": "Inverted softmax",
    "centring_inverted_softmax": "Centring + IS", "sinkhorn": "Sinkhorn", "option_prior": "Option prior",
    "knn_smooth": "kNN smoothing", "proto_refine": "Prototype refine", "nnn": "NNN", "em_prior": "EM prior",
    "raw+prior": "Raw + prior", "sinkhorn+prior": "Sinkhorn + prior", "knn_smooth+prior": "kNN smoothing + prior",
    "t3a": "T3A", "t3a_raw": "T3A (raw base)", "t3a+prior": "T3A + prior",
}
CORE = ["centring", "whitening", "csls", "inverted_softmax", "centring_inverted_softmax", "sinkhorn", "option_prior",
        "knn_smooth", "em_prior", "raw+prior", "sinkhorn+prior", "knn_smooth+prior"]
FULLK = {"clinc150": 150, "banking77": 77, "hwu64": 64, "massive_en": 60}


def rows():
    out = []

    def add(model, dataset, K, split, n, tech, acc, src, full):
        out.append(dict(model=model, dataset=dataset, K=int(K), split=split, n=n, technique=tech, acc=acc, source=src,
                        full_K=full))

    e = pd.read_csv(R / "ext_test/rows_merged.csv")
    e["correction"] = e.correction.str.replace("^x_", "", regex=True)
    g = e.groupby(["encoder", "dataset", "K", "correction"]).agg(acc=("accuracy", "mean"), n=("n_in", "mean")).reset_index()
    for r in g.itertuples():
        add(r.encoder, r.dataset, r.K, "test", round(r.n), r.correction, r.acc, "ext_test/rows_merged.csv",
            r.K == FULLK[r.dataset])

    grid = [f for g in ("dev2026_intent", "dev2026_topic", "dev2026_h27") for f in sorted((HO / g).glob("*/cells.csv"))[-1:]]
    G = pd.concat([pd.read_csv(f).assign(src=f"hub-options {f.parent.parent.name}") for f in grid]) if grid else None
    seen = set(G.encoder) if G is not None else set()
    p = pd.read_csv(HO / "pilot2026_dev/8a3cfff907fc/cells.csv")
    for r in p.itertuples():
        if r.encoder == "bge-large" or r.encoder in seen:
            continue      # BGE-large's test numbers are above; the full-dim 2026 encoders come from the dev grids
        add(r.encoder, r.dataset, r.K, "dev", None, r.correction, r.acc, "hub-options pilot2026_dev", r.K == 150)
    gk = set()
    if G is not None:
        kmax = G.groupby("dataset").K.max()
        for r in G.itertuples():
            gk.add((r.encoder, r.dataset, r.correction))
            add(r.encoder, r.dataset, r.K, "dev (full)", None, r.correction, r.acc, r.src, r.K == kmax[r.dataset])
    for ea in sorted((HO / "embed_dev").glob("embed_all_methods*.csv")):   # intent sets; *_topic = WoS, LEDGAR
        for r in pd.read_csv(ea).itertuples():
            if r.method != "raw" and (r.encoder, r.dataset, r.method) in gk:
                continue  # the cosine-space version from the grid is the one reported
            add(r.encoder, r.dataset, r.K, "dev (full)", r.n_dev, r.method, r.acc, "hub-options embed_all_methods.csv", True)

    # open decision models on the FULL dev split (Modal W7/W8, hub-options scripts/score_full_dev.py, bank 1,000)
    fd = pd.read_csv(HO / "decision/full_dev_all_methods.csv")
    full_pairs = set(zip(fd.model, fd.dataset))
    for r in fd.itertuples():
        add(r.model, r.dataset, r.K, "dev (full)", r.n_dev, r.method, r.acc, "hub-options full_dev_all_methods.csv", True)
    a = pd.read_csv(R / "api_dev/arm_b_all_methods.csv")
    for r in a.itertuples():
        if (r.model, r.dataset) in full_pairs:
            continue   # superseded by the full-dev run of the same model
        add(r.model, r.dataset, FULLK[r.dataset], "dev", r.n_dev, r.method, r.acc, "api_dev/arm_b_all_methods.csv", True)
    w4 = pd.read_csv(HO / "decision/arm_b_all_methods_w4open.csv")
    for r in w4[(w4.model == "kev-9b")].itertuples():   # > 4B: reference row from the W4 sample only
        add(r.model, r.dataset, FULLK[r.dataset], "dev", r.n_dev, r.method, r.acc, "hub-options arm_b_all_methods_w4open.csv", True)

    b = pd.read_csv(R / "arm_b/cells.csv")
    b = b.groupby(["model", "dataset", "K", "correction"]).agg(acc=("accuracy", "mean"), n=("n_in", "mean")).reset_index()
    for r in b.itertuples():
        add(ARMB[r.model], r.dataset, r.K, "test", round(r.n), r.correction, r.acc, "arm_b/cells.csv (K sweep)",
            False)   # K-curve only; the dev screen above is the full-K row for these models

    s = pd.read_csv(R / "api_dev/unsat_screen.csv").set_index(["dataset", "model"])
    u = pd.read_csv(R / "api_dev/unsat_corrections.csv")
    for (d, m), x in u.groupby(["dataset", "model"]).first().iterrows():   # raw = the acc_raw the gains were taken from
        add(m, d, s.loc[(d, m), "K"], "dev", x.n_dev, "raw", x.acc_raw, "api_dev/unsat_corrections.csv", True)
    for r in u.itertuples():
        add(r.model, r.dataset, s.loc[(r.dataset, r.model), "K"], "dev", r.n_dev, r.method, r.acc,
            "api_dev/unsat_corrections.csv", True)

    w = pd.read_csv(R / "api_dev/wos_more_models_per_model.csv")
    for r in w[w.group == "new"].itertuples():   # the 3 original APIs are in unsat_corrections with every method
        add(r.model, "wos", 142, "dev", r.n, "raw", r.acc_raw, "api_dev/wos_more_models_per_model.csv", True)
        add(r.model, "wos", 142, "dev", r.n, "csls", r.acc_raw + r.C2_diff, "api_dev/wos_more_models_per_model.csv", True)
    # T3A (X5, X5-ext, decision models; exploratory, hashed). Full option set only.
    x = pd.read_csv(R / "x5/rows.csv")
    x = x[(x.variant == "full") & (x.correction.isin(["x5_t3a", "x5_t3a_rawbase"]))]
    for r in x.itertuples():
        add(r.encoder, r.dataset, r.K, "test", r.n_in, {"x5_t3a": "t3a", "x5_t3a_rawbase": "t3a_raw"}[r.correction],
            r.accuracy, "x5/rows.csv", True)
    xa = pd.read_csv(R / "x5/api_rows.csv")
    for r in xa[xa.correction.isin(["x5_t3a", "x5_t3a_rawbase"])].itertuples():
        add(r.encoder, r.dataset, FULLK[r.dataset], "test", None,
            {"x5_t3a": "t3a", "x5_t3a_rawbase": "t3a_raw"}[r.correction], r.accuracy, "x5/api_rows.csv", True)
    dt = pd.read_csv(R / "x5/decision_t3a.csv")
    dt = dt[dt.method.isin(["t3a", "t3a_raw", "t3a+prior"])]
    for r in dt[dt["sample"] == "open"].itertuples():
        add(r.model, r.dataset, int(fd[fd.dataset == r.dataset].K.iloc[0]), "dev (full)", r.n_dev,
            r.method, r.acc, "x5/decision_t3a.csv (open)", True)
    for r in dt[dt["sample"] == "hosted"].itertuples():
        if (r.model, r.dataset) in full_pairs:
            continue   # as above: the full-dev run supersedes the 600-query sample for the open models
        add(r.model, r.dataset, FULLK[r.dataset], "dev", r.n_dev, r.method, r.acc, "x5/decision_t3a.csv (hosted)", True)
    L = pd.DataFrame(out)
    # Suspected train-set contamination: EmbeddingGemma 2 scores 99.0% raw on BANKING77 dev (other encoders 60-82%),
    # and this BANKING77 dev set is carved from the train split. Kept in the long table, left out of every summary.
    L["flag"] = np.where((L.model == "embeddinggemma-2") & (L.dataset == "banking77"), "suspect: train contamination", "")
    raw = L[L.technique == "raw"].set_index(["model", "dataset", "K", "split", "source"]).acc
    key = list(zip(L.model, L.dataset, L.K, L.split, L.source))
    L["gain_pts"] = 100 * (L.acc - raw.reindex(key).to_numpy())
    REF = {"x5/rows.csv": "ext_test/rows_merged.csv", "x5/api_rows.csv": "ext_test/rows_merged.csv",
           "x5/decision_t3a.csv (open)": "hub-options full_dev_all_methods.csv",
           "x5/decision_t3a.csv (hosted)": "api_dev/arm_b_all_methods.csv"}
    for src, ref in REF.items():
        m = L.source == src
        rr = L[(L.technique == "raw") & (L.source == ref) & L.full_K].drop_duplicates(["model", "dataset", "split"])
        rr = rr.set_index(["model", "dataset", "split"]).acc
        k = list(zip(L.loc[m, "model"], L.loc[m, "dataset"], L.loc[m, "split"]))
        L.loc[m, "gain_pts"] = 100 * (L.loc[m, "acc"].to_numpy() - rr.reindex(k).to_numpy())
        assert L.loc[m, "gain_pts"].notna().all(), src
    L["type"] = L.model.map(lambda m: MODELS[m][1])
    L["model_desc"] = L.model.map(lambda m: MODELS[m][2])
    L["model_name"] = L.model.map(lambda m: MODELS[m][0])
    L["dataset_name"] = L.dataset.map(lambda d: DATASETS[d][0])
    return L


def fmt_range(x):
    x = x.dropna()
    if x.empty:
        return "—"
    if len(x) == 1:
        return f"{x.iloc[0]:+.1f}"
    return f"{x.mean():+.1f} ({x.min():+.1f} to {x.max():+.1f})"


def tables(L):
    L = L[L.flag == ""]
    F = L[L.full_K]
    techs = [t for t in CORE if t in set(F.technique)]
    # T1: model x dataset, raw accuracy and gain per technique
    piv = F.pivot_table(index=["type", "model", "dataset", "split", "K"], columns="technique", values="gain_pts", aggfunc="mean")
    rawacc = F[F.technique == "raw"].groupby(["type", "model", "dataset", "split", "K"]).acc.mean() * 100
    T1 = pd.concat([rawacc.rename("raw_acc"), piv[techs]], axis=1).reset_index()
    T1.insert(1, "model_name", T1.model.map(lambda m: MODELS[m][0]))
    T1.insert(2, "type_fine", T1.model.map(lambda m: f"{MODELS[m][1]} ({MODELS[m][2]})"))
    T1["dataset"] = T1.dataset.map(lambda d: DATASETS[d][0])
    # T3: per model, gain mean (min to max) over datasets, per technique
    T3 = F[F.technique.isin(techs)].groupby(["type", "model", "technique"]).gain_pts.apply(fmt_range).unstack()[techs]
    nd = F[F.technique == "raw"].groupby(["type", "model"]).dataset.nunique().rename("n_datasets")
    T3 = pd.concat([nd, T3], axis=1).reset_index()
    T3.insert(1, "model_name", T3.model.map(lambda m: MODELS[m][0]))
    T3.insert(2, "type_fine", T3.model.map(lambda m: f"{MODELS[m][1]} ({MODELS[m][2]})"))
    # T4: per dataset x model type, gain mean (min to max) over models, per technique
    T4 = F[F.technique.isin(techs)].groupby(["dataset", "type", "technique"]).gain_pts.apply(fmt_range).unstack()[techs]
    nm = F[F.technique == "raw"].groupby(["dataset", "type"]).model.nunique().rename("n_models")
    T4 = pd.concat([nm, T4], axis=1).reset_index()
    T4["dataset"] = T4.dataset.map(lambda d: f"{DATASETS[d][0]} (K = {int(F[F.dataset == d].K.iloc[0])})")
    # T2: technique overall, mean (min to max) over every model x dataset at full K, by model type
    T2 = F[F.technique.isin(techs)].groupby(["type", "technique"]).gain_pts.apply(fmt_range).unstack()[techs].reset_index()
    return T1, T2, T3, T4, techs


def kbucket(k):
    return {8: 8, 16: 16, 32: 32}.get(k, 68 if 60 <= k <= 77 else 150 if k == 150 else np.nan)


def k_plot(L):
    K = L[(L.technique != "raw") & (L.flag == "")].copy()
    K["Kb"] = K.K.map(kbucket)
    K = K.dropna(subset=["Kb", "gain_pts"])
    K["grp"] = K.type.str.replace(" (open weights)", "").str.replace(" (API)", " (API)")
    groups = [(EMB_OPEN, "#0072B2"), (EMB_API, "#56B4E9"), (DEC_API, "#E69F00")]
    show = ["csls", "inverted_softmax", "sinkhorn", "option_prior", "centring", "centring_inverted_softmax",
            "whitening", "knn_smooth", "em_prior"]
    agg = K[K.type.isin([g for g, _ in groups])].groupby(["technique", "type", "Kb"]).gain_pts.agg(
        ["mean", "min", "max", "count"]).reset_index()
    agg.to_csv(OUT / "k_curve.csv", index=False)
    fig, axes = plt.subplots(3, 3, figsize=(12, 10.5), sharex=True)
    for ax, t in zip(axes.flat, show):
        for g, c in groups:
            d = agg[(agg.technique == t) & (agg.type == g)].sort_values("Kb")
            if d.empty:
                continue
            ax.fill_between(d.Kb, d["min"], d["max"], color=c, alpha=0.15, linewidth=0)
            ax.plot(d.Kb, d["mean"], color=c, lw=2, marker="o", ms=4, label=g)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_title(TECH[t], fontsize=11)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 68, 150], ["8", "16", "32", "60–77", "150"])
        ax.grid(axis="y", color="#eee")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Gain over raw (accuracy points)")
    axes.flat[-1].text(0.02, 0.04, "own y-scale: EM prior collapses", transform=axes.flat[-1].transAxes, fontsize=8,
                       color="#555")
    for ax in axes[-1]:
        ax.set_xlabel("Number of options K")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Gain of each technique as the option count grows: mean line, min–max band over models × datasets",
                 y=0.995, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "gain_vs_K.png", dpi=150)
    return agg


def full_breakdown(L):
    F = L[L.full_K & (L.technique != "raw")]
    order = {EMB_OPEN: 0, EMB_API: 1, DEC_OPEN: 2, DEC_API: 3}
    tcount = F.groupby("technique").size().sort_values(ascending=False).index.tolist()
    E = F.pivot_table(index=["model", "dataset", "split", "K"], columns="technique", values="gain_pts", aggfunc="mean")[tcount]
    E = E.rename(columns=lambda t: TECH.get(t, t)).reset_index()
    E.insert(0, "o", E.model.map(lambda m: order[MODELS[m][1]]))
    E = E.sort_values(["o", "model", "dataset"]).drop(columns="o")
    E.insert(1, "model_name", E.model.map(lambda m: MODELS[m][0]))
    E.insert(2, "type_fine", E.model.map(lambda m: f"{MODELS[m][1]} ({MODELS[m][2]})"))
    E["dataset"] = E.dataset.map(lambda d: DATASETS[d][0])
    E.to_csv(OUT / "table_E_full_breakdown.csv", index=False)
    return E


def jeva_note():
    f = HO / "decision/w10_jeva_instruction.csv"
    if not f.exists():
        return ""
    w = pd.read_csv(f)
    li = "".join(f"<li>{DATASETS[r.dataset][0]} (n = {r.n_dev}): {100 * r.acc_intent_q:.1f}% with the intent question, "
                 f"{100 * r.acc_dataset_q:.1f}% with \"{r.question}\" ({100 * r.gain:+.1f} points, 95% CI "
                 f"{100 * r.gain_lo:+.1f} to {100 * r.gain_hi:+.1f})</li>" for r in w.itertuples())
    return ("<h2>Note. Jeva-4B on WoS and LEDGAR</h2><p>Jeva-4B's raw accuracy on WoS and LEDGAR is far below Kev's and "
            "the APIs'. Input truncation is ruled out (Jeva's limit is 9,000 tokens) and so is option-position bias (accuracy "
            "is flat across the gold option's position). Every decision model is asked the intent question \"Which intent "
            "does this user request express?\". On the same 1,000 dev rows, a question that fits the dataset gives:</p><ul>"
            + li + "</ul><p>So the question explains part of the gap, not most of it; the tables keep the intent question, "
            "as the frozen pre-registrations do for every decision model.</p>")


def html(T1, T2, T3, T4, techs, L):
    hdr = {t: TECH[t] for t in techs}
    def tab(df, cap, num=False):
        d = df.rename(columns=hdr | {"type": "Model type", "type_fine": "Type (architecture)", "model_name": "Model",
                                     "dataset": "Dataset", "split": "Split", "raw_acc": "Raw acc. %", "n_datasets": "Datasets",
                                     "n_models": "Models"}).drop(columns=["model"], errors="ignore")
        if num:
            d = d.round(1)
        return f"<h2>{cap}</h2>" + d.to_html(index=False, na_rep="—", border=0, classes="t", float_format=lambda x: f"{x:+.1f}")
    T1v = T1.drop(columns=["type"]).copy()
    T1v["raw_acc"] = T1v.raw_acc.map(lambda x: f"{x:.1f}")
    src = L.groupby("source").size().to_frame("rows").reset_index().to_html(index=False, border=0, classes="t")
    css = ("body{font:13px system-ui,sans-serif;margin:24px;color:#222}h2{margin-top:32px}"
           "table.t{border-collapse:collapse}table.t td,table.t th{padding:3px 8px;border-bottom:1px solid #eee;"
           "text-align:right;white-space:nowrap}table.t th{position:sticky;top:0;background:#fafafa}"
           "table.t td:nth-child(-n+3){text-align:left}")
    body = (f"<h1>Hubness study: every scored result in one place (2026-12-04)</h1>"
            "<p>Gains are accuracy points over raw in the same cell. Cells show mean (min to max). Embeddings: test split, "
            "option text name+definition, for the 5 classic and 3 API encoders; the 2026 open embedders are scored on the full "
            "dev split (split \"dev (full)\", names only, bank 5,000): up to 4B on all six datasets, 8B/14B on the intent sets as "
            "reference rows. Decision models: dev screens (n ≈ 600; WoS new models n = 1,200), except the open decision models "
            "up to 4B, scored on the full dev split (bank 1,000). A dash means the technique was not run for that model. "
            "Embedding-only techniques (centring, whitening, NNN) need vectors. On embeddings, CSLS, inverted softmax, "
            "Sinkhorn and option prior are the cosine-space versions; kNN smoothing, EM prior and every \"+ prior\" run on "
            "softmax(cos / T) with T fitted on the bank rows' train labels. Nothing here is a test-split result for the 2026 "
            "models. EmbeddingGemma 2 on BANKING77 (99.0% raw against 60–82% for the other encoders) is left out of Tables "
            "A–D and the figure: this BANKING77 dev set is carved from the train split, which that model was likely trained "
            "on; Table E still lists it.</p>"
            + tab(T2, "Table A. Each technique over all models × datasets, by model type (full K)")
            + "<h2>Figure. Gain vs number of options</h2><img src='data:image/png;base64," + __import__('base64').b64encode((OUT / 'gain_vs_K.png').read_bytes()).decode() + "' width='1100' "
              "alt='Nine small panels, one per technique, gain over raw against K for open embeddings, API embeddings and API decision models'>"
            + tab(T3, "Table B. Per model: gain over all its datasets")
            + tab(T4, "Table C. Per dataset (and model type): gain over all models")
            + tab(T1v, "Table D. Every model × dataset: raw accuracy and gain per technique", num=True)
            + tab(full_breakdown(L), "Table E. Full breakdown by model: every technique ever run (gain over raw, points)",
                  num=True)
            + jeva_note()
            + "<h2>Sources</h2>" + src)
    (OUT / "report.html").write_text(f"<!doctype html><meta charset='utf-8'><title>Hubness: all results</title>"
                                     f"<style>{css}</style>{body}", encoding="utf-8")


if __name__ == "__main__":
    L = rows()
    L.to_csv(OUT / "all_results_long.csv", index=False)
    T1, T2, T3, T4, techs = tables(L)
    for n, t in [("A_by_type", T2), ("B_per_model", T3), ("C_per_dataset", T4), ("D_model_dataset", T1)]:
        t.to_csv(OUT / f"table_{n}.csv", index=False)
    k_plot(L)
    plt.close("all")
    html(T1, T2, T3, T4, techs, L)
    print(f"{len(L)} rows; {L.model.nunique()} models; {L.dataset.nunique()} datasets; {L.technique.nunique()} techniques")
    print(L.groupby("type").model.nunique().to_string())
