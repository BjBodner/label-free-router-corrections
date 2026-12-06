# Many-class datasets for the K-scaling extension (survey, 2026-12-01)

Scope: public English single-label text sets with K ≈ 100–3,000 options, for zero-shot "pick 1 of K by embedding similarity", where K-subsets of one large option set can trace correction gain up to K ≈ 1,000. Builds on `reports/K1000 models datasets and costs.md` §3 (O*NET-SOC 2019, ESCO, NAICS, MCP-Flow, ToolE/MetaTool; Toolathlon, ToolRet, ToolBench, Seal-Tools, ScaleMCP and XC ruled out). Those rows are not repeated here except where this survey adds something.

Method: HF Hub API and datasets-server metadata (`/info`, `/statistics`), GitHub API licence fields, dataset cards and papers. No dataset files were downloaded. Bracketed numbers [n] point to the source list at the end. **"Unverified"** means I found no primary source for that value.

## Ranked table

Fit = suitability for this study (1–5). "Bank / test" = whether the splits give a ≥5k unlabelled query bank plus a held-out test set.

| # | Dataset | K | Queries (total; per class) | Bank / test | Class names; descriptions | Label | Licence | Get it | Query style | Known issues | Fit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **JobBERT eval: vacancy title → ESCO occupation** | 2,675 ESCO leaf occupations [1] | 30,926 titles [1][2], avg 11.6/class. Min and median unverified (heavy tail visible in viewer) | validation 15,463 / test 15,463, stratified by class [2] | Natural ESCO preferred labels; ESCO descriptions and alt labels available from the ESCO download | single | MIT [2] | HF `TechWolf/JobBERT-evaluation-dataset` [2] | short job titles written by employers | Labels set by the posting's creator on a government job board. Authors estimate ≤65% of titles map to their label unambiguously [1]. Some non-English titles remain in the viewer [2]. Same task family as O*NET/ESCO alt labels, but with *real* user queries | **5**: native K > 1,000, real queries, clean licence, ready-made bank/test halves |
| 2 | **tldr (DocPrompting): NL intent → bash command** | 1,879 commands [3] | 9,187 NL–command pairs [3], avg 4.9/command. Min and median unverified | train 6,414 / dev 1,845 / test 928 [3][4]. Splits use *disjoint commands*, so pool and re-split by query | Class = command name (`tar`, `git-commit`), so the class text must be the tldr one-line description or the man page; ~400k man-page paragraphs ship as `docs` [3][4] | single | MIT on HF card [4]; tldr-pages content CC BY 4.0 [5] | HF `neulab/tldr` (configs `data`, `docs`) [4] | short imperative phrases ("List all files, including hidden ones") | Generic examples ("Display help", "Display version") repeat across commands, so dedupe by NL string. Near-duplicate tools (apt/apt-get, gzip/pigz, git subcommands). Sparse: about 5 queries per option. tldr-pages is heavily crawled, so contamination is likely | **4**: the only public, human-written tool-routing set with K ≈ 1,900 and descriptions. Thin per-option depth |
| 3 | **MTOP English intents** | 113 in English training labels (ids 0–112) [6]; 117 across all languages [7][8] | 22,288 (15,667 / 2,235 / 4,386) [6]. Per-class min/median unverified (long tail) | train / validation / test [6] | `IN:GET_WEATHER`-style codes, easy to verbalise; no descriptions | single | CC BY-SA 4.0 on mirrors [9]; original Meta terms unverified. MTEB copy says "unknown" [6] | HF `mteb/MTOPIntentClassification` (config `en`) [6] or `tasksource/mtop` (has intent strings) [9] | assistant commands, sentences | MTEB task, so its training split is in many embedders' fine-tuning mixes (likely; unverified per model). Some tiny intents. Domains overlap with CLINC/HWU/MASSIVE | **4**: cleanest licensed intent set above 100 classes, same style as the current benchmark |
| 4 | **ACID (insurance customer intents)** | 175 (the README also says 174) [10] | 11,130 train + 11,042 test [10]; train min 10, max 378 per intent [10] | train / test CSVs [10] | Intent names not inspected (unverified whether they are natural language); no descriptions [10] | single | **No licence stated**; the repo has no LICENSE file [10][11] | GitHub `AmFamMLTeam/ACID` [10] | real customer utterances chosen by subject-matter experts [10] | Licence blocker. Real-world skew. Low web exposure, so low contamination | **4** (would be 5 if licensed): most realistic intent routing at K ≈ 175 |
| 5 | **StackExchange site routing** (question title → site) | ~165 English sites: 179 site files, minus 6 `meta.*` and non-English SO mirrors (ja/pt/ru) [12]. MTEB version: 121 sites [13] | Tens of thousands of titles on large sites, hundreds on small ones (exact counts unverified). MTEB version: 7–37 per class per test set only [13] | No split, so make your own from the per-site files | Site names are natural ("cooking", "bicycles"); site taglines exist but are not in the dataset | single (one site per post) | Stack Exchange content CC BY-SA 4.0 (standard SE licence; HF mirror card says CC BY-NC-SA 4.0 [12], MTEB says unknown [13]) | HF `flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl` [12]; MTEB `mteb/stackexchange-clustering` [13] | question titles, natural questions | **Very high contamination**: these exact title/body files trained sentence-transformers models. Real overlaps (superuser/askubuntu/unix, stats/datascience, english/ell) | **4**: real "route to the right agent" task (TWEAC [14]) with deep per-option pools at K ≈ 165. Contamination caveat |
| 6 | **O\*NET task statements → occupation** (extends report §3 #1) | ~900 data-level occupations (exact coverage unverified) | 18,796 task statements [15], ≈ 20 per occupation (unverified) | No split, so make your own | O*NET titles plus descriptions | single (each task belongs to one SOC code) | CC BY 4.0 [15] | onetcenter.org database files [15] | full sentences ("Direct and coordinate…") | Tasks are written by O*NET and read like the descriptions, so use titles only as class text or the score is inflated. Gives sentence-style queries for the same K as the alt-title plan | **4**: cheap sentence-query twin of the existing O*NET plan |
| 7 | **ToolBench G1 at tool level** (re-opens a ruled-out source) | up to 3,451 tools [16] | 87,413 G1 instruction pairs at generation [16], ~25/tool. Released counts after filtering unverified | Make your own | RapidAPI tool names and descriptions | single *by construction* (one tool's APIs per G1 instruction; not stated explicitly [16]) | Repo Apache-2.0 [17]; RapidAPI content terms unverified | GitHub `OpenBMB/ToolBench` [17] | ChatGPT-generated requests | Many near-duplicate RapidAPI tools. Generated queries often name tool-specific entities. Report §3 ruled ToolBench out at the API level (multi-label); the tool level for G1 has not been checked against the released files | **3**: dense tool set at K ≈ 1–3k if G1 tool-level single gold checks out |
| 8 | **Shopify "The Catalogue"** | 10,476 categories [18] | 48,289 products (38,631 / 9,658) [18], avg 4.6/category | train / test [18] | Full natural-language paths ("Electronics > Computers > Laptops"); Shopify Product Taxonomy is open | single | Apache-2.0 [18] | HF `Shopify/product-catalogue` [18] | product titles (+ descriptions, images) | How labels were assigned is undocumented, and some visible labels are wrong [18]. Very sparse, so restrict to categories with ≥ n products (how many qualify is unverified; the stats endpoint returned 500) | **3**: K ≫ 1,000 with natural names, but noisy and thin |
| 9 | **TechWolf synthetic ESCO skill sentences** | ~13.8k ESCO v1.1.0 skills (99.5% coverage) [19] | 138,260 sentences, **exactly 10 per skill** [19][20] | one `train` split, so make your own | ESCO skill labels plus descriptions | single per sentence | CC BY 4.0 [19] | HF `TechWolf/Synthetic-ESCO-skill-sentences` [19] | LLM-generated job-ad sentences | Synthetic. Many near-synonym skills, so the gold is ambiguous. Some sentences are generic [19] | **3**: uniform 10 queries per option is ideal for clean K-subset curves to 10k, but ambiguity is high |
| 10 | **arXiv primary category** | 155 listed codes, a few aliases (cs.NA/math.NA etc.) [21] | ~1.7M+ papers [22], thousands per category (exact counts unverified) | Make your own | Codes with full-text descriptions for 152/155 [21] | single if you take the primary category (cross-lists exist) | metadata CC0 [22][23] | Kaggle `Cornell-University/arxiv` [22]; HF `arxiv-community/arxiv_dataset` [23] | paper titles | Contamination very high. Cross-listing ambiguity. Whether the first-listed category in the Kaggle `categories` field is the primary is unverified | **3**: K ≈ 150 with real descriptions; topic rather than intent |
| 11 | **DBpedia hierarchical, L3** | 219 (L1 9, L2 70) [24] | 342,782 (240,942 / 36,003 / 60,794) [24][25]. Per-class counts unverified | train / val / test [25] | CamelCase ontology classes ("AmericanFootballPlayer"); DBpedia ontology comments exist | single | CC0 on Kaggle [24] (underlying Wikipedia text is CC BY-SA) | HF `DeveloperOats/DBPedia_Classes` [25] | Wikipedia abstracts (median ~450 chars) [25] | Long documents. Entity typing rather than intent. Contamination near-certain | **3**: K ≈ 220 with deep pools, but off-task |
| 12 | **Web of Science WOS-46985, level 2** | 134 (7 level-1) [26] | 46,985 abstracts [26]. Per-class counts unverified | No official split | Area names (natural) plus author keywords | single | CC BY 4.0 [26] | Mendeley Data `10.17632/9rw3vkcfy4.6` [26]; HF `HDLTex/web_of_science` (loader-script repo; the viewer does not work) | abstracts | Long text. Overlapping areas. Weak label provenance | **2** |

Also checked and ranked lower (kept for completeness):

| Dataset | K | Why not in the top 12 | Sources |
|---|---|---|---|
| LEDGAR (LexGLUE) | 100 | Legal provisions; 60k/10k/10k; min 23, median 426 per class in train (HF stats). Licence conflict: CC BY-NC 4.0 (ZHAW record) vs CC BY 4.0 (LexGLUE) | [27][28] |
| OpenAlex topics | 4,516 (252 subfields) | CC0, LLM-written descriptions. Labels come from a Qwen3-8B classifier trained on Claude-labelled works (81.7% agreement with a blind AI judge), so the gold is a model output. Circular for an LLM-decision arm | [29][30] |
| Gorilla APIBench (HF hub) | 925 models | 10 GPT-4 self-instruct prompts per API. The top-20 models per domain are interchangeable, so gold is ambiguous. Apache-2.0 | [31][32] |
| ToolAlpaca | 426 tools | 3,938 instances (~9/tool), ChatGPT-generated; single tool per instance implied but not stated. Apache-2.0 repo | [33][34] |
| SLURP | 91 (train), 77 (test) | Below 100. Train min 1, median 412 per intent (HF stats). Text CC BY 4.0 | [35][36] |
| Schema-Guided Dialogue | 86 intents | Below 100. Has natural-language intent descriptions. CC BY-SA 4.0 | [37][38] |
| FewRel | 80 public (100 incl. hidden test) | Below 100. Needs entity marking. MIT | [39] |
| Wiki-ZSL | 113 relations | 94,383 sentences. Needs entity-pair marking; distant-supervision noise; licence unverified | [40] |
| MAVEN | 168 event types | 118,732 mentions. Needs trigger marking; test labels withheld (CodaLab). MIT | [41][42] |
| FrameNet 1.7 | ~1,221 frames | Frame ID needs a marked target word. Licence unverified | [43] |
| UTCD | max 150 (CLINC) | Nothing above CLINC. Useful only for its natural-language relabelling of SGD (34/26) and SLURP (91/75). MIT | [44] |
| Amazon hierarchical reviews (Kaggle) | 510 (L3) | Product reviews, not requests. 40k/10k. CC0 | [45] |
| Amazon Berkeley Objects | product types (count unverified) | 147,702 listings. Licence conflict (CC BY 4.0 on S3 page vs CC BY-NC 4.0 on AWS Marketplace) | [46][47] |
| HUPD patents | CPC/IPC main class | Long patent text. CC BY-SA 4.0. Not checked further | [48] |
| Rakuten Data Challenge, ICD-10 sets, FIGER/UFET entity typing | — | Not verified. Rakuten categories are numeric IDs (from memory). Real clinical notes (MIMIC) are credentialed. FIGER/UFET are multi-label | — |
| Large intent sets (>200 real intents) | — | None found. The search tops out at CLINC150; NyayaBench v2 (528 labels, 2026 preprint) is author-built and unvetted | [49] |

## Recommended additions

**(a) K ≈ 100–300, closest to intent and tool routing.**
- **MTOP-en (K = 113)** is the safest addition. It is the same assistant-command style as CLINC, HWU and MASSIVE, has proper train/validation/test splits and a CC BY-SA licence, and gives one more point just above 100. Its weakness is likely MTEB training contamination, so report it as a known risk.
- **ACID (K = 175)** is the more interesting point. It has real insurance-customer utterances, at least 10 per intent, and low web exposure. Use it only if American Family Insurance confirms a licence; the repo states none.
- **If ACID can't be cleared, use StackExchange site routing (K ≈ 165).** It has deep per-option pools and is a genuine routing task, but contamination is severe.
- ToolE/MetaTool (195) from report §3 remains the tool-routing point at this K.

**(b) K ≈ 1,000+.**
- **JobBERT vacancy titles → ESCO (K = 2,675)** is the strongest new option. Its queries are real, user-written titles; it comes with stratified validation/test halves that serve directly as bank and test; it is MIT-licensed; and K-subsets from 100 to 2,675 come from one option set. It complements the O*NET/ESCO alt-label plan in §3 by replacing synthetic alt labels with real queries. Expect a ceiling of about 65% unambiguous items, so report accuracy against that ceiling.
- **tldr command routing (K = 1,879)** is the tool-routing counterpart. Queries are human-written intent phrases, options have descriptions, and the licence is CC BY 4.0. Depth is about 5 queries per option, so pool all splits and dedupe the generic "Display help" lines.
- ToolBench-G1 at the tool level is a denser, generated alternative. Adopt it only after checking the released G1 files for single-tool gold, because it reverses a §3 ruling.

**Next checks** (metadata-only or quick reads):
- JobBERT per-class counts: how many occupations have ≥ 3 titles in each half. This sets the largest usable K with a min-per-class rule.
- tldr per-command query counts after deduping.
- ACID intent-name format and licence.
- Whether MTOP training data appears in the training mixes of the embedders under test.

## Sources

1. JobBERT paper (Decorte et al. 2021), https://arxiv.org/abs/2109.09605 (ar5iv HTML read)
2. https://huggingface.co/datasets/TechWolf/JobBERT-evaluation-dataset (licence, splits via HF API/datasets-server)
3. DocPrompting (Zhou et al. 2022), https://arxiv.org/abs/2207.05987
4. https://huggingface.co/datasets/neulab/tldr (splits and licence via datasets-server/HF API)
5. https://github.com/tldr-pages/tldr/blob/main/LICENSE.md
6. https://huggingface.co/datasets/mteb/MTOPIntentClassification (splits via datasets-server; label max 112 via /statistics)
7. MTOP paper, https://arxiv.org/abs/2008.09335
8. Meta AI blog, https://ai.meta.com/blog/democratizing-conversational-ai-systems-through-new-data-sets-and-research/
9. https://huggingface.co/datasets/tasksource/mtop and https://huggingface.co/datasets/SEACrowd/mtop_intent_classification (cc-by-sa-4.0 in card metadata)
10. https://github.com/AmFamMLTeam/ACID (README)
11. GitHub API `repos/AmFamMLTeam/ACID`: `license: null`; files README.md and two CSVs only
12. https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl (file tree: 179 site files)
13. https://huggingface.co/datasets/mteb/stackexchange-clustering
14. TWEAC (Geigle et al. 2021), https://arxiv.org/abs/2104.07081
15. https://www.onetcenter.org/dictionary/29.0/excel/task_statements.html
16. ToolLLM/ToolBench paper, https://arxiv.org/abs/2307.16789
17. https://github.com/OpenBMB/ToolBench (GitHub API: Apache-2.0)
18. https://huggingface.co/datasets/Shopify/product-catalogue
19. https://huggingface.co/datasets/TechWolf/Synthetic-ESCO-skill-sentences
20. Decorte et al. 2023, https://arxiv.org/abs/2307.10778
21. https://arxiv.org/category_taxonomy
22. https://www.kaggle.com/datasets/Cornell-University/arxiv (Kaggle API: CC0)
23. https://huggingface.co/datasets/arxiv-community/arxiv_dataset (cc0-1.0)
24. https://www.kaggle.com/datasets/danofer/dbpedia-classes (Kaggle API: CC0; 9/70/219 classes; 342,782 articles)
25. https://huggingface.co/datasets/DeveloperOats/DBPedia_Classes (splits and text-length stats via datasets-server)
26. https://data.mendeley.com/datasets/9rw3vkcfy4/6
27. https://huggingface.co/datasets/coastalcph/lex_glue (ledgar config; class stats via /statistics)
28. LEDGAR LREC 2020, https://aclanthology.org/2020.lrec-1.155 ; ZHAW record https://srv-clst-301-data66.zhaw.ch/handle/11475/20087?mode=full
29. https://help.openalex.org/hc/en-us/articles/24736129405719-Topics
30. https://docs.openalex.org/ (CC0)
31. Gorilla paper, https://arxiv.org/abs/2305.15334
32. https://huggingface.co/datasets/gorilla-llm/APIBench
33. ToolAlpaca paper, https://arxiv.org/abs/2306.05301
34. https://github.com/tangqiaoyu/ToolAlpaca (GitHub API: Apache-2.0)
35. https://huggingface.co/datasets/marcel-gohsen/slurp (intent stats via /statistics)
36. https://github.com/pswietojanski/slurp/blob/master/LICENSE.txt
37. SGD paper, https://arxiv.org/abs/1909.05855 (Table 2 intents sum to 86)
38. https://github.com/google-research-datasets/dstc8-schema-guided-dialogue
39. https://github.com/thunlp/FewRel (MIT); https://huggingface.co/datasets/thunlp/few_rel
40. ZS-BERT, https://arxiv.org/abs/2104.04697 ; https://github.com/dinobby/ZS-BERT
41. MAVEN, https://arxiv.org/abs/2004.13590
42. https://github.com/THU-KEG/MAVEN-dataset
43. https://framenet.icsi.berkeley.edu/framenet_data ; counts from https://arxiv.org/abs/2005.08206
44. https://huggingface.co/datasets/claritylab/utcd (`_utcd_info.json`)
45. https://www.kaggle.com/datasets/kashnitsky/hierarchical-text-classification (Kaggle API)
46. https://amazon-berkeley-objects.s3.amazonaws.com/index.html
47. https://registry.opendata.aws/amazon-berkeley-objects/
48. https://huggingface.co/datasets/HUPD/hupd
49. NyayaBench v2 mention from a web-search summary. Probably https://arxiv.org/abs/2602.18922; unverified, paper not opened
