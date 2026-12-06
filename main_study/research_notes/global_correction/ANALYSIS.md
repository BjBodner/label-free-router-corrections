# Can hubness corrections be fitted once per encoder? Part 1: what each correction actually estimates

**Status: EXPLORATORY.** This note is not part of the frozen pre-registration (tag `prereg-v1`). It does not change any frozen file or hypothesis. Everything here is analysis of `hubharness/corrections.py` and `hubharness/online.py` as frozen, plus theory and literature. Empirical results are in [FINDINGS.md](FINDINGS.md).

**Question (Benjy).** Can the corrections be applied "globally", fitted once to correct an encoder for all future data? Or does every use case need its own bank of past queries?

**Short answer from the theory.** Each correction is a per-option offset added to the raw cosine, plus in some cases a per-option rescaling. That offset is built from a few statistics, and they fall into three kinds:

1. **Encoder-level statistics** can be estimated once from any query-like corpus:
   - the encoder's common direction (anisotropy);
   - the query-prefix vs option-prefix gap;
   - the top covariance directions;
   - the cosine scale.
2. **Option-set statistics** need only the option texts: the option-set mean, and option-to-option density.
3. **Traffic statistics** need the use case's own query distribution:
   - the domain shift of the query mean;
   - local query density near each option;
   - base rates;
   - the uniform-marginal assumption of Sinkhorn.

The first two kinds can be fitted with zero traffic. The third cannot be fitted without traffic, by construction. The empirical question is how much of the gain lives in the first two.

---

## 1. Notation

- Queries q, options o_j and bank queries b are unit vectors. The raw score is s_qj = q·o_j.
- Each correction returns a score matrix, and the decision is argmax over j. Anything constant in j for a fixed query therefore cannot change the decision. (It can still change the confidence used for OOS AUROC.)
- μ_B is the bank mean and Σ_B the bank covariance.
- μ_O is the mean of the current option set.
- õ_j = (o_j − μ_O)/‖o_j − μ_O‖ is the centred, re-normalised option.

## 2. Every correction is "raw score minus a per-option term"

Rewriting each correction in `corrections.py` as an argmax-equivalent form shows exactly which statistics it consumes.

| Correction (frozen code) | Argmax-equivalent form | Statistics consumed |
|---|---|---|
| `option_prior` | s_qj − μ_B·o_j | **μ_B only** (d numbers). The bank enters only through its mean, because the prior is linear in the bank. |
| `centring` (modality-wise) | q·õ_j − μ_B·õ_j, since ‖q − μ_B‖ is constant in j | **μ_B** (query side) and **μ_O** (option side). Query-side centring is exactly an option prior on the centred options. |
| `whitening` (ZCA, ridge ε = 100 × mean eigenvalue) | (q − μ_B)ᵀ W² (o_j − μ_B) / ‖W(o_j − μ_B)‖, where W² = (Σ_B + ελ̄I)⁻¹ | **μ_B and Σ_B**. Options are centred on the *query* mean. With ε = 100, W² ≈ (ελ̄)⁻¹ (I − Σ_B/(ελ̄)). So the frozen whitening is close to "centre both sides on μ_B, then mildly shrink the top principal directions": a soft all-but-the-top. |
| `inverted_softmax` | β s_qj − L_j, where L_j = log Σ_b exp(β s_bj) and β = c/σ(B·Oᵀ) | The bank's whole distribution along each option direction. Cumulant expansion: L_j = log n + β μ_B·o_j + (β²/2) o_jᵀ Σ_B o_j + O(β³ κ₃). The first two terms are mean and covariance; the rest are tails (local density). σ is the cosine scale. |
| `csls` | 2 s_qj − r(o_j), with r(o_j) = mean of the top-10 bank similarities to o_j | An extreme-value (local density) statistic of the bank along o_j. r(q) is constant in j. |
| `sinkhorn` (uniform marginals, bank + batch) | β s_qj + v_j, with v_j the dual variables that give every option an equal share of bank + batch | The joint distribution of bank and batch **and** the assumption that traffic is spread evenly over the K options. Transductive. |
| `centring_inverted_softmax` | IS on the centred scores | μ_B, μ_O, σ, and the tails of the centred bank along õ_j |
| online versions (`online.py`) | The same terms as EMAs (window 1,000), warm-started from the static bank | The same statistics, tracked over time. The warm start is the place where a "global" bank can be inserted. |

Two consequences matter for "global" correction.

- **Option prior and centring need only one d-dimensional vector from traffic: μ_B.** Nothing about the traffic is per-option except μ_B·o_j. So their whole traffic dependence is the question "how far is this use case's query mean from a generic query mean?"
- **IS, CSLS and Sinkhorn need more than the first two moments**:
  - IS weights the upper tail of each option's bank-score distribution, and more so the larger β is.
  - CSLS uses only the top-10.
  - Sinkhorn uses the whole joint distribution plus a balance assumption.

  The more a correction relies on tails and on balance, the more it depends on in-domain traffic.

## 3. Decomposing the statistics: encoder-level, option-set-level, traffic-level

Write the bank mean as μ_B = μ_enc + g_role + δ_domain, where:

- **μ_enc** is the encoder's common direction: the narrow cone that every output of a contrastively or likelihood-trained transformer shares (anisotropy).
- **g_role** is the shift caused by the role prefix. Examples are the BGE query instruction, e5's `query:` vs `passage:`, and ModernBERT's `search_query:` vs `search_document:`. It is the text-only analogue of the *modality gap* between two encoders' centroids.
- **δ_domain** is what is left: the topic and style of this use case's traffic, and its intent mix.

The same split applies to Σ_B and to the tails.

| Statistic | Used by | Size | Encoder-level part (fit once, generic corpus) | Option-set part (option texts only, at deploy) | Traffic part (needs this use case's queries) | Transferable? Why |
|---|---|---|---|---|---|---|
| Query mean μ_B | centring, whitening, option prior, CIS; IS and CSLS implicitly | d | μ_enc + g_role: the common direction and the query-prefix offset | none | δ_domain: topic and style of the traffic, and its intent mix (a shift in intent base rates moves μ_B toward the popular options) | **Mostly yes.** Anisotropy and prefix offsets are properties of the encoder and prompt. The only error under a global mean is the offset (μ_in − μ_glob)·õ_j, and it matters only through its *spread across options*. |
| Option-set mean μ_O | centring, CIS | d | none | all of it | none | **Yes, trivially.** It needs only the option texts, so it is recomputed whenever the option set changes. It removes the option template direction (e.g. "name: definition") and the option-role offset. |
| Bank covariance Σ_B | whitening; IS through the second cumulant | d² | Rogue / dominant dimensions and the top PCs of the encoder | none | Domain-specific top PCs, e.g. banking topics spanning a "card vs transfer" axis | **Partly.** With ε = 100 the frozen whitening barely uses Σ_B, so it behaves like centring. A sharper whitening would need in-domain Σ (BERT-flow and whitening papers report target-fitted statistics usually beating NLI-fitted ones). |
| Cosine scale σ (β = c/σ) | IS, Sinkhorn, CIS | 1 | How spread out this encoder's cosines are (narrow cone gives a small spread) | Depends on the option set: K, option text style | Relevance of the bank to the options: in-domain banks score higher and more variably against their own options | **Mostly yes,** with a bias: a generic bank gives a smaller σ, hence a larger β and a sharper normaliser. |
| IS column normaliser L_j | IS, CIS | K | First two cumulants along o_j (mean and covariance) | — | The upper tail: how many real queries sit close to o_j (local density, real intent popularity) | **Partly.** The mean and covariance terms transfer. The tail term is traffic by definition. |
| CSLS r(o_j) | CSLS | K | How close arbitrary text comes to o_j ("geometric hubness" of the option) | Option-to-option density (a zero-traffic proxy: top-k cosine to the other options) | The top-10 in-domain queries near o_j are mostly o_j's *own* true queries, so the in-domain r(o_j) also measures how well o_j matches its own traffic | **Weakly.** It is a pure local-density statistic, and the in-domain and generic versions measure different things. |
| Sinkhorn duals v_j | Sinkhorn | K | — | — | All of it: it forces equal shares on a population that must actually consist of these K intents in roughly equal proportion | **No.** A generic or other-domain bank violates the balance assumption (most generic text is no intent). Batch-only Sinkhorn needs no history, but it uses the deploy-time batch, so it is traffic. |
| Base rates of intents | (prior, IS, Sinkhorn all partly *remove* them) | K | — | — | All of it | **No, and removing them is not always wanted.** Subtracting the in-domain prior also removes genuine popularity, so a global prior that removes only geometric hubness can in principle beat the in-domain prior on imbalanced data (HWU64, MASSIVE). |
| EMA state (online) | online prior, IS, centring, CIS | d or K | Warm start | — | Updates | A global bank is a natural warm start, and traffic then corrects δ_domain at rate 1/W. |

### Why the encoder-level part should transfer

- Anisotropy is a property of the trained model, not of the input domain. Representations "occupy a narrow cone in the vector space" [2], and likelihood training pushes embeddings into a narrow cone [3].
- A few "rogue dimensions" dominate cosine similarity in transformer LMs. Standardisation removes them, using model-level statistics [7].
- All-but-the-top [1] fits the mean and top principal components *once per embedding model* and applies them to every downstream task. That is the precedent for a global, encoder-level correction.
- The prefix offset g_role is the text-only analogue of the modality gap [17], the gap vector between two encoders' centroids. Each centroid is a property of the encoder and its prompt, so it can be estimated from any corpus in that role.
- Hubness theory points the same way. Points closer to the data mean become hubs [9], and moving the origin to the data centroid reduces them [10]. If most of the data mean is the encoder's common direction, then most of the centring benefit is encoder-level.

### Why the traffic part cannot transfer

- **Local density.** Hubness also arises from local density in large samples, which global centring does not remove; localized centering fixes it [11]. Cluster-level directions are missed by global isotropy corrections [8]. CSLS, high-β inverted softmax and Sinkhorn are all local-density corrections. Their in-domain statistics encode where *this* use case's queries cluster around *these* options.
- **Base rates.** Label shift, i.e. new intent priors, can only be estimated from unlabelled target data: EM re-estimation [21] and BBSE [22]. A corpus without those intents cannot supply them.
- **Balance.** Sinkhorn [23] assumes equal intent shares in the very population it is fitted on.

### What the literature says about transferring these statistics

No paper was found that studies global vs in-domain hubness statistics as its main question. The closest evidence:

- **Querybank source.** QB-Norm [16] (Sec. 4.2) finds that a training-set querybank does almost as well as a test-set one. A close-domain querybank (MSVD queries for MSR-VTT) still helps. With a far-domain querybank (LSMDC), the plain normalisers fall *below* the no-normalisation baseline, and only their gated variant (DIS) stays neutral. They list large domain gaps as a limitation.
- **Reference swap.** Nearest Neighbor Normalization [24] swaps reference queries between COCO and Flickr30k. Zero-shot CLIP keeps most of the gain (+4.9 and +3.0 R@1). Fine-tuned models keep little (about +0.1 to +0.5), and some drop.
- **Whitening corpus.** BERT-flow [4] and sentence whitening [5] both fit their statistics either on the target dataset (all splits, unlabelled) or on NLI sentences. The target fit is usually better (BERT-flow: SICK-R is the exception). Sentence whitening is competitive with BERT-flow, not uniformly better.
- **Pool of extra queries.** Inverted softmax [14] normalises over a *random sample* of 1,500 source words, not the test queries. Dinu et al. [13] correct with a pool of extra unlabelled source vectors. Neither claims that the pool must come from the test distribution, but neither tests a mismatched pool.
- **Content-free calibration.** Calibrate-before-use [18] estimates a label bias from a content-free input ("N/A"), with zero traffic. Domain-context calibration [20] shows that a *domain-label* bias exists that content-free inputs miss, and estimates it from random in-domain words. Domain-conditional PMI [19] is the same idea for answer strings. This is the exact analogue of our split: the content-free or generic part is encoder-level, and the domain part needs domain text.
- **Survey.** Across hubness-reduction methods [12], centring helps mainly on text data, while local methods (mutual proximity, local scaling) are recommended in general. Local methods are exactly the ones that need in-domain density.

## 4. Predictions

These predictions were written before the global-bank results were inspected. The only exception was one sanity cell: bge-small, CLINC150, name_def. There the LODO bank gave centring 81.8 vs 82.7 in-domain (raw 78.9), and inverted softmax 80.1 vs 83.5.

- **P1.** A global query mean plus the option-set mean ("hybrid": centring with a generic or LODO bank) recovers most (≥ 60%) of the in-domain centring gain on most encoder × dataset cells.
- **P2.** Option prior and whitening transfer about as well as centring, because they also depend only on μ_B (and only weakly on Σ_B).
- **P3.** The tail- and balance-based corrections (CSLS, IS, Sinkhorn) transfer worst. Sinkhorn with a generic bank can fall below raw.
- **P4.** LODO (other intent datasets) transfers better than GEN (generic questions and chat prompts), because its δ_domain is smaller ("assistant intents" is a shared genre).
- **P5.** The transfer ratio is predicted by how much of the in-domain offset spread the global mean explains, std_j[(μ_in − μ_glob)·õ_j] / std_j[μ_in·õ_j], and more coarsely by ‖μ_in − μ_glob‖/‖μ_in‖.
- **P6.** On imbalanced datasets (HWU64, MASSIVE), the gap between the global and in-domain prior is smaller, or even reversed.
- **P7.** Online EMA corrections warm-started from a global bank converge towards the in-domain static accuracy within a few thousand queries (window 1,000).

## References

[1] J. Mu, P. Viswanath, All-but-the-Top: Simple and Effective Postprocessing for Word Representations (2018), ICLR. https://openreview.net/forum?id=HkuGJ3kCb
[2] K. Ethayarajh, How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings (2019), EMNLP-IJCNLP. https://aclanthology.org/D19-1006/
[3] J. Gao, D. He, X. Tan, T. Qin, L. Wang, T.-Y. Liu, Representation Degeneration Problem in Training Natural Language Generation Models (2019), ICLR. https://arxiv.org/abs/1907.12009
[4] B. Li, H. Zhou, J. He, M. Wang, Y. Yang, L. Li, On the Sentence Embeddings from Pre-trained Language Models (2020), EMNLP. https://aclanthology.org/2020.emnlp-main.733/
[5] J. Su, J. Cao, W. Liu, Y. Ou, Whitening Sentence Representations for Better Semantics and Faster Retrieval (2021), arXiv:2103.15316. https://arxiv.org/abs/2103.15316
[6] J. Huang, D. Tang, W. Zhong, S. Lu, L. Shou, M. Gong, D. Jiang, N. Duan, WhiteningBERT: An Easy Unsupervised Sentence Embedding Approach (2021), Findings of EMNLP. https://aclanthology.org/2021.findings-emnlp.23/
[7] W. Timkey, M. van Schijndel, All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality (2021), EMNLP. https://aclanthology.org/2021.emnlp-main.372/
[8] S. Rajaee, M. T. Pilehvar, A Cluster-based Approach for Improving Isotropy in Contextual Embedding Space (2021), ACL-IJCNLP. https://aclanthology.org/2021.acl-short.73/
[9] M. Radovanović, A. Nanopoulos, M. Ivanović, Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data (2010), JMLR 11. https://jmlr.org/papers/v11/radovanovic10a.html
[10] I. Suzuki, K. Hara, M. Shimbo, M. Saerens, K. Fukumizu, Centering Similarity Measures to Reduce Hubs (2013), EMNLP. https://aclanthology.org/D13-1058/
[11] K. Hara, I. Suzuki, M. Shimbo, K. Kobayashi, K. Fukumizu, M. Radovanović, Localized Centering: Reducing Hubness in Large-Sample Data (2015), AAAI. https://doi.org/10.1609/aaai.v29i1.9629
[12] R. Feldbauer, A. Flexer, A comprehensive empirical comparison of hubness reduction in high-dimensional spaces (2019), Knowledge and Information Systems 59(1). https://doi.org/10.1007/s10115-018-1205-y
[13] G. Dinu, A. Lazaridou, M. Baroni, Improving zero-shot learning by mitigating the hubness problem (2015), ICLR workshop track. https://arxiv.org/abs/1412.6568
[14] S. L. Smith, D. H. P. Turban, S. Hamblin, N. Y. Hammerla, Offline bilingual word vectors, orthogonal transformations and the inverted softmax (2017), ICLR. https://arxiv.org/abs/1702.03859
[15] A. Conneau, G. Lample, M. Ranzato, L. Denoyer, H. Jégou, Word Translation Without Parallel Data (2018), ICLR. https://arxiv.org/abs/1710.04087
[16] S.-V. Bogolin, I. Croitoru, H. Jin, Y. Liu, S. Albanie, Cross Modal Retrieval with Querybank Normalisation (2022), CVPR. https://openaccess.thecvf.com/content/CVPR2022/html/Bogolin_Cross_Modal_Retrieval_With_Querybank_Normalisation_CVPR_2022_paper.html
[17] W. Liang, Y. Zhang, Y. Kwon, S. Yeung, J. Zou, Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning (2022), NeurIPS. https://arxiv.org/abs/2203.02053
[18] Z. Zhao, E. Wallace, S. Feng, D. Klein, S. Singh, Calibrate Before Use: Improving Few-Shot Performance of Language Models (2021), ICML, PMLR 139. https://proceedings.mlr.press/v139/zhao21c.html
[19] A. Holtzman, P. West, V. Shwartz, Y. Choi, L. Zettlemoyer, Surface Form Competition: Why the Highest Probability Answer Isn't Always Right (2021), EMNLP. https://aclanthology.org/2021.emnlp-main.564/
[20] Y. Fei, Y. Hou, Z. Chen, A. Bosselut, Mitigating Label Biases for In-context Learning (2023), ACL. https://aclanthology.org/2023.acl-long.783/
[21] M. Saerens, P. Latinne, C. Decaestecker, Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure (2002), Neural Computation 14(1). https://doi.org/10.1162/089976602753284446
[22] Z. C. Lipton, Y.-X. Wang, A. J. Smola, Detecting and Correcting for Label Shift with Black Box Predictors (2018), ICML, PMLR 80. https://proceedings.mlr.press/v80/lipton18a.html
[23] M. Cuturi, Sinkhorn Distances: Lightspeed Computation of Optimal Transport (2013), NeurIPS 26. https://papers.nips.cc/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html
[24] N. Chowdhury, F. Wang, S. Shenoy, D. Kiela, S. Schwettmann, T. Thrush, Nearest Neighbor Normalization Improves Multimodal Retrieval (2024), EMNLP. https://aclanthology.org/2024.emnlp-main.1257/

All references were checked on the web on 2026-12-01: title, authors, year, venue, and the claim attributed here. [6] is listed for completeness only: it does not say which corpus its whitening statistics come from.
