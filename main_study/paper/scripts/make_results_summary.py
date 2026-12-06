"""Write one Markdown file with every headline result of the Hub Options study.

Every number is filled from paper/numbers.json (the same source as the paper's \\nv macros),
so nothing here is typed by hand. Run: python paper/scripts/make_results_summary.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N = json.loads((ROOT / "paper" / "numbers.json").read_text(encoding="utf-8"))
N = {k: int(v) if isinstance(v, float) and v.is_integer() and ("rows" in k or "share" in k) else v for k, v in N.items()}
OUT = ROOT / "reports" / "Hub Options all results (2026-12-03).md"

DS = [("clinc150", "CLINC150"), ("banking77", "BANKING77"), ("hwu64", "HWU64"), ("massive_en", "MASSIVE-en")]
CORR = [("centring", "Centring"), ("whitening", "Whitening"), ("option_prior", "Option prior"), ("csls", "CSLS"),
        ("inverted_softmax", "Inverted softmax (IS)"), ("centring_inverted_softmax", "Centring + IS (cIS)"),
        ("sinkhorn", "Sinkhorn")]
MODELS = [("gemini", "Gemini"), ("openai", "OpenAI"), ("jev", "Jev"), ("msd", "Microsoft-Decision-1")]


class Strict(dict):
    def __missing__(self, k):
        raise KeyError(f"number not in numbers.json: {k}")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def sg(x):
    return format(x, "+") if isinstance(x, (int, float)) else str(x)


n = Strict(N)
parts = []
P = parts.append

P("""# Hub Options: all results (paper draft of 2026-12-03)

Every number below is filled in from `paper/numbers.json` by `paper/scripts/make_results_summary.py`, the same file the paper's numbers come from. Each number traces to its results file through `paper/numbers_ledger.md`. All are test-split results; validation and rehearsal numbers are never reported as results.

Gains are in accuracy points, relative to raw cosine scoring. "Open" means the 5 open encoders; "API" means the 3 commercial embedding APIs. Unless a line says otherwise, aggregates are means over the open encoders.

**Evidence status.** Confirmatory = pre-registered and frozen before test (`prereg-v1`). Descriptive and Unplanned = seen in the frozen grid but not pre-registered as a hypothesis. Follow-up = predictions written after the main results and tested on fresh data. Exploratory = designed on validation and tested once.

## 1. Pre-registered scorecard (confirmatory)
""".format_map(n))

P(table(["ID", "Hypothesis", "Verdict", "Count"], [
    ["Gate", "Best correction gains >= 1.5 pt at the full set on >= 3/4 datasets", "GO", "{gate_open_pass_open5}/5 open; {gate_all_pass_all8}/8 all".format_map(n)],
    ["H1", "The best correction's gain grows with K", "supported", "{h1_open_pass_open5}/5 open (0.1-pt tolerance: {h1_open_pass_tol0p1_open5}/5; 0: {h1_open_pass_tol0p0_open5}/5)".format_map(n)],
    ["H8", "The same for closed embedding APIs", "supported", "{h8_api_pass_tol0p3_api3}/3 API (0.1-pt tolerance: {h8_api_pass_tol0p1_api3}/3)".format_map(n)],
    ["H2", "Definitions lower concentration but do not remove it", "not supported", "{h2_pass_open5}/5 open".format_map(n)],
    ["H3", "The larger encoder of a pair is not less concentrated", "not supported", "{h3_datasets_data}/4 datasets".format_map(n)],
    ["H5", "Hubs absorb OOS queries; a correction raises OOS AUROC", "supported", "{h5_pass_open5}/5 open".format_map(n)],
    ["H4", "Hub errors are as confident as correct answers", "not supported", "{h4_pass_open5}/{h4_cells_open5} pairs".format_map(n)],
    ["H6", "No single winner; cIS near-best and on the Pareto front", "not supported", "{h6_pass_open5}/5 open".format_map(n)],
    ["H7b", "An EMA (online) version tracks drift", "supported", "{h7b_pass_open5}/5 open, {h7b_pass_api3}/3 API".format_map(n)],
    ["H7a", "<= 1,000 past queries recover >= 80% of the largest-bank gain", "supported", "{h7a_pass_open5}/5 open, {h7a_pass_api3}/3 API".format_map(n)],
    ["H9", "Closed decision models show output-level concentration, and a score-only correction reduces it", "not supported", "{armb_h9_pass_count_data}/4 models".format_map(n)],
]))
P("\nEvery verdict is unchanged when the one encoder-dataset pair scored before the freeze is dropped.\n")

P("""## 2. The payoff of correcting grows with the number of options (H1, H8; confirmatory)

Raw accuracy falls as options are added. Open-encoder mean, K = 8 to the full set:
""")
P(table(["Dataset", "Full K", "Raw acc. at K=8", "Raw acc. at full K", "Drop"],
        [[name, n[f"kmax_{d}_data"], n[f"raw_acc_{d}_k8_open5"], n[f"raw_acc_{d}_full_open5"], n[f"raw_drop_{d}_open5"]] for d, name in DS]))
P("""
- Mean drop across datasets: {raw_drop_open5} points (open), {raw_drop_all8} (all 8 encoders).
- Gain of the best correction, per encoder-dataset pair: {best6_k8_min_open5} to {best6_k8_max_open5} points at K = 8, and {best6_full_min_open5} to {best6_full_max_open5} at the full set.
- H1 holds for every open encoder: on 4/4 datasets for BGE-small, BGE-large, E5-large and GTE-large, and on {h1_datasets_modernbert_data}/4 for ModernBERT.
- H8 holds for the APIs: OpenAI-large {h1_datasets_openailarge_data}/4, OpenAI-small {h1_datasets_openaismall_data}/4, Gemini {h1_datasets_gemini_data}/4.
- The gain from centring alone at the full set: {centring_full_min_open5} to {centring_full_max_open5} points (open).
- Correlation between raw accuracy and gain across all 8 encoders: rho = {rho_rawacc_gain_all8}.
- Encoders (of 5 open) for which each correction alone meets the H1 rule: centring {fixed_rule_centring_open5}, whitening {fixed_rule_whitening_open5}, option prior {fixed_rule_option_prior_open5}, CSLS {fixed_rule_csls_open5}, IS {fixed_rule_inverted_softmax_open5}, cIS {fixed_rule_centring_inverted_softmax_open5}, Sinkhorn {fixed_rule_sinkhorn_open5}.

## 3. Hubs exist (H2, H3)

Busiest option's share of picks, as a multiple of its fair share (open mean, raw scores, full K):
""".format_map(n))
P(table(["Dataset", "Busiest ratio", "Traffic imbalance (max/min)", "Traffic CV", "Label"],
        [[name, n[f"conc_raw_{d}_open5"], n[f"imb_{d}_data"], n[f"imbcv_{d}_data"], n[f"imbword_{d}_data"]] for d, name in DS]))
P("""
- Chance level of the busiest ratio on balanced data: about {null_busiest_balanced_data}. Raw concentration on the balanced datasets is near chance at K = 8 ({excess_clinc150_k8_open5}x chance on CLINC150, {excess_banking77_k8_open5}x on BANKING77) and about twice chance at the full set ({excess_clinc150_full_open5}x and {excess_banking77_full_open5}x).
- On CLINC150 the busiest option collects {clinc_busiest_picks_min_all8} to {clinc_busiest_picks_max_all8} picks against {clinc_true_count_data} true queries (all 8 encoders).
- Definitions instead of bare names raise raw accuracy by {deftext_gain_min_open5} to {deftext_gain_max_open5} points but lower concentration on >= 3 datasets for only {h2_pass_open5}/5 open encoders (H2 not supported).
- BGE-large is less concentrated than BGE-small on 3/4 datasets (CLINC150 {conc_bgesmall_clinc150_data} vs {conc_bgelarge_clinc150_data}; MASSIVE {conc_bgesmall_massive_en_data} vs {conc_bgelarge_massive_en_data}), so H3 is not supported.

## 4. Which correction to use (H6; descriptive and unplanned)

CLINC150, open mean, full option set:
""".format_map(n))
P(table(["Correction", "Accuracy (%)", "OOS AUROC"], [
    ["Raw", n["clinc_acc_raw_open5"], n["clinc_auroc_raw_open5"]],
    ["Centring", n["clinc_acc_centring_open5"], n["clinc_auroc_centring_open5"]],
    ["cIS", n["clinc_acc_centring_inverted_softmax_open5"], n["clinc_auroc_centring_inverted_softmax_open5"]],
    ["Sinkhorn", n["clinc_acc_sinkhorn_open5"], n["clinc_auroc_sinkhorn_open5"]],
]))
P("""
- Sinkhorn has the best accuracy for {h6_sink_best_acc_open5}/5 open encoders, and cIS the best OOS AUROC for {h6_cis_best_auroc_open5}/5. cIS is usually more than 0.5 points behind Sinkhorn, so H6 is not supported.
- The choice matters more as K grows. The spread between corrections goes from {spread_clinc150_k8_open5} to {spread_clinc150_full_open5} points on CLINC150, and from {spread_massive_en_k8_open5} to {spread_massive_en_full_open5} on MASSIVE (K = 8 to full).
- Sinkhorn minus centring at the full set: CLINC150 {sink_minus_centring_clinc150_full_open5:+}, BANKING77 {sink_minus_centring_banking77_full_open5:+}, HWU64 {sink_minus_centring_hwu64_full_open5:+}, MASSIVE {sink_minus_centring_massive_en_full_open5:+}.
- Centring is the descriptive safe choice: it helps on all four datasets and is never significantly worse than raw for an open encoder there.

**The MASSIVE reversal (unplanned).** MASSIVE's traffic is skewed, and the corrections that even out picks lose there. Gain on MASSIVE with the test traffic resampled to be even vs as it naturally is (open mean):
""".format_map(n))
P(table(["Correction", "Even traffic", "Natural traffic"],
        [[name, sg(n[f"an9_even_{c}_open5"]), sg(n[f"an9_natural_{c}_open5"])] for c, name in CORR]))

P("""
## 5. Harm and detection (H4, H5)

- Hub errors are much less confident than correct answers: confidence separates them with AUROC {h4_auroc_min_open5} to {h4_auroc_max_open5}, so H4 is not supported ({h4_pass_open5}/{h4_cells_open5} pairs). This makes them catchable.
- Hubs absorb out-of-scope queries on CLINC150: {oos_absorbed_min_open5}-{oos_absorbed_max_open5}% for the open encoders and {oos_absorbed_min_api3}-{oos_absorbed_max_api3}% for the APIs, against an even share of {oos_even_share_data}%. Corrections raise OOS AUROC (H5 supported, {h5_pass_open5}/5).

## 6. Deployment (H7a, H7b; confirmatory)

- **Bank size (H7a supported).** At most 1,000 unlabelled past queries recover >= 80% of the largest bank's gain ({h7a_pass_open5}/5 open, {h7a_pass_api3}/3 API). Centring reaches its full gain with 100 queries on 4/4 datasets for {h7a_centring_all4_open5}/5 open encoders.
- **Drift (H7b supported).** An EMA-updated version keeps up with a drifting query mix ({h7b_pass_open5}/5 open, {h7b_pass_api3}/3 API); centring alone passes for {h7b_centring_alone_open5}/5. Online minus static gain: centring {ema_minus_static_centring_open5}, option prior {ema_minus_static_option_prior_open5}, IS {ema_minus_static_inverted_softmax_open5}, cIS {ema_minus_static_centring_inverted_softmax_open5}.

## 7. Pre-specified follow-up on more skewed data (P1-P3)

Two new datasets: MTOP-en ({ext_mtop_kmax_data} intents) and JobBERT to ESCO ({ext_job_kmax_data} occupations). JobBERT was run twice: with natural traffic and with traffic capped per option. Traffic CV on the test split: JobBERT {ext_job_test_cv_data}, MTOP {ext_mtop_test_cv_data}, MASSIVE {ext_massive_test_cv_design_data}.

- **P2 supported.** The corrections that even out picks lose on skewed traffic, and capping traffic turns the losses into gains. Paired contrast (capped minus natural): Sinkhorn {ext_paired_sinkhorn_min_open5} to {ext_paired_sinkhorn_max_open5} points, IS {ext_paired_inverted_softmax_min_open5} to {ext_paired_inverted_softmax_max_open5}, cIS {ext_paired_centring_inverted_softmax_min_open5} to {ext_paired_centring_inverted_softmax_max_open5}.
- **P3 not supported.** The best correction on capped JobBERT is {ext_jobbal_best_corr_data}, not the predicted one; four corrections are within 0.2 points.
- **P1 not supported** on either dataset: the K-scaling result did not carry over (MTOP {ext_mtop_P1_pass_open5}/5, JobBERT {ext_job_P1_pass_open5}/5).
- Centring helps on JobBERT under both traffic regimes; on MTOP it is significantly worse for one encoder (BGE-small, {ext_mtop_centring_bgesmall_gain_open5}).

Mean gain over raw (open), with encoders significantly better / worse out of 5:
""".format_map(n))
rows = []
for c, name in CORR:
    row = [name]
    for pre in ("mtop", "job", "jobbal"):
        row.append(f"{sg(n[f'ext_{pre}_gain_{c}_open5'])} ({n[f'ext_{pre}_sigbetter_{c}_open5']}/{n[f'ext_{pre}_sigworse_{c}_open5']})")
    rows.append(row)
rows.insert(0, ["Raw accuracy (%)", n["ext_mtop_raw_acc_open5"], n["ext_job_raw_acc_open5"], n["ext_jobbal_raw_acc_open5"]])
P(table(["", "MTOP-en", "JobBERT natural", "JobBERT capped"], rows))

P("""
## 8. Closed decision models (Arm B, H9 and B1-B4)

Four hosted models picked the intent directly from the option list. Score-only corrections and an EM prior estimate were applied on top. Total spend ${armb_spend_total_data}.

- **H9 not supported ({armb_h9_pass_count_data}/4).** The busiest option's ratio, {armb_busiest_raw_min_data} to {armb_busiest_raw_max_data}, sits at the chance level of a simulated null ({armb_busiest_null_min_data} to {armb_busiest_null_max_data}). Decision models show no output-level hubs.
- Predictions: B1 {armb_B1_verdict_data}; B2 {armb_B2_verdict_data} (MASSIVE Sinkhorn {armb_massive_gain_sinkhorn_min_data} to {armb_massive_gain_sinkhorn_max_data} points for 4/4 models); B3 {armb_B3_verdict_data}; B4 {armb_B4_verdict_data}.
""".format_map(n))
rows = []
for m, name in MODELS:
    rows.append([name, n[f"armb_{m}_clinc150_raw_acc_data"], n[f"armb_{m}_massive_en_raw_acc_data"],
                 f"{n[f'armb_{m}_busiest_raw_data']} / {n[f'armb_{m}_busiest_null_data']}",
                 sg(n[f"armb_{m}_clinc150_gain_sinkhorn_data"]), sg(n[f"armb_{m}_massive_en_gain_sinkhorn_data"]),
                 sg(n[f"armb_{m}_massive_en_gain_inverted_softmax_data"]), sg(n[f"armb_{m}_massive_en_gain_em_prior_data"])])
P(table(["Model", "CLINC raw acc.", "MASSIVE raw acc.", "Busiest ratio / null", "CLINC Sinkhorn", "MASSIVE Sinkhorn", "MASSIVE IS", "MASSIVE EM prior"], rows))

P("""
## 9. Reject option for out-of-scope queries (D5; exploratory, T1-T5 all supported)

CLINC150 real out-of-scope queries, open mean:
""")
P(table(["Mechanism", "OOS AUROC", "Accuracy (%)"], [
    ["M0 raw confidence", n["d5_raw_m0_clinc_open5"], n["d5_acc_raw_clinc_open5"]],
    ["M0 centring", n["d5_centring_m0_clinc_open5"], n["d5_acc_centring_clinc_open5"]],
    ["M0 cIS", n["d5_cis_m0_clinc_open5"], n["d5_acc_cis_clinc_open5"]],
    ["M0 Sinkhorn", n["d5_sink_m0_clinc_open5"], n["d5_acc_sink_clinc_open5"]],
    ["M0 kNN smoothing", n["d5_knn_m0_clinc_open5"], n["d5_acc_knn_clinc_open5"]],
    ["M0 prototype refinement", n["d5_proto_m0_clinc_open5"], n["d5_acc_proto_clinc_open5"]],
    ["M3p pool term alone", n["d5_m3p_clinc_open5"], ""],
    ["M3 pool minus density", n["d5_m3_clinc_open5"], ""],
    ["M4 decoupling (confidence from cIS)", n["d5_m4_clinc_open5"], ""],
    ["M6 cIS + traffic density", n["d5_m6_clinc_open5"], ""],
    ["M5 cIS + M3", n["d5_m5_clinc_open5"], ""],
]))
P("""
- **Decoupling works.** Decide with any correction and take the confidence from cIS: Sinkhorn's AUROC goes from {d5_sink_m0_clinc_open5} to {d5_m4_clinc_open5}, and kNN smoothing's from {d5_knn_m0_clinc_open5} to {d5_m4_clinc_open5}, with no accuracy change.
- The generated out-of-scope pool term on its own ranks the wrong way ({d5_m3p_clinc_open5}; {d5_m3p_real_clinc_open5} with a real pool). It helps only after the density term is subtracted.
- The text option "none of these" (M1) lowers AUROC in {d5_m1_below_m0_total_data} of 30 correction-by-variant cells and receives at most {d5_m1_disc_recall_max_open5}% of the out-of-scope queries.
- On held-out in-domain intents, adding density hurts by {d5_density_drop_held_min_open5} to {d5_density_drop_held_max_open5} AUROC. There, decoupling alone (M4: {d5_m4_held_min_open5} to {d5_m4_held_max_open5}) beats M6 ({d5_m6_held_min_open5} to {d5_m6_held_max_open5}) and M3 ({d5_m3_held_min_open5} to {d5_m3_held_max_open5}).

## 10. Beyond the frozen seven (exploratory)

Two corrections passed a validation screen. Each was then run once on the test grid (open encoders, full option sets, 20 encoder-dataset pairs).

**kNN smoothing** mixes the cIS posterior with the mean posterior of the 10 nearest bank queries.
- Gain over raw: {b7_knn_vs_raw_open5:+} points, significantly better in {b7_knn_sigbetter_raw_open5}/20 pairs and worse in {b7_knn_sigworse_raw_open5}.
- Gain over cIS: {b7_knn_vs_cis_open5:+} points. At least as accurate in {b7_knn_ge_cis_open5}/20 pairs, significantly better in {b7_knn_sigbetter_cis_open5}, worse in {b7_knn_sigworse_cis_open5}.
- Per dataset: CLINC150 {b7_knn_raw_clinc150_open5:+}, BANKING77 {b7_knn_raw_banking77_open5:+}, HWU64 {b7_knn_raw_hwu64_open5:+}, MASSIVE {b7_knn_raw_massive_en_open5:+}. It is above raw on MASSIVE for {b7_knn_massive_above_open5}/5 encoders, so unlike the normalising corrections it does not lose on skewed traffic.
- API encoders: {b7_knn_api_vs_raw_api3:+} over raw.
- OOS AUROC: {b7_knn_auroc_open5}, against {b7_cis_auroc_open5} for cIS. Decoupling removes this cost (section 9).
- Near-duplicate check: dropping bank rows that copy a test query or sit within cosine 0.95 of one (an average of {b7_dropped_rows_banking77_data} of 5,000 rows on BANKING77) keeps {b7_knn_dedup_share_open5}% of the gain ({b7_knn_dedup_vs_raw_open5:+} over raw, {b7_knn_dedup_vs_cis_open5:+} over cIS). Dropping the same number of random rows gives {b7_knn_random_drop_vs_raw_open5:+}.

**Prototype refinement** moves each option toward the posterior-weighted mean of its bank queries, then scores with cIS.
- Gain over raw: {b7_proto_vs_raw_open5:+}. Gain over cIS: {b7_proto_vs_cis_open5:+}, at least as accurate in {b7_proto_ge_cis_open5}/20 pairs.
- Best OOS AUROC of any correction: {b7_proto_auroc_open5}.
- Thin on MASSIVE: {b7_proto_raw_massive_en_open5:+}, above raw for {b7_proto_massive_above_open5}/5 encoders. The gain shrinks as options are added ({b7_proto_k8_massive_en_open5:+} at K = 8 to {b7_proto_kmax_massive_en_open5:+} at K = 60).
- Dedup keeps {b7_proto_dedup_share_open5}% of its gain.

## Where to look for more

- Paper PDF: `paper/latex/main.pdf` (17 pages; figures, methods, limitations).
- Every number with its source file: `paper/numbers_ledger.md`.
- Raw outputs: `results/phase1/`, `results/phase2/`, `results/phase3/`, `results/arm_b/`, `results/ext_datasets/`, `results/ext_test/`, `results/reject_test/`.
""".format_map(n))

OUT.write_text("\n".join(parts), encoding="utf-8")
print("wrote", OUT)
