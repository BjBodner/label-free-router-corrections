# Credibility analyses E1–E4: results (EXPLORATORY, 2026-12-03)

**Pre-registration.**
- Design and predictions are in `DESIGN.md`.
- The design and scripts were hashed in `FROZEN.sha256` and committed in 97e991b, before any run.
- Each analysis was run once.

**Outputs.** `results/credibility/` holds `e1_*.csv`, `e2/`, `e3/`, `e4/`, `e{1,2,3,4}_verdict.json` and
`posthoc_prior_control.json`.

**Common settings.** Open-encoder means, `name_def`, test split.

**Deviations (code bugs, no design change).**
- `e1_excess.py` crashed before producing output: K sat in the DataFrame index. The fix reads the same fields from
  `reset_index()` (commit c844674).
- `e2_matched_bank.py score`: patsy resolved `C(encoder)` to the imported corrections module. The formula now uses
  `encoder`, which statsmodels treats as categorical, so the model is the same.
- E2–E4 data were produced by the hashed code unchanged.

## Verdicts

| ID | Prediction | Verdict | Values |
|---|---|---|---|
| E1 | Over-picking beyond chance predicts the gain beyond headroom, in ≥ 4/6 cells | **not supported** (3/6) | BANKING77: positive and significant for all 3 corrections (+1.16 to +1.22 points per unit of excess, p < 1e-4). CLINC150: none (p ≥ 0.23); there excess and raw error correlate at r = 0.81. log2 K stays negative in all 6 cells. |
| E2.1 | A matched bank raises the K = 8 gain on ≥ 3/4 datasets | supported (3/4) | K = 8 best gain, matched vs unmatched: CLINC150 1.62 vs 1.01; BANKING77 1.19 vs 0.88; HWU64 2.18 vs 1.71; MASSIVE −1.29 vs +0.94 |
| E2.2 | The H1 rule passes for fewer encoders with a matched bank | **not supported** | 4/5 encoders under both (the frozen 5,000-row bank: 5/5) |
| E2.3 | log2 K coefficient (given raw error) lower with a matched bank on ≥ 3/4 | supported (3/4) | matched vs unmatched: CLINC150 −0.56 vs −0.15; BANKING77 −0.84 vs −0.45; HWU64 −1.58 vs −0.86; MASSIVE +0.41 vs −0.21 |
| E3a | At s = 0 the normalising corrections gain | supported | CLINC150: Sinkhorn +4.2, IS +2.0, cIS +3.1. BANKING77: +3.6, +2.0, +2.8 |
| E3b | Sinkhorn falls at each s step, and is below raw at s = 1 for ≥ 4/5 encoders | supported | CLINC150 +4.2 → +1.0 → −19.4 → −49.9. BANKING77 +3.6 → +0.5 → −18.8 → −32.6. 5/5 encoders below raw at s = 1 on both datasets |
| E3c | Centring ≥ 0 at every s | **not supported** | CLINC150 +1.8, +1.8, −0.3, −4.9. BANKING77 +1.4, +1.6, −0.5, −11.9 |
| E3d | The oracle prior-aware versions are ≥ 0 at every s and ≥ their uniform versions | **not supported** | Sinkhorn + oracle meets it (+4.2 to +5.3 on CLINC150, +3.6 to +16.0 on BANKING77). IS/cIS + oracle (log π added) do not: IS + oracle −0.8 (CLINC150, s = 0.5), −3.4 (s = 1); cIS + oracle −1.4 (BANKING77, s = 0.5) |
| E3e | At s = 1 the label-free prior recovers ≥ 50% of the gap to the oracle | supported | 86–110% for all 6 |
| E3f | kNN smoothing > 0 at s = 1 | **not supported** | CLINC150 −5.8, BANKING77 −6.2 (s = 1.5: −35.7, −23.2) |
| E4a | Changing only the bank prior gives ≥ half the full contrast, for IS, cIS and Sinkhorn | **not supported** | IS 1.87 of 2.51, cIS 2.11 of 2.17 (both meet it); Sinkhorn 0.58 of 5.20 (does not) |
| E4b | Changing only the test set gives < half | **not supported** | IS 2.60, cIS 2.09, Sinkhorn 5.17 (each about the full contrast) |
| E4c | On natural traffic, the label-prior versions are ≥ raw for ≥ 4/5 encoders | supported (5/5 for all three) | Mean gain over raw: IS + prior +7.5, cIS + prior +7.3, Sinkhorn + prior +11.0 (uniform versions −1.9, −1.1, −4.2) |

**Skew levels in E3.** The top intent's share divided by the mean share is 1 / 6.5 / 26.8 / 61.2 on CLINC150 and
1 / 4.8 / 15.6 / 32.3 on BANKING77 (s = 0 / 0.5 / 1 / 1.5). For comparison, MASSIVE's training split has 3.7×.

**E4 reproduction.** The NB/NT and CB/CT cells reproduce the frozen extension run exactly (max difference 0.0).

## Post hoc control: the label prior alone

`posthoc_prior_control.py` was added after the results above were seen. It scores raw + prior:
argmax(β·cos + log π), where β is the scale-free inverted-softmax temperature. The E3 draws are reproduced exactly;
raw accuracy is asserted equal to the E3 rows.

| Setting | Raw + prior vs raw | Best prior-aware correction vs raw |
|---|---|---|
| CLINC150, s = 0.5 / 1 / 1.5 (oracle π) | −5.4 / −15.7 / −8.4 | Sinkhorn + oracle +5.3 / +4.7 / +4.2 |
| BANKING77, s = 0.5 / 1 / 1.5 (oracle π) | −5.6 / −16.4 / +1.3 | Sinkhorn + oracle +4.3 / +5.3 / +16.0 |
| JobBERT natural (label counts) | +4.0 | Sinkhorn + prior +11.0 |

On raw cosine scores, the prior alone is not a gain: its effect depends on the temperature it is combined at. The
prior-aware Sinkhorn's gain therefore comes from the correction with the right marginal, not from the prior
on its own. On JobBERT, the bank adds about 7 points beyond the prior alone.

## Reading

1. **H1 is headroom, and the bank mismatch did not create it** (E1, E2).
   - With a matched bank, small-K gains rise on three datasets: the frozen grid understated them. The H1 rule
     still passes for 4/5 encoders.
   - Net of raw error, the gain falls with K under either bank, more steeply with the matched one.
   - Over-picking beyond chance adds explanatory power on BANKING77 but cannot be separated from raw error on
     CLINC150.
   - Statement for the paper: "the points recovered grow with K because errors grow with K. Over-picking explains
     part of the gain beyond raw error on one of two balanced datasets."
2. **The traffic-skew mechanism is now shown by intervention** (E3).
   - On two balanced datasets, only the traffic prior is manipulated. Every normalising correction goes from a gain
     to a large loss as skew grows (Sinkhorn +4 → −50 on CLINC150), on 5/5 encoders.
   - This is the causal test the MASSIVE observation lacked.
3. **Two current paper claims fail under controlled skew.**
   - **Centring is not skew-proof.** It loses at s ≥ 1 (−0.3 to −11.9). The guide's "safe default" should be
     limited to mild skew.
   - **kNN smoothing does not survive skew.** −6 at s = 1 and −23 to −36 at s = 1.5. Its MASSIVE result (mild skew,
     3.7×) does not generalise. The "does not lose on skewed traffic" sentence in §5.5 must go.
4. **A prior-aware Sinkhorn fixes it** (E3d partial, E3e, E4c).
   - With the true prior as its column marginal, Sinkhorn gains at every skew level, up to +16 points.
   - With a label-free prior estimated from centring's picks on the bank, it recovers 86–95% of the gap at s = 1.
     That estimate hurts on balanced traffic (−0.8 to −7 at s = 0), so it should be used only when skew is
     evident.
   - Simply adding log π to IS/cIS is not enough at moderate skew.
   - On JobBERT, label-count prior-aware versions turn −4.2 into +11.0 (Sinkhorn), about 7 points beyond the prior
     alone.
5. **The JobBERT contrast is about the evaluated traffic, not only the bank** (E4).
   - Sinkhorn decides the test batch jointly. With 15k natural test queries in the batch against a 3,000-row bank,
     its loss comes almost entirely from the test composition (5.17 of 5.20).
   - For IS and cIS, either a capped bank or a capped test set removes the loss (strong negative interaction). The
     loss needs both the uniform assumption and skewed traffic in what is scored.
   - The paper's "changing only the traffic prior" wording should say that the cap changes both the bank and the
     evaluated traffic, and that for Sinkhorn the evaluated batch dominates.
