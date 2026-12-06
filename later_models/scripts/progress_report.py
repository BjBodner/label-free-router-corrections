"""Phase 0 progress report: figures + analysis, every number read from the ledger.



    python scripts/progress_report.py [out_dir]



Writes <out_dir>/report.md next to <out_dir>/figures/*.png (run progress_plots.py first).

"""

import os

import sys

from pathlib import Path



import pandas as pd



ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from pilot_ledger import ITERATIONS, TARGET, TARGET_BUSIEST  # noqa: E402



NAME = {"raw": "raw cosine", "centring": "centring", "option_prior": "option prior",

        "csls": "CSLS", "inverted_softmax": "inverted softmax"}

ORDER = list(NAME)





def pct(x):

    return f"{x * 100:.1f}%"





def main():

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("HUBOPT_REPORT_DIR", ROOT / "results" / "progress"))

    L = pd.read_csv(ROOT / "results" / "progress" / "pilot_ledger.csv")

    cur = int(L.iteration.max())

    big = L[(L.encoder == "bge-large") & (L.K == 150)]

    g = big[big.iteration == cur].set_index("correction")

    passed = [i for i in sorted(big.iteration.unique())

              if (big[big.iteration == i].dev_from_target_pts.abs() <= 0.5).all()]

    first_pass = passed[0] if passed else None

    curve = L[(L.iteration == cur) & (L.encoder == "bge-large")].pivot(index="K", columns="correction", values="acc")

    gains = ((curve.inverted_softmax - curve.raw) * 100).round(1)

    raw_range = big[big.correction == "raw"].acc

    small = L[(L.iteration == cur) & (L.encoder == "bge-small") & (L.K == 150)].set_index("correction")

    best_row = big.loc[big.acc.idxmax()]



    rows = []

    for i in sorted(big.iteration.unique()):

        h = big[big.iteration == i].set_index("correction")

        ok = (h.dev_from_target_pts.abs() <= 0.5).all()

        rows.append(f"| {i} | {ITERATIONS[i][0]} | " + " | ".join(f"{h.loc[c, 'acc'] * 100:.1f} ({round(h.loc[c, 'dev_from_target_pts'], 1) + 0:+.1f})" for c in ORDER)

                    + f" | {'**pass**' if ok else 'fail'} |")

    lowtab = [f"| {NAME[c]} | {g.loc[c, 'acc'] * 100:.1f} | {int(g.loc[c, 'busiest_picks'])} (proposal {TARGET_BUSIEST[c]}) | "

              f"{pct(g.loc[c, 'top_err_share'])} | {pct(g.loc[c, 'oos_absorbed'])} | {g.loc[c, 'oos_auroc']:.3f} | {pct(g.loc[c, 'ece'])} |"

              for c in ORDER]

    small_line = ""

    if len(small):

        sg = (small.loc["inverted_softmax", "acc"] - small.loc["raw", "acc"]) * 100

        small_line = (f"BGE-small (33M) is not immune either: its busiest option is picked {int(small.loc['raw', 'busiest_picks'])} times "

                      f"under raw cosine, and inverted softmax gains {sg:+.1f} points at K = 150 (proposal: 81 picks, +3.3).")



    md = f"""# Phase 0 progress report: pilot reproduction



Current iteration: **{cur}** ({ITERATIONS[cur][0]}). The report is regenerated after every iteration, and every number below is read from `results/progress/pilot_ledger.csv`.



## Where we are



- **Gate:** {"passed at iteration " + str(first_pass) + ". All five pilot accuracies are within Â±0.5 points of the proposal" if first_pass else "not passed yet"}. The cause of the earlier misses was found: the original pilot put BGE's retrieval instruction in front of every query. With it, the low-level metrics reproduce too, not only accuracy (table below).

- **Best so far:** inverted softmax, {g.loc['inverted_softmax', 'acc'] * 100:.1f}% at K = 150 (raw cosine {g.loc['raw', 'acc'] * 100:.1f}%). The highest number in any iteration is {best_row.acc * 100:.1f}% ({NAME[best_row.correction]}, iteration {int(best_row.iteration)}). It came from a query format that does not match the pilot, so it is not the reference.



![Gate tracker](figures/1_gate_tracker.png)



| Iteration | Setting | raw | centring | option prior | CSLS | inv. softmax | Gate |

|---|---|---|---|---|---|---|---|

{chr(10).join(rows)}



Each cell gives accuracy % at K = 150 for BGE-large, with the difference from the proposal in brackets. The proposal's numbers are 71.9 / 74.1 / 73.4 / 74.6 / 76.0.



## High level: the effect is real and grows with K



![Scaling](figures/2_scaling_with_K.png)



- **Gains rise with K.** Inverted softmax gains {", ".join(f"{gains[k]:+.1f} at K = {k}" for k in gains.index)}. The direction matches the proposal and H1: the bigger the option set, the more correcting hubs pays.

- **One deviation.** At K = 8 the gain is {gains.iloc[0]:+.1f}, against +1.6 in the proposal's chart. The K-subsets are drawn from new seeds, and with 8 options the gain is close to the noise floor. Phase 1 should therefore treat small-K gains as roughly zero and rest H1 on the slope.

{('- ' + small_line) if small_line else ''}



## Low level: hubs, errors, OOS and calibration



![Concentration](figures/3_hub_concentration.png)



| Correction | Acc % | Busiest picks (true 30) | Errors on 10 busiest | OOS absorbed by them | OOS AUROC | ECE |

|---|---|---|---|---|---|---|

{chr(10).join(lowtab)}



- **Hubs concentrate errors.** Under raw cosine the busiest option is picked {int(g.loc['raw', 'busiest_picks'])} times against a true 30. The 10 busiest options take {pct(g.loc['raw', 'top_err_share'])} of all errors, against an even share of 6.7%.

- **Inverted softmax flattens the pick distribution most.** It cuts the busiest option to {int(g.loc['inverted_softmax', 'busiest_picks'])} picks, the hub error share to {pct(g.loc['inverted_softmax', 'top_err_share'])} and OOS absorption to {pct(g.loc['inverted_softmax', 'oos_absorbed'])}.



![Harm and OOS](figures/4_harm_and_oos.png)



- **The metrics disagree, as H6 predicts.**

  - Inverted softmax is best on accuracy and concentration.

  - Centring is best on OOS AUROC ({g.loc['centring', 'oos_auroc']:.3f} vs {g.loc['raw', 'oos_auroc']:.3f} for raw).

  - CSLS raises accuracy but puts *more* errors on hubs ({pct(g.loc['csls', 'top_err_share'])}) and lowers AUROC ({g.loc['csls', 'oos_auroc']:.3f}).

  - Calibration after temperature scaling barely moves ({pct(g[['ece']].min().iloc[0])}â€“{pct(g[['ece']].max().iloc[0])}).

- **Early read on H4 (exploratory, pilot data).** Hub-attracted errors get {g.loc['raw', 'conf_hub_errors']:.2f} confidence on average, against {g.loc['raw', 'conf_correct']:.2f} for correct answers. They are *less* confident, so H4 ("as confident as correct answers") looks unlikely. Under the proposal's Phase 2 checkpoint, the paper would then lead with scaling, not harm.



![Low-level by iteration](figures/5_lowlevel_by_iteration.png)



- **Formatting is a nuisance variable as large as some effects.** Changing only the text format moved raw accuracy by {(raw_range.max() - raw_range.min()) * 100:.1f} points across iterations, and in iteration 2 it swapped the order of centring and option prior. Inverted softmax stayed best on accuracy and concentration in every iteration.



## Recommendations



1. **Close Phase 0 on this setting.** Freeze the BGE instruction in `hubopt/encoders.py` (done) and record it in `docs/preregistration.md`. For every encoder, use the query format its model card documents (E5 `query: `, BGE instruction, GTE none), and fix those formats before Phase 1.

2. **Pre-register the formatting check as exploratory.** Report one robustness row (no instruction) per encoder outside the H1â€“H9 family. Iterations 1â€“3 show it can move results by about 2 points.

3. **Rest H1 on the scaling slope, not on the small-K gain.** The K = 8 gain is near zero, so keep 30 subsets per K and the slope test as written.

4. **Fix Î², k and Ï„ before any Phase 1 test number exists.** Either keep the config values, or write a dev-split tuning rule into the pre-registration now. NNN and Sinkhorn are already in `configs/phase1_confirmatory.yaml` and have not been run on test data.

5. **Expect H4 to fail and plan the framing now.** The pilot suggests hub errors are less confident. Confidence-based escalation may already catch many of them, which is a useful practical result in itself.

6. **Remaining Phase 0 items before the Phase 1 run:**

   - definition files for all intents (LLM draft, hand-check 10%, freeze);

   - pick the HWU64 source and the ModernBERT checkpoint;

   - hash the Phase 1 config into the pre-registration and commit it.

"""

    import yaml

    ck = yaml.safe_load((ROOT / "docs" / "phase0_checklist.yaml").read_text())

    mark = {"done": "[x]", "waiting-benjy": "[ ] **waiting for Benjy:**", "todo": "[ ] to do:"}

    calls = pd.read_csv(ROOT / "results" / "progress" / "llm_calls.csv")

    spent = calls.cost_usd.sum()

    md += f"""

## Phase 0 close-out (latest iteration)



{chr(10).join(f"- {mark[c['status']]} {c['item']}" for c in ck)}



![LLM call cost](figures/6_llm_call_cost.png)



- **Token-efficiency finding.** A plain headless `claude -p` call (tools off, custom system prompt) still sent {int(calls.context_tokens.max()):,} tokens of user context: CLAUDE.md, skills, MCP tool schemas and memory. One-line answers cost ${calls.cost_usd.max():.2f}. At that rate the 200-candidate discovery run would have cost about ${calls.cost_usd.max() * 200:.0f}. All LLM calls now go through `hubopt/llm.py`, which isolates each call and aborts if context goes over 20k tokens.

- **LLM spend in Phase 0:** ${spent:.2f} recorded in `results/progress/llm_calls.csv`. One more un-isolated call (the first, failed definitions attempt) didn't capture its cost; by the probe's numbers it was about ${calls.cost_usd.max():.2f}. The definitions for all 351 intents cost ${calls[calls.purpose.str.startswith('definitions')].cost_usd.sum():.2f}.

- **Dataset note for Phase 1.** HWU64 has 3 to 19 test queries per intent, and MASSIVE has 0 to 209 (it covers 59 of 60 intents). On these two datasets "busiest ÷ expected" mixes hubness with natural class frequency, so the pre-registration adds picks ÷ true count per option.

"""

    (out / "report.md").write_text(md, encoding="utf-8")

    print(out / "report.md")





if __name__ == "__main__":

    main()

