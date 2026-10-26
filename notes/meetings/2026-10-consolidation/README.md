# Consolidation: what the campaigns now show, and what goes in the paper

Meeting note, 25 October 2026. Figures: `uv run --group notebook python notes/meetings/2026-10-consolidation/make_figures.py`
(from the repo root; they read frozen results in `data/`). Details: `notebooks/case_a_results.ipynb`,
`case_b_results.ipynb`, `case_b_ac.ipynb`, `case_b_robustness.ipynb`; runs in `notes/runs.md`.

## 1. How the method narrative changes

**Before:** learn P(failure | design) from simulations, embed it in a MILP, and get safer decisions than SAA with less
data. **The results no longer support "safer than SAA" as the headline.** They support:

> **The TPM turns a simulator into a tractable, fixed-size chance constraint. Its decision quality matches strong
> sampling baselines where those still work, and it remains usable where they do not: with more data, with more
> complex physics, and (G2) with larger design spaces.**

What holds:
1. **Simulation is separated from optimization.** The simulator can be anything (DC or AC power flow, a battery
   controller); the TPM learns from its labels and the MILP never sees the physics. G1-AC shows it: SAA cannot embed
   AC, and TPM-AC is safe exactly where AC changes the answer.
2. **The optimization does not grow with data.** Fixed MILP size, seconds with the group cuts, at any number of
   scenario days; SAA grows with them and stops solving from about 200-500 days on Garver.
3. **Decision quality is comparable to SAA, not better.** Real wins with scarce data in specific cases (Case A
   ε 0.05, Case B ε 0.10, against plain SAA), but a conservative SAA matches or beats the TPM where SAA solves.

What the paper must state as limits:
4. **The TPM is conservative by construction:** it declines, or overpays when it decides (amber in figs. 1b, 5). It
   buys safety with cost, most at small ε and with little data.
5. **Accuracy near flat boundaries is limited** by the model's error floor (about 0.01). More components lower it, but
   near-ties with the truth remain (Case A ε 0.10).

**This makes G2 the decisive experiment:** Garver can show 1-3 only at small scale; G2 must show 2 where enumeration
and SAA truly fail.

## 2. The claims, in one page

| # | Claim for the paper | Evidence | Limit |
|---|---|---|---|
| 1 | **The TPM's MILP does not grow with data; SAA's does, until it stops solving.** | Case A: SAA 1.5 s at 50 days → about 37 min at 2,000 (3 of 15 at the 1-hour limit); Case B: SAA 2 s → 47 min at 200 days, every solve at the limit from 500. The TPM MILP has a fixed size and solves in 2–7 s at every size with cuts (fig. 3). | SAA is a single monolithic MILP; decomposition would push its limit (stated, not tested). |
| 2 | **With scarce data the TPM's decisions are safer than plain SAA's where the boundary is clear.** | Paired on the same days: Case A ε 0.05, 44 vs 2 trials (p < 0.0001); Case B ε 0.10, 17 vs 1 (p = 0.0001) (figs. 1, 2). | Not a general advantage: Case A ε 0.10 is a tie (flat boundary), and SAA catches up with ≥ 1,000 days. |
| 3 | **The TPM hides physics SAA cannot embed.** Trained on AC labels, it is safe where AC changes the answer; plans made with DC physics are not. | Garver under AC: for ε 0.03–0.05, TPM-AC 55–100% safe from 50 days, TPM-DC down to 3–13% and SAA-DC ≤ 40% (figs. 4, 5). | Only where AC changes the answer (ε between the DC and AC risk of the DC optimum, 2.5–5.8%). At ε ≤ 0.02 TPM-AC is data-limited. |
| 4 | **At very small ε the TPM is cautious.** It declines when its model cannot certify a plan, and its decisions are then safe. | Case B ε 0.01: among trials where both decide, 12 vs 0; counting no decision as not safe, SAA is ahead (45 vs 17). | With little data it often finds no plan; with more data its premium shrinks (+3% at 1,000 days). |
| 5 | **Honest statement:** against a conservative SAA (the literature's fix), the TPM has no statistical edge on Garver where SAA solves. | ε 0.10, 8 vs 5 (p = 0.58); ε 0.01 conservative SAA is safer, 44 vs 12, at about 10% cost premium vs the TPM's 30% (fig. 2). | It uses twice the data (training + validation sample). From 500 days its solves stop at the 1-hour limit like plain SAA's (no plan in 40-60% of trials at 1,000 days). |

**So the paper's argument on Garver rests on claims 1 and 3 (computation and representation); claim 2 is real but
case- and ε-specific, and claim 5 must be stated.** G2 then tests claim 1 where enumeration and SAA truly fail.

## 3. What changed since the Garver meeting, and why

| Amendment | Why | Effect on the numbers |
|---|---|---|
| **Case A SAA is a MILP** with the battery controller in its constraints (not enumeration) | A fair SAA optimizes over the scenarios; enumeration is not available beyond toy sizes | SAA is exact (462 of 462 optimal solves match enumeration) and its solve time grows with K |
| **Group no-good cuts** (follow-up ICLR paper) in the TPM MILP, solved with presolve off | Make larger models solvable; presolve made Gurobi miss the optimum in 6 of about 1,200 solves | TPM median 1.6 s (Case A), 2.6–7 s (Case B); C = 512 solvable (18 s); every decision matches enumeration |
| **Tie-breaks** among equal-cost plans: TPM by its lowest risk, SAA by fewest sampled failure days then shed | Garver has many equal-cost plans; both solvers picked among them arbitrarily | Case B ε 0.05 paired count 25 vs 9 → 12 vs 10 (SAA had been picking unsafe tied plans); under AC, ε 0.07–0.10 shares rose to 81–100% for both TPMs |
| **SAA evened out** where it solves: Case A 1,000 days to 30 trials, all ε at 2,000; Case B all ε at 200 | Comparisons with unequal coverage | Case A ε 0.10: 13 vs 8 → 13 vs 13; ε 0.01: 23 vs 23 → 37 vs 25 |
| **SAA completed** (26 Oct): Case B plain SAA at all ε for 500 and 1,000 days, conservative SAA from 10 to 1,000 days (5 trials from 200) | No figure with missing SAA points | Case B ε 0.10 paired 13 vs 1 → 17 vs 1; against conservative SAA 8 vs 5 (ε 0.10) and 12 vs 44 (ε 0.01) |
| **Canonical G1-AC campaign**: AC labels for all 96 plans on 1,000 days, 31 trials per size, ε 0.01–0.10 | Test whether AC non-linearities can be hidden in the TPM | Claim 3 |
| **AC truth extended**: 31 ambiguous plans to 1,000 days; 02100 and 30100 to all 6,938 days | Some verdicts were within the truth's noise | 02100's AC risk 6.1% → 5.8%: the AC window is ε 0.03–0.05 (not 0.06) |
| **Reviewer-style checks A–F** | Pre-empt the obvious objections | Section 4 |

## 4. Results

**Fig. 1 — Case A: share of decisions that truly meet ε.** TPM safer with scarce data at ε 0.05; ε 0.10 is a tie
(the flattest boundary); ε 0.01 the TPM declines with scarce data and is safer from 500 days.

![Case A safety](case_a_safety.png)

**Fig. 1b — Case A: what each decision was.** The same decisions split by outcome: safe at the optimum's cost, safe
but overpaid, indistinguishable from ε (the truth's interval contains ε), unsafe, or no decision. When the TPM is
safe it mostly overpays; SAA reaches the optimum's cost more often from 500 days. At ε 0.10 most TPM misses are truly
unsafe; only about a quarter are the near-tie 10+70 (P 0.1012 ± 0.002).

![Case A outcomes](case_a_outcomes.png)

**Fig. 2 — Case B (DC): the same, with conservative SAA.** The TPM is safer than plain SAA at ε 0.10 with little
data; conservative SAA closes that gap and is safer at ε 0.01. From 500 days both SAA variants stop at the 1-hour limit
and often return no plan; the TPM stays at 100%.

![Case B safety](case_b_safety.png)

**Fig. 3 — Solve time vs data.** The SAA MILP grows with the number of scenario days until the 1-hour limit; the TPM
MILP's size is fixed (dashed: with the group cuts).

![Solve time](solve_time.png)

**Fig. 4 — Where AC changes the answer.** Lowest risk reachable within each budget, under DC and AC. The DC optimum
(02100, cost 80) fails on 2.5% of days under DC and 5.8% under AC: for ε in between, DC says "80 is enough", AC says
"you need 110".

![AC frontier](ac_frontier.png)

**Fig. 5 — Decisions scored under AC, by outcome.** In the shaded window (ε 0.03-0.05) the TPM trained on DC labels
chooses 02100 more confidently with more data and turns red; the TPM trained on AC labels stays safe, mostly at the AC
optimum's cost. At ε 0.06 the DC-planned "safe" decisions are really grey: 02100's 5.8% cannot be told apart from 6%.
From ε 0.07 DC planning is simply correct, because AC no longer changes the answer.

![AC outcomes](ac_outcomes.png)

**Why ε 0.06 is a near-tie, not a failure.** Two things meet there, neither from the methods:
- **a cheap plan sits right at that ε:** Garver's plans come in discrete cost levels, and the cheapest one that could
  meet ε 0.06 is 02100, with AC risk about 5.8%, 0.2 points below ε. Any reasonable method picks it, and its verdict
  hinges on those 0.2 points;
- **the truth cannot be known more precisely:** it is estimated over all 6,938 historical weather days, which gives
  5.25-6.35% at 5.8%; the interval contains 6%, and more simulation on the same days cannot shrink it (more load draws
  per day would help only a little, since weather drives the variation).

In the paper: report ε values whose optimum sits within the truth's interval as ties (decision correct up to the
truth's precision), as for Case A's 10+70 at ε 0.10 (P 0.1012), or leave them out of the ε sweep.

## 5. Robustness (`notebooks/case_b_robustness.ipynb`)

| Check | Result |
|---|---|
| A. Truth without the decision's own training days (training and truth share weather days) | Verdicts unchanged: 0 of 905 DC and 1 of 3,223 AC (unsafe → indistinguishable) |
| B. Three-way verdicts (safe / indistinguishable / unsafe) | DC almost never ambiguous (2 of 905); under AC 8% are, and they sit on 02100 at ε 0.06 (5.8% vs 6%, a near-tie no simulation can resolve) and plans near 1% at ε 0.01 |
| C. Paired McNemar tests | Real: Case A ε 0.05 and Case B ε 0.10 (TPM), Case B ε 0.01 (SAA). The rest are statistically comparable |
| D. Failure threshold τ = 0.5% and 2% | Same pattern at every τ; optimal costs unchanged |
| E. Trial overlap | Trials share training days at large K, so intervals there are somewhat narrow (one sentence in the paper) |
| F. Conservative SAA (Luedtke & Ahmed 2008; α chosen as in Pagnoncelli, Ahmed & Shapiro 2009) | Claim 5 |

## 6. Plan

1. **Freeze Garver (G1)** with the results above; the paper's Case B section uses figs. 2–5 and states claim 5.
2. **G2** (design in PR #27, decisions pending): Garver with a non-enumerable candidate set, where claim 1 is tested
   at scale. **Conservative SAA is the SAA baseline there.**
3. **Still open from the plan:** shifted-distribution test, discriminative-surrogate baseline (run or argue), theory,
   and the paper text (claims as in section 1).
