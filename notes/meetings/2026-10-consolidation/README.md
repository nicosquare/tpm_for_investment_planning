# Consolidation: what the campaigns now show, and what goes in the paper

Meeting note, 25 October 2026; updated 27 October (exact-risk MILP, RTS-24). Figures: `uv run --group notebook python notes/meetings/2026-10-consolidation/make_figures.py`
(from the repo root; they read frozen results in `data/`). Details: `notebooks/case_a_results.ipynb`,
`case_b_results.ipynb`, `case_b_ac.ipynb`, `case_b_robustness.ipynb`, `case_b_rts24.ipynb`, `surrogate_baselines.ipynb`;
runs in `notes/runs.md`.

## 1. How the method narrative changes

**Before:** learn P(failure | design) from simulations, embed it in a MILP, and get safer decisions than SAA with less
data. **The results no longer support "safer than SAA" as the headline.** They support:

> **The TPM turns a simulator into a tractable, fixed-size chance constraint. Its decision quality matches strong
> sampling baselines where those still work, and it remains usable where they do not: with more data, with more
> complex physics, and on a larger network with many plans (RTS-24).**

What holds:
1. **Simulation is separated from optimization.** The simulator can be anything (DC or AC power flow, a battery
   controller); the TPM learns from its labels and the MILP never sees the physics. G1-AC shows it: SAA cannot embed
   AC, and TPM-AC is safe exactly where AC changes the answer.
2. **The optimization does not grow with data.** Fixed MILP size, seconds with the group cuts, at any number of
   scenario days; SAA grows with them and stops solving from about 200-500 days on Garver, from 100 days on RTS-24.
3. **Decision quality is comparable to SAA, not better.** Real wins with scarce data in specific cases (Case A
   ε 0.05, Case B ε 0.10, against plain SAA), but a conservative SAA matches or beats the TPM where SAA solves.

What the paper must state as limits:
4. **The TPM is conservative by construction:** it declines, or overpays when it decides (amber in figs. 1b, 5). It
   buys safety with cost, most at small ε and with little data.
5. **Accuracy near flat boundaries is limited** by the model's error floor (about 0.01 in Case A, 0.014 on RTS-24).
   More components barely lower it; near-ties with the truth remain (Case A ε 0.10), and ε 0.01 on RTS-24 is beyond
   it (the TPM mostly declines).
6. **A plan-only classifier embedded in the MILP matches or beats the TPM on our cases** (section 7). Claims 1 and 3
   below hold for any embedded surrogate, not specifically for the TPM; the TPM's generative extra (conditional
   queries from one fit) is real but less accurate than per-query classifiers, and sparse labels do not change this.
   **The paper's positioning is open.**

**RTS-24 replaced G2 as the scale test** (a larger haystack on Garver was not informative). It confirms 2 on a
24-bus network with 1,536 plans, and it needed two corrections to the TPM pipeline (section 6), which are now part of
the method.

## 2. The problems and the methods

Both cases solve the same problem: **choose the cheapest investment x whose probability of a failure day is at most
ε**, min cost(x) s.t. P(failure day | x) ≤ ε, with ε ∈ {0.10, 0.05, 0.01}. One scenario is one day (24 hourly steps)
drawn from a simulator; the methods differ only in how they turn the chance constraint into a MILP.

### Case A: solar-storage for one household (statistical argument)

| Item | Definition |
|---|---|
| Decision | one battery option × one PV option: 2–30 BAT04 batteries in steps of 2 (10–150 kWh) × 20–90 PV01 panels in steps of 5 (8–36 kW), **225 designs**; catalog cost ($7,200 per battery, $320 per panel) |
| Day | Abu Dhabi weather (OEL monthly weather model fitted to the PVGIS TMY) and household load with cooling; OEL's PV self-consumption controller; grid import capped at 3 kW; battery starts at 50% |
| Failure day | unmet energy > τ = 1% of the day's load |
| Optima (reference) | ε 0.10: 10 batteries + 75 panels, $96,000; ε 0.05: 14 + 60, $120,000; ε 0.01: 20 + 80, $169,600 |

### Case B: Garver transmission expansion (network and computational argument)

| Item | Definition |
|---|---|
| Decision | circuits added per corridor, n = (4-6: 0–3, 2-6: 0–2, 3-5, 2-5, 5-6: 0–1), **96 plans**; cost 20–61 per circuit (10³ US$) |
| Day | real Husum weather 2005–2023 (6,938 days): 400 MW of wind at bus 6 next to 300 MW firm; demand at each load bus from a load model fitted on German TSO data, driven by calendar and temperature |
| Failure day | DC dispatch with redispatch and shedding as last resort (in G1-AC: AC power flow); shed energy > τ = 1% of the day's demand |
| Optima (reference) | ε 0.10 and 0.05: cost 80 (02100, i.e. 2× 2-6 + 3-5); ε 0.01: cost 110 (three plans tie) |

### Case B at scale: IEEE RTS-24 (computational argument on a larger network)

| Item | Definition |
|---|---|
| Decision | 10 candidate projects on PYPOWER's RTS-24 with Fang & Hill's (2003) expansion data (9 yes/no, 9-12 up to 2 circuits), **1,536 plans**; cost per circuit from Fang & Hill (10⁴ US$) |
| Day | Fang & Hill's ×3 scenario in a *transition* variant: the south (buses 1-10) retires 40% of its thermal for a 1,642 MW solar hub at bus 2, the north 10% for a 1,633 MW wind hub at bus 21; Husum wind and irradiance, per-bus loads |
| Failure day | DC dispatch with shedding as last resort; shed energy > τ = 1% of the day's demand |
| Optima (truth) | ε 0.10: 120; ε 0.05: 170; ε 0.01: 322. Dense: 276, 148 and 123 plans have a true risk within ±0.01 of ε 0.10, 0.05, 0.01 |

### The three methods (all cases)

- **TPM.** A mixture of C = 128 components fitted by maximum likelihood on rows (design, the day's uncertainty in four
  6-hour blocks: GHI and load in Case A, wind and demand in Case B, failure label). Every training day is simulated
  under every design (full coverage). P(failure | x) is a ratio of two mixtures, encoded exactly in a MILP with
  sp-tpm's piecewise-linear log-ratio constraint; the MILP's size depends on C and the number of designs, not on the
  data. Checkpoint: the training step with the lowest error of the predicted risk against the validation pool's
  empirical risk (mean absolute error over designs). Solved with group no-good cuts, presolve off. Case B tie-break:
  among equal-cost plans, the one with the lowest TPM risk (Gurobi solution pool).
- **SAA** (sample-average approximation). The K training days are embedded in one MILP, each with its own copy of the
  operation (Case A: the controller's equations as Gurobi general constraints; Case B: DC power flow with big-M
  constraints on the candidate circuits) and a binary z_k "day k may fail"; at most ⌊εK⌋ days may fail. Its size grows
  with K. Case B tie-break: among equal-cost plans, the fewest sampled failure days, then the least shed energy.
- **Since 27 Oct (section 6):** the TPM MILP checks every candidate plan's exact model risk against ε, in every case;
  RTS-24 trains on joint NLL + 10 × the conditional NLL of failure given the plan (Case A and Garver: joint NLL only).
- **Conservative SAA** (Case B only; Luedtke & Ahmed 2008, with α chosen as in Pagnoncelli, Ahmed & Shapiro 2009).
  SAA solved at the stricter levels α ∈ {ε/4, ε/2, ε}; each resulting plan is simulated on K further, independent
  days, and the cheapest whose failure rate there is ≤ ε is kept (none passes: no decision). It is the literature's
  standard fix for SAA's optimism; it uses 2K days.

**How decisions are scored.** Each returned design is compared with its reference risk (Wilson 95% interval): **safe**
if the interval lies below ε, **unsafe** if it lies above, **indistinguishable** if it contains ε. "No decision"
(the MILP is infeasible or hits its limit without a solution) counts as not safe.

## 3. Campaign conditions

All runs on srv-01 with Gurobi: **TPM MILP 10-minute limit, 3 threads; SAA MILP 1-hour limit, 9 threads**; TPM fits on
one GPU each. A *trial* is one training sample of K days: trial 0 takes the pool's first K days, trial t a random draw
with seed t. TPM, SAA and conservative SAA of the same (K, trial) use **the same K days**, so the comparisons are paired.

### Case A

| Item | Condition |
|---|---|
| Training pool | 10,000 simulated days (seed 13), every day under all 225 designs (2.25 M simulations) |
| Training sizes K | 50, 100, 200, 500, 1,000, 2,000 days |
| TPM | 30 trials per K; K × 225 rows each |
| SAA | 30 trials per K up to 1,000 days; 5 at 2,000 (its solves take about 37 min there, 3 of 15 hit the limit) |
| Validation pool (TPM checkpoint) | 1,000 independent days (seed 2001), all designs |
| Reference (truth) | 20,000 independent days per design (seed 1001); 100,000 for 13 designs near the optima |

### Case B (Garver, DC)

| Item | Condition |
|---|---|
| Training pool | all 6,938 weather days with one load draw (seed 10), every day under all 96 plans |
| Training sizes K | 10, 20, 50, 100, 200, 500, 1,000 days |
| TPM | 30 trials per K; K × 96 rows each |
| SAA, conservative SAA | 30 trials per K up to 100 days; 5 from 200 (each solve takes up to the 1-hour limit there) |
| Validation pool | all 6,938 days with another load draw (seed 20): TPM checkpoint; conservative SAA draws its K validation days from it (seed 1000 + t) |
| Reference (truth) | all 6,938 days × 3 independent load draws (20,814 day-scenarios per plan), all 96 plans |

### Case B under AC (G1-AC)

| Item | Condition |
|---|---|
| Labels | AC optimal power flow (PYPOWER) with shedding as last resort, for all 96 plans on 1,000 training days and 100 validation days |
| TPM-AC, TPM-DC | 31 trials per K (trial 0 first K days, 1–30 random draws from the 1,000), K 10–500, ε 0.01–0.08 and 0.10; TPM-DC is the TPM fitted on DC labels, scored under AC |
| SAA-DC | the Case B SAA decisions (ε 0.01, 0.05, 0.10 only) scored under AC; SAA cannot embed AC |
| AC truth | 200 days for most plans (57); 1,000–2,000 days for the 37 near some ε; all 6,938 days for 02100 and 30100 |

### Case B at scale (RTS-24)

| Item | Condition |
|---|---|
| Training pool | 2,000 weather days with one load draw (seed 10), every day under all 1,536 plans |
| Training sizes K | 10, 20, 50, 100, 200, 500, 1,000 days |
| TPM | 30 trials per K; C = 128, w = 10 (the w = 0 campaign is kept as the ablation) |
| SAA, conservative SAA | 10 trials per K up to 100 days, 5 from 200; 1-hour limit (complete 28 Oct; from 500 days no plan in any trial) |
| Validation pool | 2,000 days with another load draw (seed 20), all plans: TPM checkpoint; conservative SAA's validation days |
| Truth | all 6,938 days (load draw 0), all 1,536 plans |

## 4. The claims, in one page

| # | Claim for the paper | Evidence | Limit |
|---|---|---|---|
| 1 | **The TPM's MILP does not grow with data; SAA's does, until it stops solving.** | Case A: SAA 1.5 s at 50 days → about 37 min at 2,000 (3 of 15 at the 1-hour limit); Case B: SAA 2 s → 47 min at 200 days, every solve at the limit from 500; RTS-24: SAA 18 s at 10 days → the 1-hour limit at 100. The TPM MILP has a fixed size: 2–25 s (Garver), about 30 s median (RTS-24) at every K (fig. 3). | SAA is a single monolithic MILP; decomposition would push its limit (stated, not tested). |
| 2 | **With scarce data the TPM's decisions are safer than plain SAA's where the boundary is clear.** | Paired on the same days: Case A ε 0.05, 46 vs 3 trials (p < 0.0001); Case B ε 0.10, 17 vs 1 (p = 0.0001) (figs. 1, 2). | Not a general advantage: Case A ε 0.10 is a tie (flat boundary), and SAA catches up with ≥ 1,000 days. |
| 3 | **The TPM hides physics SAA cannot embed.** Trained on AC labels, it is safe where AC changes the answer; plans made with DC physics are not. | Garver under AC: for ε 0.03–0.05, TPM-AC 55–100% safe from 50 days, TPM-DC down to 3–13% and SAA-DC ≤ 40% (figs. 4, 5). | Only where AC changes the answer (ε between the DC and AC risk of the DC optimum, 2.5–5.8%). At ε ≤ 0.02 TPM-AC is data-limited. |
| 4 | **At very small ε the TPM is cautious.** It declines when its model cannot certify a plan, and its decisions are then safe. | Case B ε 0.01: among trials where both decide, 12 vs 0; counting no decision as not safe, SAA is ahead (45 vs 17). | With little data it often finds no plan; with more data its premium shrinks (+3% at 1,000 days). |
| 5 | **Honest statement:** against a conservative SAA (the literature's fix), the TPM has no statistical edge on Garver where SAA solves. | ε 0.10, 8 vs 5 (p = 0.58); ε 0.01 conservative SAA is safer, 44 vs 12, at about 10% cost premium vs the TPM's 30% (fig. 2). | It uses twice the data (training + validation sample). From 500 days its solves stop at the 1-hour limit like plain SAA's (no plan in 40-60% of trials at 1,000 days). |
| 6 | **At scale the TPM keeps its accuracy with a failure-weighted loss.** On RTS-24 its decisions are mostly safe at almost no cost premium, where SAA can no longer be solved. | ε 0.05 / 0.10: 87–93% of TPM decisions truly safe from 500 days, median premium 0% (joint MLE only: 50–90%) (fig. 6). | ε 0.01: the TPM mostly declines (its error, 0.014, exceeds the margin to certify a plan near 1%). At 100–200 days conservative SAA is safer at ε 0.10 (90–100% vs 50–70%), while it still solves. |

**So the paper's argument on Garver rests on claims 1 and 3 (computation and representation); claim 2 is real but
case- and ε-specific, and claim 5 must be stated.** RTS-24 carries claims 1 and 6 to a larger network.

## 5. What changed since the Garver meeting, and why

| Amendment | Why | Effect on the numbers |
|---|---|---|
| **Case A SAA is a MILP** with the battery controller in its constraints (not enumeration) | A fair SAA optimizes over the scenarios; enumeration is not available beyond toy sizes | SAA is exact (462 of 462 optimal solves match enumeration) and its solve time grows with K |
| **Group no-good cuts** (follow-up ICLR paper) in the TPM MILP, solved with presolve off | Make larger models solvable; presolve made Gurobi miss the optimum in 6 of about 1,200 solves | TPM median 1.6 s (Case A), 2.6–7 s (Case B); C = 512 solvable (18 s); every decision matches enumeration |
| **Tie-breaks** among equal-cost plans: TPM by its lowest risk, SAA by fewest sampled failure days then shed | Garver has many equal-cost plans; both solvers picked among them arbitrarily | Case B ε 0.05 paired count 25 vs 9 → 12 vs 10 (SAA had been picking unsafe tied plans); under AC, ε 0.07–0.10 shares rose to 81–100% for both TPMs |
| **SAA evened out** where it solves: Case A 1,000 days to 30 trials, all ε at 2,000; Case B all ε at 200 | Comparisons with unequal coverage | Case A ε 0.10: 13 vs 8 → 13 vs 13; ε 0.01: 23 vs 23 → 37 vs 25 |
| **SAA completed** (26 Oct): Case B plain SAA at all ε for 500 and 1,000 days, conservative SAA from 10 to 1,000 days (5 trials from 200) | No figure with missing SAA points | Case B ε 0.10 paired 13 vs 1 → 17 vs 1; against conservative SAA 8 vs 5 (ε 0.10) and 12 vs 44 (ε 0.01) |
| **Canonical G1-AC campaign**: AC labels for all 96 plans on 1,000 days, 31 trials per size, ε 0.01–0.10 | Test whether AC non-linearities can be hidden in the TPM | Claim 3 |
| **AC truth extended**: 31 ambiguous plans to 1,000 days; 02100 and 30100 to all 6,938 days | Some verdicts were within the truth's noise | 02100's AC risk 6.1% → 5.8%: the AC window is ε 0.03–0.05 (not 0.06) |
| **Reviewer-style checks A–F** | Pre-empt the obvious objections | Section 9 |
| **Exact-risk check in the TPM MILP** (27 Oct, all cases) | The MILP's piecewise-linear risk errs both ways, so it enforced "risk ≤ ε + up to 0.01" (section 6.1) | Case A, Garver, G1-AC: verdicts within ±3 points (Case A ε 0.05 paired 44 vs 2 → 46 vs 3; Garver ε 0.05 12 vs 10 → 13 vs 10); RTS-24 (w = 0): ε 0.10 safe at 1,000 days 37% → 50% |
| **RTS-24 trains with joint NLL + 10 × conditional NLL of failure** | Joint MLE alone stalls at an error of 0.021 there; data, capacity and structure ruled out (section 6.2) | RTS-24 error 0.020 → 0.014 at 1,000 days; ε 0.10 safe 50% → 93% |
| **Discriminative baselines and a stress-query (shift) test** (27 Oct) | Reviewers asked for a discriminative surrogate; the shift test checks the TPM's generative advantage | Section 7: classifiers match or beat the TPM (full and sparse labels); conditioning works but is less accurate than per-query classifiers |
| **The same loss probed on Case A and Garver** (not adopted) | Is it a general improvement? | Error −15 to −50% and much cheaper safe decisions, but no safer near ε (it removes the accidental caution of joint MLE); a sensitivity check for the appendix |

## 6. Two corrections (27 October)

### 6.1 The MILP now enforces ε exactly (all cases)

- **What was wrong.** The TPM's risk is a ratio of two mixtures; sp-tpm encodes it in the MILP with piecewise-linear
  exp/log curves (9 points). That approximation errs both ways, up to about ±17% of the risk. The MILP enforced
  "approximate risk ≤ ε", so it accepted plans whose model risk was up to 0.01 above ε, cheaper and riskier than the
  model's own choice, and rejected some plans below ε. Using an approximation was expected; that its error silently
  moves ε was not checked.
- **Where it mattered.** Where many plans sit near ε: Case A (101 of 419 decisions above ε under the model), RTS-24
  (128 of 446); rarely on Garver (6 of 529).
- **Fix.** The approximation is attached at ε · e^0.25 (above its largest over-estimate, so no plan the model accepts is
  cut off), and every plan the MILP finds is checked against the model's exact risk; if it exceeds ε, a lazy cut removes
  it and every neighbouring plan above ε. The MILP now returns the model's own decision (equal to enumeration on all
  cases); solves take a little longer (Garver 2–25 s, RTS-24 about 30 s median).
- **Effect.** All canonical TPM MILPs were re-solved. Case A, Garver and G1-AC verdicts move by at most 3 points and
  every claim stands; on RTS-24 the safe share rises clearly (w = 0, ε 0.10 at 500 days: 47% → 70%).

### 6.2 Why RTS-24 trains with a failure-weighted loss, and Case A and Garver do not

- **Density.** Garver's 96 plans sit in a few separated risk levels: an error of 0.02 rarely changes the cheapest safe
  plan. RTS-24 has 1,536 plans, 123–276 of them within ±0.01 of each ε: the same error picks a wrong neighbour.
- **Diagnosis.** With joint MLE (the loss of Case A and Garver) the RTS-24 error stalled at 0.021 (1,000-day trials):

  | Change | Error vs truth |
  |---|---|
  | none (C = 128, joint MLE) | 0.021 |
  | more data (500 → 1,000 days) | flat |
  | C = 256 / 512 | 0.019 / 0.018 (MILP up to 10 min) |
  | LearnSPN structures | 0.039 (they ignore the plan) |
  | **joint NLL + w × conditional NLL**, w = 1 / 10 / 100 | 0.019 / **0.013** / 0.010 |

  Every joint-MLE model was most accurate around update 150 and then drifted: the likelihood is dominated by the
  12 weather and load columns, and the failure label is a small part of it.
- **The loss.** Joint NLL + w × (NLL of failure given the plan), now in sp-tpm (`categorical_mixture_step`). The joint
  term stays whole, so the model stays generative: its joint NLL on validation days is not worse (33.89 at w = 0,
  33.44 at w = 10). w = 10 makes the failure term about a tenth of the loss; w = 100 (about half) is the boundary with a
  classifier and was not adopted. Literature: hybrid generative/discriminative training (Bouchard & Triggs 2004;
  Peharz et al. 2019 for RAT-SPNs).
- **Why not on Case A and Garver.** A probe (10 trials, 3 sizes each) with w = 10: the error falls by 15–50% and the
  safe decisions become much cheaper (Case A ε 0.01 premium 26% → 9%, Garver ε 0.05 19% → 0%), but they are not safer
  near ε. With joint MLE the model over-estimated risk, and that acted as a hidden safety margin; the weighted loss
  removes it. Where plans are sparse that margin cost little, so the canonical campaigns keep joint MLE and the probe
  goes in the appendix. An accurate model with an explicit, tunable margin is the natural follow-up (not done).

## 7. Discriminative baselines and stress queries (27 October; `notebooks/surrogate_baselines.ipynb`)

Reviewers asked for a discriminative-surrogate baseline. Two probes, on the campaigns' own training days, decisions =
cheapest plan with predicted risk ≤ ε (what an exact MILP returns), scored against the frozen truth.

**7.1 Classifier probe.** Plan-only models of P(failure | plan), trained on the TPM's labels (10 trials, 3 sizes per
case): counting (per-plan failure rate; choosing by it is SAA by enumeration), logistic with pairwise interactions
(exact MILP: one linear constraint), and a 2 × 32 ReLU network (exact MILP: 64 big-M binaries).

| Risk error vs truth (median) | Counting | Logistic | ReLU net | TPM |
|---|---|---|---|---|
| Case A, 2,000 days | 0.004 | 0.009 | 0.005 | 0.011 |
| Garver, 500 days | 0.008 | 0.016 | 0.007 | 0.023 |
| RTS-24, 1,000 days (TPM w = 10) | 0.012 | 0.016 | 0.015 | 0.015 |

Decisions follow the accuracy: the TPM is safer only where its caution helps (Case A ε 0.05 with 100 days: 90% vs
40-60%); at ε 0.01 the classifiers decide and are safe more often (ReLU 60-70% vs TPM 0-80%), at lower cost.
**Why:** every plan is simulated on every day, so each plan's failure rate is observed directly; the TPM spends most
of its likelihood on weather and load, which the decision does not need.

**7.2 Shift test: planning for stress days.** P(failure | plan, day in S) ≤ ε for S = high demand (top quartile),
low wind (bottom quartile), or both; ε 0.05 and 0.10; Garver K 100 / 500, RTS-24 K 100 / 1,000. The TPM answers by
conditioning one fit (each component's weight times its P(S); same MILP, about 20-40 s); a plan-only classifier must
be retrained on the S days (about K/4), or take the day's weather as input and be averaged over the S days (its MILP
would need one copy per day, like SAA). The TPM's P(S) matches the share of S days in its training data.

| Risk error vs the stress truth (median, trials 1-4) | TPM, ignoring S | TPM conditioned | Classifiers on S days | Classifier with weather inputs |
|---|---|---|---|---|
| Garver, demand, 500 days | 0.254 | 0.076 | 0.012-0.021 | 0.012 |
| Garver, both, 500 days | 0.301 | 0.082 | 0.029-0.033 | 0.029 |
| RTS-24, demand, 1,000 days | 0.269 | 0.071 | 0.032-0.048 | 0.036 |
| RTS-24, both, 1,000 days | 0.361 | 0.090 | 0.046-0.059 | 0.053 |

Low wind (a mild shift): conditioning does not help (0.03-0.07, as when ignoring S). Decisions: on Garver the
conditioned TPM is about as safe as the classifiers under high demand (75-88%); on RTS-24 it falls behind under low
wind and both, and its safe decisions overpay (median +61% vs 0%).
**Why:** within a mixture component failure and weather are independent, so the TPM's failure–weather dependence
lives only in which components a day belongs to, and joint MLE does not make it precise.

**7.3 Fix probe.** Training the failure term on the plan *and* the day's weather/load (joint NLL + 10 × NLL(failure |
plan, day); Garver, 5 trials) explains failures much better (conditional NLL 0.12 vs 0.25-0.30) but does not improve
the conditioned error (differences −0.01 to +0.04).

**7.4 Sparse labels.** Every campaign labels every plan on every day, the best case for a plan-only classifier. Labels
were subsampled from the same pools (no new simulation; truth known for every plan; 5 trials), with sparse validation
for every model, in two regimes: *random* (each day labels m random plans) and *subset* (a fixed candidate list labelled
on every day; the rest never simulated). RTS-24 (DC, 1,536 plans, TPM w = 10): m 1 / 8 / 64, lists of 5% / 20%,
K 200-2,000. Garver under AC (96 plans, AC labels): m 1 / 4 / 16 / 96, lists of 10 / 30 plans, K 100-1,000.

| Share truly safe, ε 0.05 / 0.10 (all cells) | Counting (simulated plans only) | Logistic | ReLU net | TPM |
|---|---|---|---|---|
| Garver-AC, random | 32% / 70% | 57% / 77% | 42% / 70% | 55% / 72% |
| Garver-AC, candidate list | 87% / 77% (premium +28-38%) | 33% / 23% | 33% / 27% | 47% / 37% |
| RTS-24, random | 0% / 0% | 49% / 44% | 33% / 38% | 36% / 29% |
| RTS-24, candidate list | 53% / 87% | 37% / 47% | 60% / 77% | 47% / 43% |

The classifiers predict unseen plans as well as or better than the TPM in almost every cell (RTS-24, 5% list:
0.02-0.04 vs 0.11-0.18). The TPM's one win, Garver-AC with a candidate list, comes from caution: the classifiers'
chosen plans are under-rated by 0.09-0.35 (the optimizer's curse), the TPM's much less. Choosing only among simulated
plans is safer than any model there. **With sparse labels the safest policy for any surrogate is to restrict the
optimizer to simulated plans; extrapolation is where learned models get exploited.**

**What this means.** A plan-only classifier is a valid, exactly embeddable baseline that matches or beats the TPM
here, with full or sparse labels; the TPM's ability to answer conditional queries from one fit is real but not an accuracy advantage. Claims 1
(fixed-size MILP vs SAA) and 3 (learning from any simulator's labels) hold for embedded surrogates in general.

## 8. Results

**Fig. 1 — Case A: share of decisions that truly meet ε.** TPM safer with scarce data at ε 0.05; ε 0.10 is a tie
(the flattest boundary); ε 0.01 the TPM declines with scarce data and is safer from 500 days. *Reading the bands:*
they are Wilson 95% intervals of a share of trials, which are asymmetric near 0% and 100% (a share cannot leave
[0, 1]): 27 of 30 gives 74–97%. Hollow markers have only 5 trials (SAA at 2,000 days), so their bands are wide (5 of 5
gives 57–100%); the SAA rise at 2,000 days is not significant.

![Case A safety](case_a_safety.png)

**Fig. 1b — Case A: what each decision was.** The same decisions split by outcome: safe at the optimum's cost, safe
but overpaid, indistinguishable from ε (the truth's interval contains ε), unsafe, or no decision. When the TPM is
safe it mostly overpays; SAA reaches the optimum's cost more often from 500 days. At ε 0.10 most TPM misses are truly
unsafe; only about a quarter are the near-tie 10+70 (P 0.1012 ± 0.002).

![Case A outcomes](case_a_outcomes.png)

**Fig. 2 — Case B (DC): the same, with conservative SAA.** The TPM is safer than plain SAA at ε 0.10 with little
data; conservative SAA closes that gap and is safer at ε 0.01. **The SAA drop in the shaded region is computational,
not statistical:** from 500 days every SAA solve stops at the 1-hour limit (at 200 days, 4 of 15) and returns either
no plan (counted as not safe) or the incumbent it had, often an expensive or an unsafe one. More data makes SAA's MILP
larger, not its answer worse; with unlimited time it would keep improving. The TPM's MILP does not grow, so it stays
at 100%. Hollow markers: 5 trials.

![Case B safety](case_b_safety.png)

**Fig. 3 — Solve time vs data.** The SAA MILP grows with the number of scenario days until the 1-hour limit; the TPM
MILP's size is fixed (solid: the canonical solves with group cuts and the exact-risk check; dotted: the original
solves without either). Same limits everywhere: SAA 1 hour on 9 threads, TPM 10 minutes on 3 threads. In Case A, SAA
reaches about 37 min at 2,000 days; on Garver it hits the limit from 500 days, on RTS-24 from 100 days, while the TPM
stays at about 5 s (Case A), 20 s (Garver) and 30 s (RTS-24).

![Solve time](solve_time.png)

**Fig. 4 — Where AC changes the answer.** Lowest risk reachable within each budget, under DC and AC. The DC optimum
(02100, cost 80) fails on 2.5% of days under DC and 5.8% under AC: for ε in between, DC says "80 is enough", AC says
"you need 110".

![AC frontier](ac_frontier.png)

**Fig. 5 — Decisions scored under AC, by outcome.** In the shaded window (ε 0.03–0.05) the TPM trained on DC labels
chooses 02100 more confidently with more data and turns red; the TPM trained on AC labels stays safe, mostly at the AC
optimum's cost. SAA can only plan with DC physics (bottom row, at its three ε): at ε 0.05 it is unsafe like TPM-DC at
100 days, and at 500 days it mostly returns no plan. At ε 0.06 the DC-planned "safe" decisions are really grey:
02100's 5.8% cannot be told apart from 6%.

*Why DC planning looks as good as or better than AC outside the window:* there, AC does not change the answer: the
cheapest plan that meets ε under DC also meets it under AC, so a DC model is right by luck of the instance and has
less to learn (its risks are lower and further from ε). TPM-AC learns the harder AC risks from the same data, so it is
more often unsure and overpays (amber). AC modelling earns its place only where it changes the answer, which is the
window; outside it the comparison says only that both models agree.

![AC outcomes](ac_outcomes.png)

**Fig. 6 — RTS-24: share of decisions that truly meet ε.** TPM with the failure-weighted loss (solid) and with joint
MLE only (dotted), plain and conservative SAA (hollow: 10 trials up to 100 days, 5 beyond). From 500 days every SAA
solve stops at the 1-hour limit without a plan.
Shaded: the median SAA solve is at the 1-hour limit. At ε 0.05 and 0.10 the TPM reaches 87–93% from 500 days at no
median premium; at ε 0.01 it mostly declines.

![RTS-24 safety](rts24_safety.png)

**Why ε 0.06 is a near-tie, not a failure.** Two things meet there, neither from the methods:
- **a cheap plan sits right at that ε:** Garver's plans come in discrete cost levels, and the cheapest one that could
  meet ε 0.06 is 02100, with AC risk about 5.8%, 0.2 points below ε. Any reasonable method picks it, and its verdict
  hinges on those 0.2 points;
- **the truth cannot be known more precisely:** it is estimated over all 6,938 historical weather days, which gives
  5.25-6.35% at 5.8%; the interval contains 6%, and more simulation on the same days cannot shrink it (more load draws
  per day would help only a little, since weather drives the variation).

In the paper: report ε values whose optimum sits within the truth's interval as ties (decision correct up to the
truth's precision), as for Case A's 10+70 at ε 0.10 (P 0.1012), or leave them out of the ε sweep.

## 9. Robustness (`notebooks/case_b_robustness.ipynb`)

| Check | Result |
|---|---|
| A. Truth without the decision's own training days (training and truth share weather days) | Verdicts unchanged: 0 of 916 DC and 2 of 3,233 AC (near-ties at ε 0.01, safe ↔ indistinguishable); exact-risk decisions |
| B. Three-way verdicts (safe / indistinguishable / unsafe) | DC almost never ambiguous (2 of 905); under AC 8% are, and they sit on 02100 at ε 0.06 (5.8% vs 6%, a near-tie no simulation can resolve) and plans near 1% at ε 0.01 |
| C. Paired McNemar tests | Real: Case A ε 0.05 and Case B ε 0.10 (TPM), Case B ε 0.01 (SAA). The rest are statistically comparable |
| D. Failure threshold τ = 0.5% and 2% | Same pattern at every τ (exact-risk decisions; TPM shares within ±3 points of before); optimal costs unchanged |
| E. Trial overlap | Trials share training days at large K, so intervals there are somewhat narrow (one sentence in the paper) |
| F. Conservative SAA (Luedtke & Ahmed 2008; α chosen as in Pagnoncelli, Ahmed & Shapiro 2009) | Claim 5 |

## 10. Plan

0. **Positioning (to decide, section 7):** (a) the TPM as one tractable probabilistic surrogate, with the classifier
   baseline reported and the claims framed for embedded surrogates (computation vs SAA, physics from labels); or (b)
   find a setting where joint modelling is essential (e.g. sampled plans, many queries), with the 10 Nov deadline.
1. **Garver (G1) is frozen** with the results above (exact-risk MILP); the paper's Case B section uses figs. 2–5 and
   states claim 5.
2. **RTS-24:** SAA completes (about 1 day); then fig. 6, the solve-time figure and `case_b_rts24.ipynb` are final.
   To discuss: ε 0.01 on RTS-24 as a stated limit (recommended) vs w = 100 or an explicit margin.
3. **Method section:** the exact-risk check (all cases) and the failure-weighted loss (RTS-24, with the Case A /
   Garver probe as sensitivity).
4. **Still open from the plan:** shifted-distribution test, discriminative-surrogate baseline (run or argue), theory,
   and the paper text (claims as in section 1).
