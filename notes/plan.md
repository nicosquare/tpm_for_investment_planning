# Plan: TPWRS revision of "Tractable Probabilistic Models for Investment Planning"

Working plan for this repo, revised 13 Oct 2026 after the first discussion.
The revision tracker (Google Doc "TPWRS Revision Plan") stays the source of
truth for reviewer comments, owners and status; this note records the
experimental design and the order of work.

## Context

- Paper: arXiv 2511.13888, IEEE Transactions on Power Systems, major revision.
  Decision 2 Oct 2026; revision due about 1 Dec 2026 (confirm in the portal).
- Editor's three demands: novelty vs Ref. [40]; a much larger case study with
  network constraints; quantified approximation errors and the relation
  between training-data size and decision quality.
- Library: Open Energy Lab (OEL). Its `planning` package already covers
  discrete solar-storage studies end to end: configuration grids, adequacy
  events, sharded study datasets, TPM fitting, MILP assembly/solve and
  verified solutions (`open_energy_lab/planning/workflow.py`). The `sp-tpm`
  package (import `tpm`) provides fitting, native queries and exact MILP
  encodings of sum nodes (max via two-sided big-M with one-hot choice; PWL via
  DCC equalities), so circuit outputs carry no slack.
- Methodology to reuse: `tpm_for_sp`, especially
  `notes/2026-09-19-saa-tpm-experimental-hypotheses.md` (fairness comparisons,
  information accounting, per-size measurements, claim boundaries).
- Legacy code (`open-energy-lab/legacy/old_tpm`) is reference only.

## Decisions taken

- **No exact replication.** We rebuild a cleaner experiment on OEL/sp-tpm; the
  legacy code only provides instance parameters (weather site, costs, design
  grid, event definition) and lessons.
- **GEP10/GEP50 become SAA.** In the legacy harness they were random subsets of
  10/50 of the 150 configurations (`cost_analysis.find_cheapest_valid_config`),
  not scenario constraints. They are replaced by SAA chance-constrained
  baselines with K scenarios; K = 10 and 50 are points on an SAA curve.
- **Case A SAA = counting on the same simulator.** For each configuration,
  simulate K uncertainty scenarios with the same rule-based controller used
  for TPM labels; keep configurations with at most floor(eps K) violations;
  pick the cheapest. At eps = 0.05, K = 10 allows zero violations (scenario-
  robust), which shows the robust-to-chance-constrained transition as K grows.
- **Two cases with two roles.** Case A (solar-storage, enumerable) carries the
  statistical argument: data efficiency, approximation error, decision
  quality. Case B (network TNEP) carries the computational argument: formulation
  growth with K vs fixed TPM architecture. Its first instance (G1, 96
  configurations) is still enumerable, for exact truth; G2/G3 are not.
- **Evidence before figures.** The old figures are not reproduced. Each case
  first produces a per-run evidence table; figures are designed in a
  dedicated session on that data.

## Legacy findings to address in the paper

1. The paper's statistical experiment enumerated the 150 configurations and
   evaluated SPN / SPN-Max / SPN-Piecewise likelihoods; it did not solve MILPs.
   R4-2 (grid search) is therefore literally true for the old study.
2. The legacy denominator was the constant log(1/150) (uniform design).
3. SPN-Max is a lower bound on log-sum-exp, so P-hat(blackout | x) <= P. With
   the constraint written as P(blackout | x) <= eps this is optimistic, which
   likely explains "SPN-Max never feasible" (R1-Q4) and contradicts the
   "conservative bias" sentence. Verify on Case A data.
4. The "ground truth" (45,000 simulations) has non-negligible sampling error
   near eps if it is about 300 runs per configuration (95% half-width about
   0.025 at p = 0.05). Verify the split.

## Theory track (parallel, from week 1)

- Fix the upper/lower bound wording around Eqs. (18)-(20).
- Denominator: p_X(x) is known by construction (we choose the design
  distribution), so the numerator alone would suffice. Note: Case A as built
  fits the joint and encodes both the fitted numerator and denominator
  (`case_a/model.py` `conditional_risk`, `case_a/milp.py` log-ratio); a
  known-denominator variant is an ablation, not implemented. Write the
  constraint on the event where an under-estimate is safe,
  P(no event | x) >= 1 - eps.
- General two-circuit case: certified margin. SPN-Max error is at most
  log(number of induced trees) (bottom-up count); PWL error from segment
  bounds (exp interpolation over-estimates, log interpolation under-estimates).
  Report the margin and its cost in conservatism.
- Log-space linearization of the ratio constraint (R4-1), end-to-end error
  bound, tone down "exact" (D5), novelty vs [40] table (Theme A).

## Case A: solar-storage on OEL

- **Instance:** legacy parameters as starting point (Abu Dhabi weather,
  120-minute steps, battery/PV unit costs, 150-configuration grid, blackout
  event). One scenario = the legacy episode definition (confirm during setup).
  Fully specify the instance in the paper (R3-2, R4-5: data sources, time
  resolution, tau).
- **Truth:** independent Monte Carlo per configuration, frozen before any fit,
  with extra samples for configurations whose estimate is near eps; report the
  reference's own confidence intervals. Rename it "reference" (D4).
- **Methods:**
  - TPM native SPN (enumeration, exact given the model);
  - TPM SPN-Max and SPN-PWL MILPs (several PWL resolutions; with and without
    certified margin);
  - SAA counting at K in {10, 50, 100, 250, 500, 1000, ...};
  - discriminative surrogate (logistic regression and/or small ReLU network,
    embedded in the MILP) for R2-3.
- **Sweeps:** TPM training size N (nested, replicated datasets), SAA K, and
  eps in a small set (e.g. 0.01, 0.05, 0.10).
- **Per-run record** (following `tpm_for_sp`): statistical (native error vs
  reference, error near eps, false-safe / false-infeasible), compilation
  (native-to-encoded error, variables/binaries/constraints), decision (true
  feasibility, cost, regret, optimum recovery), computational (data
  generation, fitting incl. hyperparameter search, compilation, solve time,
  gap). Keep uncertainty draws, labelled rows and simulator calls as separate
  counts; never equate N and K as equal information.

## Case B: network TNEP

The instance, its calibration and the reasons for each choice are in
`notes/case_b_instance.md`. In short:

- **Problem:** cheapest set of transmission circuits on Garver's 6-bus system
  (Romero 2002 data) such that P(failure day | circuits) <= eps, where a
  failure day sheds more than 1% of its demand (as Case A). Investment cost only.
- **Instance (G1, calibrated 16 Oct):** stylised north-south case after
  Germany. Bus 6 is a north hub with 300 MW firm + 400 MW wind; 8 candidate
  circuits on 5 corridors, counted per corridor (96 configurations). One
  scenario is one real weather day at Husum 2005-2023 (PVGIS hourly ERA5),
  which sets wind and per-bus demand (buildings + heating + industry).
  eps 0.10 / 0.05 / 0.01 (as Case A) give optimal plans of cost 80 / 80 / 110.
- **Tools:** PyPSA (DC dispatch with load shedding), `sp-tpm` (TPM and MILP),
  SAA-CC in Pyomo; code in `src/tpm_for_investment_planning/case_b/`.
- **Steps:** G1 exact study (96 configurations, full reference); G2 larger
  Garver candidate sets (12, 15+ circuits) for the scaling argument; G3 IEEE
  RTS-24 if time allows (reviewer 4).
- **Reference paper:** Marecek, Mevissen, Villumsen, PSCC 2016 (arXiv
  1603.04375): deterministic AC TNEP; DC, PWL and AC models pick different
  lines, and exact AC methods scale badly. It leaves the stochastic extension
  open; we take the chance-constrained direction.
- **Physics staging:** DC labels first; decide on AC after stage 1. The TPM
  only consumes labels, so an AC simulator (pandapower, PowerModels or Pyomo
  + Ipopt) would leave the MILP unchanged, while SAA-CC over AC becomes a
  K-fold MINLP. AC needs extra data (R, Q loads, voltage and Q limits) and
  gives local solutions.
- **Headline figure idea:** solve time vs K for SAA-CC against the fixed TPM
  MILP, with true violation probability for both.
- **Main risk:** whether the TPM learns P(failure day | n) from sampled days;
  probe step 4.

## Phases

| Weeks (from 13 Oct) | Work | Answers |
|---|---|---|
| 1 | Repo setup; theory track starts; Case A instance spec and truth campaign launched | D3, D4, D5 |
| 1-2 | Case A methods and sweeps; per-run evidence table | E3, R2-4, R2-8, R3-4, R4-3, R1-Q4 |
| 2 | Case B probe on Garver G1: network, speed, calibration (done 16 Oct); crude TPM fit | De-risk D1 |
| 3 | Figure session on Case A evidence; G1 Garver 8-candidate exact study | R1-Q4, R4-4, R2-6 |
| 3-5 | G2 full Garver + SAA-CC formulation; dimensionality study; G3 if time | E2, R2-9, R3-3, R4-2, R1-Q2, R2-5 |
| 6-7 | Manuscript, response letter, buffer | All |

Request an extension right after the week-2 probe if Case B looks at risk.

## Experiment plan after the reviewer audit (20 Oct 2026)

Audit of the tracker comments against the campaigns. **Evidence already exists** (it needs writing up, not runs) for:
- E3 and R2-8: data size vs decision quality, both cases;
- R4-3: SAA, both cases;
- R4-4 and R1-Q4: out-of-sample feasibility, cost and violation;
- R2-7: the reference with Wilson intervals;
- R4-5: simulator details, tau and the piecewise-linear error;
- R1-Q2: MILP size independent of data with a fixed structure.

Remaining experiments, in order. Each produces a results notebook in `notebooks/`.

| # | Experiment | Answers | Effort | Depends on |
|---|---|---|---|---|
| 1 | Approximation-error study on existing fits: (a) model risk vs MILP piecewise-linear risk against the distance to eps; (b) number of curve points (3 / 5 / 9 / 17) vs MILP size, solve time and decision; (c) SPN-Max (max approximation) as the comparison encoding | E3, R2-4, R3-4, R1-Q3 | ~1 day code; no new fits | - |
| 2 | Total-effort table: simulation + fit + MILP (TPM) vs build + solve (SAA), per data size, both cases | R2-5 | hours; timings already recorded | - |
| 3 | G2: Garver with a non-enumerable candidate set. Training samples random plans per day (known p(plan)); the truth for returned plans comes from simulating them on the reference days. Dimensionality sweep 5 -> 8 -> 11 -> 15 corridors (enumeration and SAA vs TPM MILP) | E2, R2-6, R2-9, R3-3, R4-2 | 3-5 days incl. simulations | G2 scope (decision) |
| 4 | Strengthened SAA: start solution + per-day big-M on G1 at 100-500 days, then in G2 | R4-3, R3-2 | 1-2 days code, ~1 day solves | before G2's SAA runs |
| 5 | Shifted-distribution test: score existing decisions against a reference simulated under shifted inputs | R1-Q4 | ~0.5 day code + background simulation | which shift (decision) |
| 6 | Discriminative-surrogate baseline (e.g. logistic regression or small ReLU NN for P(failure \| plan) in the same MILP) | R2-3 (D2e) | ~2 days | run or argue in text (decision) |

**Status (20 Oct):**
- **Experiments 1 and 2 done** (PR #26): `notebooks/approximation_and_effort.ipynb`, data in `data/experiments/encoding/`.
  - The notebook also validates the propagated error bound of the follow-up ICLR paper: it holds at every design but
    is loose (uniform: x32 on the risk at 9 points; design-specific: 25-40x above the observed error).
  - SPN-Max overestimates risk, which explains the submitted paper's infeasible runs.

**Status (21 Oct):**
- **Case A SAA is a MILP** (controller in the constraints), and the canonical Case A campaign is 6-hour TPM (C = 128)
  vs SAA MILP (PR #28).
- **The C = 128 error floor is capacity:** C = 512 lowers it. sp-tpm's group no-good cuts make the TPM MILP 25-50x
  faster and C = 512 solvable; a C = 512 sensitivity run at 2,000 days is in progress (`notes/case_a_instance.md`).
- **G1-AC stage added** (AC power flow): it scores the DC campaign's plans under AC; plan evaluation running
  (`notes/case_b_instance.md`).
- **Runs and incidents:** `notes/runs.md`.

**Order:**
1. 1 and 2 now, while the G2 design is written for approval; start 5's simulation in the background.
2. Then 3 and 4 together, so that G2's SAA uses the strengthened version.
3. 6 only if decided.

**Target:** all experiments by 10 Nov (tracker timeline).

**Pending decisions:**
- G2 scope: candidate-set size, and RTS-24 as a stretch goal or not;
- the shift for 5: load growth, another weather period, or both;
- whether to run 6.

**Not experiments, revisited later:** theory (R4-1, E3 bounds, D3 denominator soundness), novelty text and the
flowchart (E1, R2-1/2, R3-1), and reconciling the claims in tracker section 4 (DRO, "conservative bias", objective).

## Garver consolidation checks (24 Oct 2026)

A reviewer-style pass over the Case B (Garver G1) campaigns, DC and AC, before moving to G2. No larger systems.

| # | Check | What it does | Scope and cost | Status |
|---|---|---|---|---|
| A | Out-of-sample truth | Re-score every decision with its own training and validation weather days removed from the reference (14% of the AC reference days are AC training days; load draws already differ). No new simulation: truth is stored per plan and day | DC campaign and G1-AC; analysis only | done: 0 of 905 DC and 1 of 3,223 AC verdicts change |
| B | Three-way verdicts | Safe / indistinguishable from ε / unsafe, from the truth's Wilson interval against ε | both notebooks; analysis only | done: 8% of AC verdicts are ambiguous, on 02100 (5.78% on all 6,938 days) at eps 0.06 and plans near 1% at eps 0.01 |
| C | Paired tests | McNemar (exact binomial on discordant pairs) for every paired TPM-vs-SAA count | Case A and Case B notebooks | done: real differences are Case A eps 0.05 and Case B eps 0.10 (TPM), Case B eps 0.01 (SAA) |
| D | Failure-threshold sensitivity | τ = 0.5% and 2% (canonical 1%) in DC: reference, labels, TPM fits and SAA re-solved | trials 0-9; TPM 10-1,000 days, SAA 10-100 days (SAA beyond is too slow); GPU fits + about 10 h of SAA | done: same pattern at every tau |
| E | Trial overlap | One sentence: trials share training days at large K, so their outcomes correlate and the Wilson intervals are somewhat narrow | text only | done (notebook section E) |
| F | Conservative SAA | Luedtke & Ahmed (2008): SAA at a sample risk level α < ε; α chosen per Pagnoncelli, Ahmed & Shapiro (2009) by validating candidates on an independent sample (the validation pool), keeping the cheapest that passes | α in {ε/4, ε/2, ε}; 10-100 days, 30 trials; about 9 h on two queues | done: 90 new solves; against it the TPM's Garver edge up to 100 days disappears (eps 0.10: 6 vs 5; eps 0.01: 9 vs 44) |

Not pursued: plan-coverage reframing (the G1 claim is a faithful, tractable representation of the chance
constraint; scalability is G2's). The observed failure rate per plan may be reported as a reference, not a competitor.
Item F is the statistical strengthening; experiment 4 above (start solution, big-M) is the computational one.

**Outcome (25 Oct):** `notebooks/case_b_robustness.ipynb`. The Garver results survive A, B and D. Against conservative
SAA (F) the TPM has no statistical edge where SAA can be solved, so on Garver the TPM's case rests on computation (SAA
stops solving from about 200-500 days) and representation (G1-AC: TPM-AC wins exactly where AC changes the answer,
now eps 0.03-0.05 with 02100's AC risk at 5.8% on all 6,938 days). G2 should use conservative SAA as the SAA baseline.

## Setup

- uv project, Python 3.12, package `tpm_for_investment_planning` under `src/`.
- OEL is the `oel/` git submodule, installed editable (`open-energy-lab` and
  `sp-tpm = { path = "oel/packages/sp-tpm" }`); we import it directly.
  Extending OEL: change it inside `oel/` on an OEL branch, open an OEL PR,
  then bump the submodule pointer here. Optional Gurobi as a group.
- Conventions: one branch and small PR per step; tests offline and
  fixture-backed; long runs detached; truth frozen before fits; every result
  saved with its config, seed, source revision and OEL revision. Every experiment's results are shown in a
  notebook in `notebooks/` that reads the frozen outputs and reruns nothing.
- General pieces go straight into OEL (grid import cap, SAA baselines). The
  Case B network model uses PyPSA in this repo (see Case B). This repo keeps what is paper-specific:
  instance configs, campaigns, analysis and figures.

## Open items

- Confirm the legacy episode definition and the 45,000-simulation split.
- Experiments: see "Experiment plan after the reviewer audit" above; Case B details in `notes/case_b_instance.md`.
- D6 extension; D7 owners.
