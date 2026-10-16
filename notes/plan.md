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
  quality. Case B (network TNEP, not enumerable) carries the computational
  argument: formulation growth with K vs fixed TPM architecture.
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

Discussion notes from 15-16 Oct 2026; remaining open points are under Open items.

- **Tooling:** OEL's `planning` package is not built for networks. Use PyPSA
  for the network model and the operational dispatch, `sp-tpm` for the TPM
  fit and MILP encodings, and this repo (`case_b/`) for the glue. PyPSA has
  only continuous expansion and no AC-OPF, so SAA-CC is written in Pyomo next
  to the `sp-tpm` MILP (same solver and hardware). Move pieces to OEL only if
  they turn out to be general.
- **Reference paper:** Marecek, Mevissen, Villumsen, "MINLP in Transmission
  Expansion Planning", PSCC 2016 (arXiv 1603.04375). Deterministic AC TNEP at
  a single load; its Garver6y instance (3 double circuits 2-6, 3-6, 4-6;
  8 configurations) shows DC, PWL and AC models choosing different lines,
  and exact methods scaling badly (lift-and-branch-and-bound: 15 subproblems
  in 59,873 s on 6 buses). It notes the stochastic extension as future work;
  we take the chance-constrained direction. Its nominal DC costs (Table III)
  are a sanity fixture, though its data are a modified Garver.
- **Garver data source:** Romero, Monticelli, Garcia, Haffner, IEE Proc.
  GTD 149(1), 2002, Tables 1-2 (from Garver, IEEE Trans. PAS 89(7), 1970).
  Published variants differ (ratings, generator limits, even 670 MW demand),
  so we pin Romero's table in a case file and state it fully in the paper.
  - Load (MW): bus 1 80, bus 2 240, bus 3 40, bus 4 160, bus 5 240, bus 6 0;
    760 total. 100 MVA base.
  - Generators at buses 1, 3, 6: maximum 150 / 360 / 600 MW; fixed
    no-redispatch levels 50 / 165 / 545 MW (sum 760).
  - Existing lines 1-2, 1-4, 1-5, 2-3, 2-4, 3-5; bus 6 starts isolated.
    Candidates used below: 2-6 and 4-6 (x 0.30, 100 MW, cost 30), 3-5 (x 0.20,
    100 MW, cost 20), 2-5 (x 0.31, 100 MW, cost 31), 5-6 (x 0.61, 78 MW,
    cost 61). Costs in 10^3 US$.
- **Known optima (Romero Tables 5-6, checked with a DC flow on 15 Oct):**
  - Without redispatch (generation fixed at 50/165/545): cost 200. Bus 6 must
    export 545 MW, so 6 circuits on 2-6/4-6 (180) plus one 20-cost circuit.
    Of the five 200-cost transport-model plans, only 4x 2-6 + 2x 4-6 + 1x 3-5
    is DC-feasible; the others overload 2-6, 4-6 or 3-5 because flows split
    by reactance.
  - With redispatch (generation free in [0, max], which is what our OPF
    does): cost 110. Buses 1 and 3 give at most 510 MW, so bus 6 must export
    at least 250 MW, i.e. 3 circuits. 3x 4-6 + 1x 3-5 is DC-feasible
    (dispatch 150 / 311 / 299 MW) but has about zero margin into bus 2
    (2-3 at 99/100, 2-4 at 100/100, 4-6 at 299/300). Nearby plans fail
    (3x 4-6 alone, 3x 2-6 + 3-5, 2x 4-6 + 2-6 + 3-5). Romero gives only the
    cost; uniqueness of this plan is not checked.
  - Consequence: load uncertainty will break the 110 plan, so the chance
    constraint must buy margin, likely via 2-6 (feeds bus 2 directly).
- **G1, exact study (decided 16 Oct):** our own candidate set, encoded as
  circuit counts per corridor (`sp-tpm` categorical leaves and decision
  links): n(4-6) in 0-3, n(2-6) in 0-2, n(3-5), n(2-5), n(5-6) in 0-1, i.e.
  4 x 3 x 2 x 2 x 2 = 96 distinct networks (binary per circuit would give 256
  vectors but only 96 networks). Small enough for a full Monte Carlo
  reference on every configuration, large enough that the TPM must
  generalise. The 3-candidate Garver6y set becomes a small correctness
  fixture.
- **Scale answer:** G1 alone looks like a second toy case to reviewers. G2
  grows the Garver candidate set (8, 12, 15+ circuits) past the point where
  enumeration and SAA-CC get expensive while the TPM MILP keeps a fixed size.
  **G3 IEEE RTS-24 TNEP** (standard 41-corridor data) answers R4's explicit
  request; there, truth is out-of-sample Monte Carlo on returned decisions.
- **Scenario and uncertainty (decided 16 Oct):** one scenario is one
  weather-driven day, as in Case A (weather is the main source of risk), with
  days sampled over the whole year (eps = fraction of days with an event).
  - Framing: a stylised north-south case after Germany. Bus 6 is the
    "north" generation hub; buses 1-5 are the "south" with the load and the
    conventional plants (150 + 360 MW, short of the 760 MW load on their own).
    The corridors out of bus 6 (2-6, 4-6, 5-6) play the north-south lines.
    Only the shape comes from Germany; sizes stay Garver's (say so in the
    paper).
  - Weather (revised 16 Oct after the probe): real days, not OEL's fitted
    model. PVGIS hourly ERA5 2005-2023 at Husum (54.4858 N, 9.0524 E), 6,938
    complete CET days (`case_b/inputs.py` `weather_days`). OEL's model fitted
    on the Husum TMY lost seasonality and split samples into two wind regimes
    (CF 0.11 vs 0.21); the real days keep the winter wind peak (CF 0.26 Jan vs
    0.11 Aug) and the cold-calm link (winter corr(temperature, CF) = +0.51;
    68% of the coldest winter days are calm). srv-01 cannot reach europa.eu
    over HTTPS, so PVGIS files are downloaded elsewhere into data/weather/.
  - Wind at bus 6, replacing part of its 600 MW thermal (calibrated: 300 MW
    firm + 400 MW wind). With 600 MW thermal alone, wind
    there would only be curtailed; with a firm/wind mix, how much bus 6 can
    export depends on the weather, so the number of circuits matters when wind
    and load are both high. Wind power: 10 m speed to hub height (power law,
    alpha about 1/7) through a generic turbine curve (cut-in about 3, rated
    about 12, cut-out about 25 m/s); a candidate OEL addition.
  - Loads (`case_b/demand.py`, computed directly from each real day): each
    bus aggregates many consumers, so per-consumer noise averages out.
    Buildings = residential (Case A's average-home shape) / commercial
    (weekday 08-18 plateau) mix per bus (commercial share: bus 1 0.5, bus 2
    0.7, bus 3 0, bus 4 0.5, bus 5 0.3) plus electric heating from
    degree-hours below 15 C at 35% of building energy (high-electrification
    future); industry is a flat 40% of total energy; a 3% daily factor per
    bus. Each bus is scaled so the 99th percentile of its daily peaks equals
    Romero's nominal, so the coldest days exceed design (system load: mean
    449 MW, max 925 MW; 5.7% of days peak above 90% of 760 MW; top-5% load
    days are 81% Dec-Feb with mean CF 0.10).
  - Correlated risk: winter cold spells with low wind (Dunkelflaute) raise
    heating load exactly when wind is low; days capture this, snapshots and
    small-K SAA may not.
  - Calibration (probe, 16 Oct; 96 configurations x 500 days x splits
    200/600, 300/400, 400/300; data/case_b/probe/calibration.csv): chosen
    300 MW firm + 400 MW wind, tau = 0.1%. Reliability steps with circuits
    out of bus 6 (with 3-5): two give P 0.04-0.10, three about 0.01, four
    about 0.002; the no-line-can-help floor is 0-0.004. At 200 MW firm P
    plateaus at 0.03-0.06 for most plans (feasibility decided by noise).
    eps 0.05 / 0.01 / 0.005 give optima of cost 80 (2x 2-6 + 3-5,
    P = 0.042) / 110 / 140; topology matters (2x 2-6 at 0.042 vs 1x 4-6 +
    1x 2-6 at 0.096, same cost). With 500 days the SE at P = 0.04 is about
    0.009, so the reference must resolve near-eps plans with more days.
- **Event (decided 16 Oct):** daily shed energy ratio, A = 1[sum of shed MWh /
  daily demand MWh > tau], mirroring Case A's `shortfall_ratio`; tau to
  calibrated tau = 0.1% (tau = 0 counts negligible shed; tau = 1% hides
  the near-eps plans). eps = 0.05, with an eps sweep 0.05 / 0.01 / 0.005.
- **Data generation:** for each sampled day xi, build the PyPSA network for
  each configuration y, apply xi, solve a DC dispatch with high-cost load
  shedding at each demand bus. Store (y, xi summary, U, A), optionally line
  loadings. The target is P(A = 1 | y) <= eps in the expansion problem.
  - Design (decided 16 Oct, as Case A): every sampled day is simulated on all
    96 configurations (common random samples, uniform design); the TPM fits
    the joint and the MILP uses the fitted denominator (`sp-tpm` categorical
    log-ratio). Count every simulator call (information accounting as in
    `tpm_for_sp`).
  - Speed: with no storage or ramping, hours are independent, so one PyPSA
    solve per configuration with K days x 24 snapshots covers K scenarios. If
    model building still dominates, build with PyPSA and re-solve the LP with
    `highspy`, changing only the loads and wind. Measured (probe): about
    2.8 ms per simulated hour above 100 days; 96 configurations x 500 days
    took about 8 min on 10 cores, so PyPSA is fast enough.
- **Reference (decided 16 Oct):** adaptive Monte Carlo, about 2,000 days per
  configuration plus extra days for configurations whose estimate is near
  eps (as in Case A), frozen before any fit.
- **Objective (decided 16 Oct):** investment cost only, subject to the chance
  constraint (the reference paper also includes operating cost, which would
  need a second surrogate).
- **SAA:** SAA-CC, K copies of the DC-OPF with violation binaries and big-M on
  candidate circuits, same time budget and hardware as the TPM MILP.
  Headline figure idea: solve time vs K for SAA-CC against the fixed TPM
  MILP, with out-of-sample violation probability for both.
- **Staging (decided 16 Oct):** stage 1 is DC labels only. Decide on an AC
  stage after seeing stage 1 results.
  - Stage 1 simulator: PyPSA builds the network and is the reference; our own
    Pyomo DC-OPF with shedding generates labels at volume if PyPSA is too slow
    per solve, with a test that both agree on fixed (y, xi) pairs. The same
    equations feed SAA-CC.
  - AC stage (later): the TPM only consumes labels, so an AC simulator
    (pandapower, PowerModels, or Pyomo + Ipopt; PyPSA has no AC-OPF) leaves
    the MILP unchanged. AC truth would also show DC SAA-CC choosing plans that
    fail under AC. Needs AC data (R, Q loads, voltage and Q limits, e.g.
    Marecek's assumptions on Romero's topology); nonconvex AC-OPF gives local
    solutions, so labels may be noisy (pessimistic shed).
- **Main risk:** whether the SPN learns P(shed | y) over a large decision
  space from sampled designs. Probe it early (week 2).

## Phases

| Weeks (from 13 Oct) | Work | Answers |
|---|---|---|
| 1 | Repo setup; theory track starts; Case A instance spec and truth campaign launched | D3, D4, D5 |
| 1-2 | Case A methods and sweeps; per-run evidence table | E3, R2-4, R2-8, R3-4, R4-3, R1-Q4 |
| 2 | Case B feasibility probe on full Garver (crude SPN fit and solve) | De-risk D1 |
| 3 | Figure session on Case A evidence; G1 Garver 8-candidate exact study | R1-Q4, R4-4, R2-6 |
| 3-5 | G2 full Garver + SAA-CC formulation; dimensionality study; G3 if time | E2, R2-9, R3-3, R4-2, R1-Q2, R2-5 |
| 6-7 | Manuscript, response letter, buffer | All |

Request an extension right after the week-2 probe if Case B looks at risk.

## Setup

- uv project, Python 3.12, package `tpm_for_investment_planning` under `src/`.
- OEL is the `oel/` git submodule, installed editable (`open-energy-lab` and
  `sp-tpm = { path = "oel/packages/sp-tpm" }`); we import it directly.
  Extending OEL: change it inside `oel/` on an OEL branch, open an OEL PR,
  then bump the submodule pointer here. Optional Gurobi as a group.
- Conventions: one branch and small PR per step; tests offline and
  fixture-backed; long runs detached; truth frozen before fits; every result
  saved with its config, seed, source revision and OEL revision.
- General pieces go straight into OEL (grid import cap, SAA baselines). The
  Case B network model uses PyPSA in this repo (see Case B). This repo keeps what is paper-specific:
  instance configs, campaigns, analysis and figures.

## Open items

- Confirm the legacy episode definition and the 45,000-simulation split.
- Case B: probe step 4 (crude TPM fit on sampled days); wind shear/hub
  height (CF 0.17 vs about 0.25-0.30 real) left as is since the wind MW is
  calibrated jointly.
- D6 extension; D7 owners.
