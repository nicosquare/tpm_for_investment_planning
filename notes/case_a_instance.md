# Case A instance: solar-storage adequacy planning

Draft spec, 13 Oct 2026. Defines the Case A instance from `notes/plan.md` on
OEL's planning study (`open_energy_lab.planning.PlanningStudyRequest`,
`open_energy_lab.simulator.planning_study.generate_planning_study_dataset`).
Legacy paths are relative to `open-energy-lab/legacy/old_tpm/src_py` (a nested
submodule of OEL; read from a local OEL checkout).

## What the legacy case actually was

From `configs/simulation/config.py` (`PRESETS["small"]`),
`configs/simulation/config_small_d_1_120MIN.json`,
`simulator/data_generation.py` and `exps/spn_statistical_test/`:

| Item | Legacy value |
|---|---|
| Episode | 1 day, 120-minute steps (12 steps), random start day from 10,000 sampled weather days |
| Decisions | `num_batteries` 1-10 x `num_panels` 1-15 = 150 configurations |
| Battery | model index 3 = BAT04: 5.0 kWh, 3.84 kW, 89% round trip, $7,200 |
| PV | model index 0 = PV01: 400 W, $320 |
| Costs in the harness | $13,000 per battery ("BAT01") and $320 per panel (`cost_analysis.compute_system_cost`): inconsistent with the simulated BAT04 |
| Grid | always connected, import capped at 3 kW, export 3 kW, energy credit 3 kWh |
| Shortfall | unmet load when load > PV + battery + 3 kW import |
| Event | `y_blackout = blackout_ratio > allowance_pct`, energy ratio, allowance default 0.0 (any unmet energy) |
| Initial SOC | 0.0 |
| Nuisance factors mixed into the data | 4 battery policies (basic, price, time, demand response) x 4 household profiles; neither is a decision, so P(y \| x) averages over them |
| Samples | 200 per (configuration, policy, profile) by default; the paper reports 45,000 realizations, which does not match the preset (150 x 16 x 200 = 480,000) and is not split in the text |
| Stochastic features | solar, load and price per step (36) |
| eps | 0.05 |
| Data fractions | 10/25/50/75/100%, 30 trials in the paper (default 5 in code) |

The paper says GEP-K requires G(x, xi) >= 0 for K simulator scenarios; the
code instead samples K configurations at random and takes the cheapest one
whose empirical estimate passes. The revised paper replaces both with SAA.

## What OEL provides and what it lacks

- Weather: `fit_weather_model(lat, lon, fit_config=WeatherFitConfig(timestep_hours=...))`
  fits a stochastic day model (Gaussian over day vectors plus cloud events)
  to a PVGIS TMY. Only small test fixtures exist today (Phoenix, 24-hour
  steps). An Abu Dhabi 2-hour artifact must be fitted and versioned.
- Demand: `fit_demand_model` needs an aligned history with electric and
  cooling demand. No Abu Dhabi residential history is available.
- Configurations: battery and solar options are explicit
  (`BatteryDesignOption`, `SolarDesignOption`), so unit counts become 10 and
  15 aggregated options with summed capacity, power and cost.
- Controller: one controller per study; `PVSelfConsumptionController` is the
  closest to legacy "basic".
- Sampling: common random samples across configurations
  (`sample_reuse_policy = common_random_samples_across_configurations`).
  This is exactly what SAA counting needs: one draw xi_k is evaluated on all
  150 configurations.
- Event: `AdequacyEventDefinition("shortfall_ratio", tau)`.
- **Gap: no grid import cap.** The grid is binary (available / not) through
  `GridAvailabilityPolicy` (`always_available`, `islanded`, `supplied`,
  `markov`). With the grid available there is no shortfall, so the legacy
  shortfall mechanism cannot be reproduced as is.

## Instance (as implemented, 14 Oct 2026)

Implemented in the `tpm_for_investment_planning.case_a` package, run as
`uv run case-a {weather,demand,study,reference,fit}`; fetched and fitted data
live in the ignored `data/`.

| Item | Choice |
|---|---|
| Site | Abu Dhabi, legacy location (24.4314 N, 54.6170 E), PVGIS TMY fetched through OEL's cache |
| Weather model | OEL monthly weather model (one day-vector Gaussian per month, irradiance capped at the month's observed per-hour maximum; open-energy-lab#55, #56). The all-year model produced days up to 53 C mean and above clear-sky irradiance |
| Episode | 1 day, 24 hourly steps from local midnight, battery starting at 50% state of charge. Hourly instead of 2-hour: the SPN sees decisions and outcomes, not per-step weather, so step length only affects simulation fidelity. A 0% start made every design fail on hot nights or mornings |
| Decisions | 2-20 BAT04 batteries in steps of 2 (10-100 kWh) x 10-80 PV01 panels in steps of 5 (4-32 kW): 150 configurations, catalog cost ($7,200 per battery, $320 per panel). Rescaled from legacy 1-10 x 1-15, where no design met eps |
| Controller | `PVSelfConsumptionController` only; no policy mixing |
| Household | legacy "average_home" as non-thermal load plus degree-hour cooling above 23 C, scaled to 60% of annual electricity at COP 3 (Abu Dhabi DoE: AC is 60-70% of UAE building use). 42-122 kWh/day from cool to hot days, peaks about 8.5 kW |
| Shortfall mechanism | grid always available, import capped at 3 kW (legacy value; OEL grid import limit, open-energy-lab#54) |
| Event | shortfall ratio > tau, tau = 0.01 |
| eps | 0.05 main; 0.01 and 0.10 in the sensitivity sweep |

Smoke run (100 days per configuration, 14 Oct 2026): 74 of 150
configurations have P(shortfall) <= 0.05; the cheapest is 8 batteries + 40
panels ($70,400, P = 0.05); the largest design is never short. 2.6 ms per
simulation with 8 workers, so 20,000 days x 150 configurations take about
2.2 hours.

Removing policy and profile mixing makes P(y = 1 | x) the risk of one
household with one controller, which is the quantity the paper describes.

## Reference campaign (frozen 15 Oct 2026)

`case-a study 20000 data/studies/reference --seed 1001`: 20,000 days x 150
configurations (3,000,000 simulations, 95 min, 1.9 ms each), seed 1001,
manifest sha256 prefix c9943d171a3639fb. Summary with Wilson 95% intervals:
`case-a reference data/studies/reference --output data/studies/reference_summary.csv`.

| eps | Cheapest feasible | Cost | P [95% CI] | Designs with CI containing eps |
|---|---|---|---|---|
| 0.10 | 8 batteries + 45 panels | $72,000 | 0.093 [0.089, 0.098] | 0 |
| 0.05 | 10 batteries + 45 panels | $86,400 | 0.045 [0.042, 0.048] | 0 |
| 0.01 | 12 batteries + 70 panels | $108,800 | 0.0084 [0.0072, 0.0097] | 3 near-ties after extension: 12+65 (0.0103 [0.0097, 0.0109]), 14+50, 16+45 |

eps = 0.01 extension: `case-a study 80000 data/studies/reference-eps001 --seed 1002
--batteries 12,14,16 --panels 45,50,60,65` adds 80,000 days to those 12 designs
(pooled: 100,000 days; `case-a reference data/studies/reference
data/studies/reference-eps001`). It settles 12+60 as infeasible and moves the
optimum from 12+65 (P = 0.0094 on 20,000 days, 0.0103 on 100,000) to 12+70.

The 100-day smoke "optimum" (8 + 40) has reference P = 0.112: an example of
small-sample error. The other pools use seeds other than 1001.

## Data pools and truth

All pools use common random draws across configurations and disjoint seeds:

- **Training pool** for TPM fits: up to N_max draws x 150 configurations;
  nested subsets for the training-size sweep, replicated over independent
  pools.
- **SAA pool**: K draws, each evaluated on every configuration; nested K for
  the SAA curve. Reported in independent draws and simulator calls, separate
  from TPM labelled rows.
- **Reference (truth)**: frozen before any fit. Start with 20,000 draws per
  configuration (binomial 95% half-width about 0.003 at p = 0.05), then add
  draws to configurations whose interval still contains eps. Report the
  reference's intervals with every result.

## Decisions taken (13 Oct 2026)

- **Q1 Shortfall mechanism: grid import cap.** Islanded operation and Markov
  outages were rejected: the former fails every night from an empty battery,
  the latter needs assumed outage rates. The cap is a general OEL feature.
- **Q2 Demand model: legacy generator.** A public dataset was rejected for
  time. The synthesized history keeps the load model close to the paper's.

## Work items

1. OEL PR: grid import cap in dispatch and planning study requests.
2. Weather artifact: fit Abu Dhabi PVGIS TMY at 2-hour steps; version it.
3. Demand artifact: synthesize the history, fit, version.
4. Study request for the 150 configurations; small smoke study.
5. Reference campaign (frozen), then training and SAA pools.

## First trials campaign (16 Oct 2026)

Training pool `data/studies/train-s13` (2,000 days, seed 13) and validation
pool `data/studies/val-s2001` (1,000 days, seed 2001). TPM: K = 128 mixture,
1,000 updates, checkpoint by validation risk MAE; 30 trials (trial 0 = first
days, trial t = seed-t draw) x N in {50, 100, 200, 500, 1000, 2000} days;
`case-a sweep` on 3 GPUs took 17 min; 540 MILPs (`case-a milp-batch`, eps in
{0.01, 0.05, 0.10}) took about 1.5 h, median 23 s, p90 42 s, max 150 s. SAA by
counting on the same days. `case-a evaluate data/fits/sweep-k128
data/studies/train-s13` writes `evaluation.csv`.

Share of the 30 trials whose decision truly meets eps (Wilson 95%):

| eps | days | TPM | SAA | TPM risk MAE |
|---|---|---|---|---|
| 0.05 | 50 | 0.53 [0.36, 0.70] | 0.33 [0.19, 0.51] | 0.037 |
| 0.05 | 100 | 0.50 [0.33, 0.67] | 0.27 [0.14, 0.44] | 0.026 |
| 0.05 | 200 | 0.63 [0.46, 0.78] | 0.40 [0.25, 0.58] | 0.018 |
| 0.05 | 500 | 0.73 [0.56, 0.86] | 0.77 [0.59, 0.88] | 0.011 |
| 0.05 | 1000 | 0.87 [0.70, 0.95] | 0.87 [0.70, 0.95] | 0.009 |
| 0.05 | 2000 | 1.00 [0.89, 1.00] | 1.00 [0.89, 1.00] | 0.007 |
| 0.01 | 50 | 0.07 (no design in 90% of trials) | 0.17 | 0.037 |
| 0.01 | 2000 | 1.00 | 0.00 (excess 0.0003: the 12+65 near-tie) | 0.007 |

Reading: with little data the TPM's decisions are truly feasible more often
than SAA's and miss eps by less (mean excess 0.035 vs 0.052 at 50 days,
eps = 0.05), at a higher cost when feasible; both converge from about 1,000
days. At eps = 0.01 the TPM is conservative (often no feasible design at 50
days) and SAA's large-N failures are near-ties. Intervals overlap at 30 trials;
a paired comparison (same days per trial) is the next statistical step.

## Uncertainty representation: 6-hour blocks (17-18 Oct 2026)

The campaigns above model each day's uncertainty by two daily totals (GHI, load), which makes the TPM close to a
classifier of the design. The TPM now models the day jointly at **6-hour blocks** (4 GHI + 4 load values), K = 128.
Code: `--uncertainty daily|6h|4h|2h|hourly[+month]` (branch `study/case-a-uncertainty-ablation` until its PR merges).

**Why 6 h, not hourly.** Screens on 500-10,000 days (`notes/runs.md` lists them):
- risk error rises smoothly with values per day: 0.006 / 0.011 / 0.017 / 0.047 / 0.096 for daily / 6 h / 4 h / 2 h /
  hourly at 2,000 days;
- no fix within joint MLE closes the gap:
  - learning rate, K and the variance floor change it by at most 0.002;
  - a month column adds nothing;
  - two- and three-level mixtures and size-matched LearnSPN do not beat the flat mixture;
- hourly error keeps falling with data, but only as about days^-0.2 (0.124 at 500 days, 0.071 at 10,000), and at 48
  values per day training never beats the initialization.

For the paper:
- the resolution a TPM can resolve grows with the number of independent scenarios, but slowly;
- the event is a small share of the joint likelihood;
- the uncertainty representation is therefore a modelling choice matched to the data, like temporal aggregation in
  planning models, selected on validation data;
- the 225 designs share the same days, so they add no scenario information.

**Campaign** `data/fits/sweep-6h-k128-pool10k` (10,000-day pool, 30 trials x 50-2,000 days, 540 MILPs, median
solve 48 s, 286 binaries; driver `data/fits/campaign-6h.sh`). K = 256 was slightly more accurate, but its MILP had
542 binaries and a median solve of 269 s, so it was stopped (`sweep-6h-k256-pool10k`, fits only). Share of trials whose
decision is truly safe:

| eps | days | SAA | TPM daily | TPM 6 h | TPM 6 h cost gap | paired: only TPM / only SAA safe (no decision = not safe) |
|---|---|---|---|---|---|---|
| 0.10 | 50 / 2,000 | 30% / 70% | 27% / 47% | 50% / 53% | +1.4% / -0.5% | 14 / 16 |
| 0.05 | 50 / 2,000 | 37% / 63% | 43% / 63% | 73% / 70% | +8.2% / -0.3% | 48 / 4 |
| 0.01 | 50 / 2,000 | 13% / 33% | 20% / 37% | 0% / 77% | - / +23% | 52 / 30 (52 / 0 where the TPM decides) |

**Open item: conservatism at eps = 0.01.** The TPM decides only when the model has a design with risk <= 1%, which
happens in 0-17% of trials up to 200 days and 80% at 2,000 days. When it decides, the design is always truly safe but
costs 25-35% more than the optimum. The cause is the model, not the MILP encoding: the MILP matches enumeration on
the same model in all trials but one. The model overestimates small risks: for designs with true risk <= 2% its
estimate is about 3.3x too high at 50 days and 1.9x at 2,000 days, against 0.9-1.8x for the daily model. A
component shares one failure rate across several designs, which pulls small risks up.

Untested idea: select the checkpoint by log-scale risk error (Case B's `selection="log"`) instead of MAE, which is
dominated by high-risk designs. Until then, report the conservatism as it is: never unsafe, shrinking with data.

## SAA as a MILP (20-21 Oct 2026)

Until 20 Oct, SAA was solved by enumeration: counting each design's failure days among the K training days, which is
exact because designs are enumerable and every design is simulated on every day. SAA is now a **chance-constrained
MILP** over the same K days (`case_a/saa_milp.py`, `case-a saa-batch`), as in Case B:
- **Decisions:** one battery option and one PV option (one-hot); objective: investment cost.
- **Operation:** OEL's rule-based PV self-consumption controller, written as exact hour-by-hour constraints for every
  day:
  - residual = load - per-kW PV x PV size;
  - charge = min(surplus, charge limit, room / efficiency); discharge = min(deficit, discharge limit, efficiency x
    stored energy);
  - state of charge starts at 50%;
  - unmet = max(0, residual - discharge - 3 kW).

  The min/max operations are Gurobi general constraints. Only scenario inputs enter: hourly load and the per-kW PV
  profile of each day.
- **Failure:** a day fails if its unmet energy exceeds 1% of its load; at most floor(eps K) failing days.
- **Validation:**
  - a numpy replica of the controller matches the simulator on all 225,000 validation rows;
  - with the design fixed, the MILP reproduces the unmet energy;
  - in the campaign its decision equals the exact SAA optimum in all 393 solves that reached optimality.

**Canonical campaign** `data/fits/sweep-6h-k128-pool10k`: 6-hour TPM (C = 128) vs SAA MILP on the same days.
- **Trials:** TPM 30 at every size; SAA 30 up to 500 days, 10 at 1,000, and 5 at 2,000 days at eps 0.05 only (its
  solves reach the 1-hour limit there).
- **Computation:**
  - SAA median solve 1.5 s at 50 days, 13 min at 1,000, about 55 min at 2,000 (2 of 5 at the limit); 337,000
    variables and 2,030 binaries at 2,000 days.
  - TPM MILP: 286 binaries, 35-60 s at every size, 2-3 s with the group cuts.
- **Decisions:** at eps 0.05 the TPM is safer with scarce data (73-90% vs 37-47% up to 200 days; paired 42 vs 2
  overall). SAA catches up with data and is safer at eps 0.10 from 1,000 days.

Results and explanation notes: `notebooks/case_a_results.ipynb`.

## Model capacity and solver cuts (21 Oct 2026)

**The C = 128 error floor.** The 6-hour TPM's risk error stops falling at about 0.010 (capacity screen,
`data/fits/explore-capacity/scores.csv`):

| C | 2,000 days | 10,000 days |
|---|---|---|
| 128 | 0.0113 | 0.0101 |
| 256 | 0.0100 | 0.0081 |
| 512 | 0.0084 | 0.0055 |
| 1,024 | 0.0079 | 0.0060 |

- **The floor is capacity, not data.** With C = 512 the error keeps falling with data.
- **Checkpoint selection by log-scale or boundary error changes nothing measurable.**
- **Pruning does not help** (`data/experiments/pruning/pruning.csv`): almost every component dominates some design.
  Allowing each query to lose 5% of its mass at any design removes only 4-7% of components.

**Solver cuts.** Each component adds about 2 MILP binaries. Without help, every C = 512 MILP hits a 10-minute limit
(gaps 44-79%). sp-tpm's categorical group no-good cuts (the follow-up paper's callback, `encoding.group_cut_callback`,
`milp-batch --cuts`) work as follows:
- at a node, the decision is rounded to a candidate;
- if its encoded risk exceeds eps, a group of nearby designs is certified to exceed eps;
- one inequality excludes the group.

They never remove an accepted design (same decision in all 21 pairs where both reached optimality). Timing on the
capacity fits (4 fits x 3 eps per C, `data/experiments/milp_cuts`):

| C | Binaries | Without cuts | With cuts |
|---|---|---|---|
| 128 | 286 | median 51 s | median 2 s |
| 256 | 542 | median 325 s, 2/12 at the limit | median 6 s |
| 512 | 1,054 | 12/12 at the limit | median 93 s, max 586 s |

With cuts, C = 512 is solvable but slower on small-data (smoother) fits (140-600 s at 100 days). So C = 128 stays
canonical (re-solved with cuts), and C = 512 is a sensitivity run at 2,000 days (`data/fits/sweep-6h-c512-2000days`).

The cuts need a cheap oracle of P(failure | design). The TPM provides one; for SAA every check costs K scenario solves.
