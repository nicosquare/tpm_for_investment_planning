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

## Proposed instance

| Item | Proposal |
|---|---|
| Site | Abu Dhabi (24.45 N, 54.38 E), PVGIS TMY, OEL weather artifact fitted at 2-hour steps, versioned in this repo |
| Episode | 1 day, 12 steps, as legacy |
| Decisions | 10 battery counts x 15 panel counts of BAT04 and PV01 (150 configurations); cost = catalog price ($7,200 per battery, $320 per panel) |
| Controller | `PVSelfConsumptionController` only; no policy mixing |
| Household | one profile (legacy "average_home") only; no profile mixing |
| Shortfall mechanism | grid always available with import capped at 3 kW (legacy value); requires a grid import cap in OEL's dispatch, added to OEL as its own PR |
| Demand model | OEL demand model fitted to an aligned history synthesized with the legacy load generator (`simulator/common/load.py`, "average_home") on the Abu Dhabi TMY; generator and fit versioned in this repo |
| Event | shortfall ratio > tau, tau = 0.01 (legacy used any unmet energy; a small positive tau avoids labels driven by numerical noise) |
| eps | 0.05 main; 0.01 and 0.10 in the sensitivity sweep |

Removing policy and profile mixing makes P(y = 1 | x) the risk of one
household with one controller, which is the quantity the paper describes.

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
