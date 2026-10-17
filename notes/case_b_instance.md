# Case B instance: chance-constrained transmission expansion on Garver's 6-bus system

Spec as of 17 Oct 2026 (real-load demand 16 Oct; tau = 1% and Case A eps grid 17 Oct). Defines the Case B instance from `notes/plan.md`:
what it is for, the network, what we decide, what is uncertain, how it was
calibrated, and why each choice was made. Code: `tpm_for_investment_planning.case_b`
(branch `study/case-b-probe`, PR #14); data in the git-ignored `data/`.

## In one paragraph

A planner decides which transmission circuits to build on a small, standard
network (Garver's 6-bus system). Weather is uncertain: wind output and
heating demand change from day to day. The planner wants the cheapest set of
circuits such that, on at most a fraction eps of days, the network cannot
serve the demand (load must be shed). We learn P(shed | circuits built) with a
tractable probabilistic model (TPM) from simulated days and embed it in a
MILP, and compare with the sample-average approximation (SAA) of the same
chance constraint.

## Role in the paper

Case A (solar-storage) carries the statistical argument: data efficiency,
approximation error, decision quality. Case B carries the network and
computational argument the editor asked for: with network constraints, the
SAA formulation grows with the number of scenarios K (one DC power-flow copy
per scenario, with big-M on every candidate circuit), while the TPM MILP keeps
a fixed size. Case B goes in three steps:

| Step | Instance | Purpose |
|---|---|---|
| G1 (this note) | Garver, 8 candidate circuits, 96 configurations | Exact study: every configuration can be simulated, so the true P(failure day \| n) is known |
| G2 | Garver with more candidates (12, 15+ circuits) | Scale: past the point where enumeration and SAA get expensive |
| G3 (stretch) | IEEE RTS-24 | Standard larger system, requested by reviewer 4 |

## The network

Data from Romero et al. 2002 (Tables 1-2), the standard tabulation of
Garver's 1970 system. Published variants differ (line ratings, generator
limits, even total demand), so we pin Romero's table and state it in full.

We read the system as a stylised north-south case, inspired by Germany: a
generation hub in the north (bus 6, wind-rich) and the load and the
conventional plants in the south (buses 1-5). Only the shape comes from
Germany; all sizes are Garver's.

```
NORTH   [6]  300 MW firm + 400 MW wind, no load, no lines today
         |    \       \
        2-6   4-6     5-6          <- candidate north-south corridors
         |      \       \
SOUTH   [2]-----[4]     [5]        loads 240 / 160 / 240 MW (design peak)
         |  \    |     / |
        [3]  \--[1]---/  |         bus 1: 150 MW generator, 80 MW load
         \_______________/         bus 3: 360 MW generator, 40 MW load
              3-5
existing lines (one circuit each): 1-2, 1-4, 1-5, 2-3, 2-4, 3-5
```

Key facts that drive the problem:

- The south has at most 150 + 360 = 510 MW of generation against a 760 MW
  design peak, so bus 6 must be connected and must export.
- Each new 2-6 or 4-6 circuit carries up to 100 MW. The number of circuits out
  of bus 6 caps what the north can send south.
- Bus 3 can export only 200 MW over the existing 2-3 and 3-5 lines; a second
  3-5 circuit lets it export more.

Sanity checks against Romero (tests in `tests/test_case_b_garver.py`):
without uncertainty, a plan at Romero's optimal redispatch cost (3x 4-6 + 1x
3-5, cost 110; Romero gives only the cost) sheds nothing and its cheaper
neighbours shed; without
redispatch only Romero's plan 1 (4x 2-6 + 2x 4-6 + 3-5, cost 200) has no
overloads.

## What we decide

The decision n = (n_46, n_26, n_35, n_25, n_56) is how many circuits to
add on each candidate corridor; n_ij is the number of new circuits between
buses i and j, as in Romero et al. and the TNEP literature on Garver. The
investment cost is sum c_ij n_ij. We avoid y (the event label in Case A) and
Marecek's o_ij (binary, and o_ij = 1 there means a circuit is not available).

| Corridor | Options for n_ij (circuits that can be added) | Cost per circuit (10^3 US$) | Rating per circuit | Role |
|---|---|---|---|---|
| 4-6 | 0-3 | 30 | 100 MW | Cheapest north-south route; the known cost-110 plan uses three |
| 2-6 | 0-2 | 30 | 100 MW | Same cost, reaches bus 2 (largest load) directly |
| 3-5 | 0-1 | 20 | 100 MW | Relieves the existing bottleneck out of bus 3 |
| 2-5 | 0-1 | 31 | 100 MW | Link between the two 240 MW load buses |
| 5-6 | 0-1 | 61 | 78 MW | Expensive direct route; usually not worth it |

The options differ per corridor because we chose them for this study, not
because Garver imposes them (Garver allows more circuits per corridor; larger
limits are what G2 explores). More options go where the decision matters:
4-6 can take up to three new circuits (the cheapest north-south route, and
the known cost-110 plan uses three), 2-6 up to two (the second north-south
route), and the three remaining corridors either one or none (single
reinforcements, or routes that are usually not worth building).

That is 4 x 3 x 2 x 2 x 2 = 96 configurations. We describe each corridor by
its circuit count rather than one yes/no per circuit: parallel circuits are
identical, so yes/no variables would give 256 vectors for only 96 different
networks. The objective is investment cost only:

    minimise  investment cost(n)   subject to   P(failure day | n) <= eps

## What is uncertain: one real day of weather

One scenario is one day (24 hours). Days come from real hourly weather at
Husum, North Frisia (54.49 N, 9.05 E), 2005-2023: PVGIS hourly ERA5 data,
6,938 complete days, sampled over the whole year. Each day sets:

- **Wind at bus 6:** 10 m wind speed scaled to 100 m hub height and passed
  through a generic turbine curve (cut-in 3, rated 12, cut-out 25 m/s), times
  400 MW of wind capacity.
- **Demand at each load bus:** a load model fitted on real German load.
  - History: ENTSO-E actual hourly load of the four German TSO zones
    (50Hertz, Amprion, TenneT, TransnetBW) from Open Power System Data,
    Jan 2015 - Sep 2020, 2,081 complete days after removing 18 reporting
    glitches (hours or whole days collapsing below 40% / 60% of normal).
  - Expected load per zone and hour: least squares on the calendar (Saturday,
    Sunday or German public holiday, month) and Husum heating / cooling
    degree-hours (R2 0.75-0.92).
  - Real residual days (actual / expected) drawn per target day from the same
    month, one historical date for all zones together: keeps the real
    day-to-day variability (daily CV 4-9%) and cross-zone correlation, and lets
    us generate loads for all 6,938 weather days.
  - Buses follow one zone each: 1 TransnetBW, 2 Amprion, 3 50Hertz, 4 TenneT,
    5 Amprion (with its own 3% daily factor).
  - Future electrification: electric heating below 15 C adds 21% of energy
    (high-electrification scenario; today's load barely depends on
    temperature).
  - Scaling: each bus's 99th-percentile daily peak equals its Garver load, so
    the coldest days exceed the design peak.

Why this matters: cold winter days in northern Germany are often calm
("Dunkelflaute"). In the data, 68% of the coldest winter days have very
little wind (vs 42% of all winter days), and the top 5% of demand days fall
81% in Dec-Feb with about 40% less wind than usual. Demand is high exactly when the
north has the least to send.

| Weather and demand facts (6,938 days) | Value |
|---|---|
| Wind capacity factor, January vs August | 0.26 vs 0.11 |
| Winter correlation, daily temperature vs wind output | +0.51 (cold days are calm) |
| System demand: mean / highest hour | 449 / 925 MW (design peak 760 MW) |
| Days whose peak exceeds 90% of 760 MW | 5.7% |

## When does a day count as a failure

For each day and configuration we solve a DC dispatch (PyPSA, HiGHS):
generators run anywhere between zero and their maximum (redispatch), line
limits hold, and load is shed only as a last resort. A day is a **failure** if

    shed energy over the day / demand energy over the day  >  tau = 1%

(about 110 MWh on an average day): the same event as Case A's shortfall ratio,
with Case A's eps grid 0.10 / 0.05 / 0.01 (0.05 main).

## Calibration

**Probe (16 Oct, 500 days, stylised loads):** of three bus-6 splits (firm
thermal + wind 200 + 600, 300 + 400, 400 + 300 MW) and three thresholds, 300 MW
firm + 400 MW wind gave reliability rising in clear steps with the circuits
out of bus 6 and no unavoidable floor; 200 MW firm plateaued at P 0.03-0.06 on
calm cold days, 400 MW made wind matter less. The real-load model (16 Oct)
left this structure unchanged on 500 days.

**Reference (16-17 Oct, 20,814 day-scenarios per plan):** 500 days could not
resolve the cost-80 plan at tau = 0.1% (0.046 on 500 days, 0.053 [0.050,
0.056] in the reference), so eps 0.05 and 0.01 both gave cost 110. Raising the
bus-6 firm capacity to 310-330 MW changed nothing (the limit on failure days is
the network transfer and the southern supply, not bus-6 generation). Because
the reference stores each day's shed ratio, tau was re-chosen without new
simulation: plans fall into risk levels by cost (60: 0.20-0.35, 80: 0.03-0.11,
110: 0.004-0.02, 140: about 0.002), so eps 0.10 and 0.05 share an optimum for
every tau. **Chosen: tau = 1%, eps 0.10 / 0.05 / 0.01**, the same event and eps
grid as Case A, with every optimum conclusive:

| eps | Optimal plan | Cost | P(failure day) [95% CI] | Closest competitor |
|---|---|---|---|---|
| 0.10 | 2x 2-6 + 3-5 | 80 | 0.0255 [0.0234, 0.0277] | cost-60 plans >= 0.20 |
| 0.05 | 2x 2-6 + 3-5 | 80 | 0.0255 [0.0234, 0.0277] | 1x 4-6 + 1x 2-6 + 3-5, same cost, 0.0554 |
| 0.01 | 1x 4-6 + 2x 2-6 + 3-5 | 110 | 0.0063 [0.0054, 0.0075] | cheaper cost-80 plans >= 0.0255 |

What this gives the study: at the main eps = 0.05 two plans of equal cost
differ only in topology (0.026 vs 0.055), so a method must get the network
right, not just the budget; eps = 0.01 needs a more expensive plan; the
unavoidable floor is 0.001. Rejected: tau = 0.15% (distinct optima for 0.05 /
0.01 / 0.005, but the cost-80 plan at 0.0488 is a statistical tie with 0.05);
tau = 0.2-0.3% with eps 0.004 (near-ties at the smallest eps); keeping tau =
0.1% with eps 0.06 / 0.02 / 0.005 (non-standard eps).

## How data are generated and methods compared

- **Simulation:** each sampled day is simulated on all 96 configurations
  (common random days, as in Case A). One PyPSA solve covers many days,
  because hours are independent (no storage): about 2.8 ms per simulated
  hour, so 96 configurations x 500 days take about 8 minutes on 10 cores.
- **Reference (truth):** about 2,000 days per configuration, plus extra days
  (up to all 6,938) for configurations near eps; frozen before any fit.
- **TPM:** fitted on (configuration, failure) rows from sampled days, as in
  Case A (joint model, fitted numerator and denominator, `sp-tpm` MILP
  encoding).
- **SAA baseline:** K days, one DC power-flow copy each, with big-M on every
  candidate circuit and a binary per day; same time budget and hardware.
- **Reported:** true feasibility and cost of each returned plan against the
  reference, solve time and formulation size vs K, and information used
  (days, simulator calls), as in Case A.

## Decision log

| Decision | Choice | Why | Alternatives considered |
|---|---|---|---|
| Tools | PyPSA for network and dispatch, `sp-tpm` for TPM and MILP, SAA in Pyomo; code in `case_b/` | OEL's planning package has no networks; PyPSA is a standard, credible library; SAA next to the TPM MILP shares solver and hardware | OEL only; own power-flow code only |
| Physics | DC power flow first; AC decided after stage 1 | DC is fast and checkable against Romero; the TPM only needs labels, so AC can be swapped in later without changing the MILP | AC from the start (nonconvex, slow, noisier labels) |
| Network data | Romero 2002 tables | The standard source; published variants disagree | Marecek's modified Garver (kept only as a small fixture) |
| Candidate set | 8 circuits on 5 corridors, 96 configurations | Small enough for exact truth, large enough that the model must generalise | Inheriting 45 candidates from another study; 3 candidates (trivial) |
| Encoding | Circuit count per corridor | No duplicate networks; supported by `sp-tpm` categorical variables | One yes/no per circuit (256 vectors, 96 networks) |
| Objective | Investment cost only | Same structure as Case A; one model is enough | Investment + operating cost (needs a second model) |
| Scenario | One real weather day | Weather drives the risk; days keep the cold-calm link | Single peak-hour snapshots |
| Weather source | Real PVGIS hourly ERA5 days, Husum 2005-2023 | OEL's model fitted on a typical year lost seasonality and split samples into two wind regimes | OEL fitted model; resampling the 365 typical-year days |
| Wind location | Bus 6 (north hub), replacing part of its thermal | Makes the north-south export depend on the weather | Bus 3 (earlier idea); bus 6 without reducing thermal (wind would only be curtailed) |
| Demand | Load model fitted on real TSO-zone load (OPSD/ENTSO-E 2015-2020), real residual days drawn jointly across zones, plus a future-heating term; one zone per bus, scaled at the 99th percentile | Real level, shape, variability and spatial correlation, while keeping all 6,938 weather days; heating term keeps the electrified-future stress | Stylised building + industry shapes (replaced 16 Oct: too smooth to defend); national curve for every bus (perfectly correlated); real load only for its 2,081 days (too few to resolve small eps); the same model inside OEL (possible later) |
| Event | Shed energy ratio > 1%, eps 0.10 / 0.05 / 0.01 | Same event and eps grid as Case A; every reference optimum conclusive; topology decides at eps = 0.05 (17 Oct) | tau = 0.1% (cost-80 plan at 0.053, so eps 0.05 and 0.01 coincide); tau = 0.15% (statistical tie at 0.05); tau = 0 |
| Training design | All 96 configurations per sampled day; fitted denominator | Same as Case A | Known denominator (kept as a possible ablation) |
| Reference | Adaptive Monte Carlo, frozen before fits | Resolves plans near eps | Fixed 2,000 or 10,000 days |

## Open items and next steps

1. Probe step 4: rough TPM fit on sampled days; does it recover
   P(failure day | n) across the 96 configurations? (main Case B risk)
2. Reference campaign for G1, then training and SAA pools.
3. SAA-CC formulation in Pyomo.
4. Wind: the generic curve gives a capacity factor of 0.17 (real onshore
   turbines there: about 0.25-0.30); acceptable because the wind capacity was
   calibrated with it, but to be stated in the paper.
5. G2 candidate sets; RTS-24 data if time allows.

## Practical notes

- srv-01 cannot reach PVGIS (europa.eu resets HTTPS). PVGIS files are
  downloaded on another machine into `data/weather/`:
  `husum_pvgis_hourly_2005_2023.json` (hourly series, used) and
  `husum_pvgis_tmy_raw.json` (typical year, used only for the OEL model check).
- Calibration table: `data/case_b/probe/calibration.csv` (git-ignored).

## References

- L. L. Garver, "Transmission network estimation using linear programming",
  IEEE Trans. PAS 89(7), 1970.
- R. Romero, A. Monticelli, A. Garcia, S. Haffner, "Test systems and
  mathematical models for transmission network expansion planning", IEE Proc.
  Gener. Transm. Distrib. 149(1), 2002.
- J. Marecek, M. Mevissen, J. C. Villumsen, "MINLP in transmission expansion
  planning", PSCC 2016, arXiv:1603.04375.
- PVGIS (EU JRC), hourly radiation and ERA5 meteorology, API v5.3.
