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
- **Reference (truth):** every configuration on all 6,938 weather days with
  three independent load draws (20,814 day-scenarios per plan;
  `case-b study data/case_b/reference --load-seeds 0,1,2`), frozen before any
  fit. The reference and the later training/SAA samples share the finite
  weather record (with independent load draws), so the truth is the risk over
  that 2005-2023 climate.
- **TPM:** fitted on (configuration, failure) rows from sampled days, as in
  Case A (joint model, fitted numerator and denominator, `sp-tpm` MILP
  encoding).
- **SAA baseline:** K days, one DC power-flow copy each, with big-M on every
  candidate circuit and a binary per day; same solver, time budget and
  hardware as the TPM MILP. Full description in the next section.
- **Reported:** true feasibility and cost of each returned plan against the
  reference, solve time and formulation size vs K, and information used
  (days, simulator calls), as in Case A.

## SAA baseline: chance-constrained MILP over K sampled days

Code: `tpm_for_investment_planning.case_b.saa` (`build`, `solve`); test:
`tests/test_case_b_saa.py`.

### What it is

The sample-average approximation of the chance constraint: take K sampled days
(weather + load), embed the network's operation on every one of them in a
single MILP, and require the plan to fail on at most a fraction eps of those
days. It is the standard way to solve a chance-constrained TNEP without a
learned model, and what the TPM is compared against. Its size grows with K;
the TPM MILP's does not.

### Notation

| Symbol | Meaning |
|---|---|
| c, j | candidate corridor c (4-6, 2-6, 3-5, 2-5, 5-6) and its j-th candidate circuit, j = 1..m_c |
| x_cj | binary: circuit j of corridor c is built |
| cost_c, x_c, F_c | cost per circuit, reactance (p.u.), rating (MW) of corridor c |
| k = 1..K, t = 1..24 | sampled day and hour; (k, t) is one snapshot |
| z_k | binary: day k is allowed to be a failure |
| theta_bkt | voltage angle of bus b (rad); bus 1 is the reference (theta = 0) |
| g_bkt, w_kt, s_bkt | thermal generation, wind at bus 6, load shed at bus b (MW) |
| f_lkt, f_cjkt | flow on existing corridor l and on candidate circuit (c, j) (MW) |
| d_bkt, D_k | load at bus b; total demand of day k (MWh, hourly steps) |
| cf_kt | wind capacity factor at bus 6 |
| e_l | existing circuits on corridor l (Garver: one each on 1-2, 1-4, 1-5, 2-3, 2-4, 3-5) |
| BASE | 100 MVA (p.u. base) |

### Formulation

    minimise   sum_c cost_c sum_j x_cj                                (investment cost)

    subject to
      x_cj in {0,1},   x_c1 >= x_c2 >= ... >= x_c,m_c                 (symmetry breaking)
      z_k  in {0,1},   sum_k z_k <= floor(eps K)                       (at most eps K failure days)

      for every snapshot (k, t):
        theta_1kt = 0
        existing corridor l = (i,j):   f_lkt = e_l BASE / x_l (theta_ikt - theta_jkt),   |f_lkt| <= e_l F_l
        candidate circuit (c,j) on (i,j):
                   |f_cjkt - BASE / x_c (theta_ikt - theta_jkt)| <= M_c (1 - x_cj)
                   |f_cjkt| <= F_c x_cj
        generation:  0 <= g_1kt <= 150,  0 <= g_3kt <= 360,  0 <= g_6kt <= 300 (firm),
                     0 <= w_kt <= 400 cf_kt
        shedding:    0 <= s_bkt <= d_bkt
        balance at every bus b:  generation + inflows - outflows + s_bkt = d_bkt

      for every day k:
        sum_t sum_b s_bkt <= tau D_k + D_k z_k                         (tau = 1%)

- **Objective:** investment cost only, as in the TPM problem; sum_j x_cj is
  the circuit count n_c, so this is sum_c cost_c n_c.
- **Symmetry breaking:** parallel circuits on a corridor are identical, so
  without the ordering every count would have several equivalent binary
  encodings (3 for "two circuits on 4-6") and branch-and-bound would explore
  all of them.
- **Angles:** DC power flow (linearised AC: voltage magnitudes 1, no losses,
  sin(dtheta) ~ dtheta) needs the angles so that flows split by reactance
  (Kirchhoff's voltage law). They are free variables with no cost; only
  differences matter.
- **Disjunctive candidate circuits:** if x_cj = 1 the first constraint is an
  equality (the circuit obeys the power-flow law) and the second its rating;
  if x_cj = 0 the flow is forced to zero and the angle law is switched off.
- **Daily failure:** z_k = 0 forces day k's shed energy below tau D_k; z_k = 1
  relaxes it.

### Why it is the simulator's question

The simulator labels a day a failure when the minimum possible shed energy
(PyPSA DC dispatch with redispatch and shedding as last resort) exceeds tau
D_k. The MILP chooses each day's dispatch freely, so for a given plan a day
can have z_k = 0 exactly when that minimum is at most tau D_k. Hence the MILP
returns the cheapest plan with at most floor(eps K) failure days among the K
days, which is SAA by counting simulator labels. Generation costs are
irrelevant here (investment-only objective; dispatch only has to exist).

### Big-M

For an unbuilt circuit (c, j) the disjunctive constraint must never bind, so
M_c >= BASE / x_c x max |theta_i - theta_j| over every dispatch that can occur
without that circuit. Too small cuts off valid dispatches (SAA too
pessimistic); too large weakens the relaxation (slower solves). We use the
shortest-path bound of Binato, Pereira and Granville (2001): along any path of
existing lines the angle difference is at most sum F_l x_l / BASE, so the
shortest such path bounds |theta_i - theta_j|. Bus 6 has no existing lines;
its angle is tied to the rest only through built candidate corridors to bus 6,
each of which caps its own difference at F x / BASE, so its bound is the
largest of these paths (if no corridor to bus 6 is built, theta_6 is free and
the constraint holds for any M).

| Candidate | Max angle difference without it | M_c | Rating |
|---|---|---|---|
| 4-6 | 1.156 rad | 385 MW | 100 MW |
| 2-6 | 0.876 rad | 292 MW | 100 MW |
| 3-5 | 0.200 rad | 100 MW | 100 MW |
| 2-5 | 0.400 rad | 129 MW | 100 MW |
| 5-6 | 0.980 rad | 161 MW | 78 MW |

These are worst-case bounds, not operating points; angle differences above
about 0.5 rad would be outside the DC approximation's comfort zone, but the
bound only has to be valid.

### Size

Per day (24 snapshots): about 700 continuous variables, about 1,050
constraints and 1 binary; plus 8 circuit binaries overall. K = 100 gives about
70,000 variables and 106,000 constraints.

### Implementation choices

| Choice | Decision | Why | Alternative |
|---|---|---|---|
| Modelling layer | gurobipy | Same layer, solver, settings and hardware as the TPM MILP (sp-tpm's `categorical_gurobi`), so differences come from the formulations; building large models in gurobipy is much faster than in Pyomo | Pyomo (solver independence and OEL alignment, but slow to build at large K and still Gurobi-only on the TPM side) |
| Big-M | Shortest-path bound | Valid by construction and much tighter than a uniform angle box | Angle bounds abs(theta) <= theta_max with M = 2 theta_max / x (simple but loose) |
| Circuit variables | One binary per circuit with ordering | Each circuit needs its own disjunctive flow | Integer counts with linking (still needs per-circuit flows) |
| Reporting | Build and solve time separately; plan, cost, status, gap, size | SAA's build cost grows with K and must be visible | Total time only |

### Validation

`test_saa_milp_matches_counting_on_simulator_labels`: on 40 winter days with
one load draw and eps = 0.05 (at most 2 failure days), all 96 plans are
simulated with PyPSA and the cheapest plan with at most 2 failures is found by
counting; the MILP must return the same cost, and its plan must have at most 2
simulator failures. It passes, which checks the formulation, the big-M values
and the failure definition against the simulator.

### First scaling probe (17 Oct)

Random days and load draws, eps = 0.05, 600 s limit, 9 threads
(`data/case_b/probe/saa_scaling.py`):

| K | Variables | Constraints | Build | Solve | Result |
|---|---|---|---|---|---|
| 10 | 6,978 | 10,574 | 0.2 s | 0.8 s | optimal, cost 110 (floor(0.5) = 0 failures allowed: scenario-robust) |
| 20 | 13,948 | 21,144 | 0.6 s | 6.0 s | optimal, cost 80 (the reference optimum) |
| 50 | 34,858 | 52,854 | 1.3 s | 42.8 s | optimal, cost 110 (this sample's cost-80 plan failed on more than 2 days) |
| 100 | 69,708 | 105,704 | 2.6 s | 281 s | optimal, cost 80 (the reference optimum) |
| 200 | 139,408 | 211,404 | 4.9 s | 600 s (limit) | incumbent cost 262, gap 86% |

Size grows linearly with K; solve time roughly 6-7x per doubling, and at
K = 200 the solver cannot find a reasonable plan within 10 minutes.

### Caveats and open decisions

- **Plain SAA only.** Stronger SAA formulations (tighter big-M, valid
  inequalities and coefficient strengthening for chance-constrained MILPs,
  scenario decomposition) would push the limit further. Reviewers will ask
  whether the comparison holds against them (tpm_for_sp's H4); at least one
  strengthened variant should be tested or the limitation stated.
- **Budget.** The campaign must give SAA and the TPM MILP the same time limit,
  threads and hardware (proposed: 1 h, 9 threads) and report what each returns
  within it, including incumbents and gaps when the limit is hit.
- **K grid and trials.** Proposed K in {10, 20, 50, 100, 200, 500, 1000}, 30
  trials each, drawn from a Case B training pool (the same days the TPM fits
  use, independent load draws from the reference).
- **Single process per solve.** One Gurobi solve per process within the
  10-core limit; trials in parallel only as cores allow.

## Decision log

| Decision | Choice | Why | Alternatives considered |
|---|---|---|---|
| Tools | PyPSA for network and dispatch, `sp-tpm` for TPM and MILP, SAA in gurobipy; code in `case_b/` | OEL's planning package has no networks; PyPSA is a standard, credible library; SAA in the same layer and solver as the TPM MILP (17 Oct) | OEL only; own power-flow code only; SAA in Pyomo (slow builds at large K) |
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
| Reference | All 6,938 weather days x 3 load draws per plan, frozen before fits | Resolves every optimum conclusively at eps 0.10 / 0.05 / 0.01 | Adaptive Monte Carlo; fixed 2,000 days (500-day probes misjudged the cost-80 plan) |

## TPM vs SAA campaign (19 Oct 2026)

Results notebook: `notebooks/case_b_results.ipynb`. Data: `data/case_b/campaign/evaluation.csv`.

**Setup:**
- **TPM:** one-level mixture, K = 128, over the corridor counts, the failure day and the day's uncertainty at 6-hour
  blocks (4 wind CF + 4 system demand values). Per-bus demand (24 values) was less accurate.
- **MILP attachment:** sp-tpm categorical log-ratio graphs, 269 binaries. It matched enumeration over the 96 plans on
  every exploration fit.
- **SAA:** plain formulation, 1 h and 9 threads per solve.
- **Design:** the same K training days for both methods, K in {10, 20, 50, 100, 200, 500, 1000}, 30 trials x eps in
  {0.01, 0.05, 0.10}. SAA at K >= 200 ran 5 trials at eps = 0.05 only, since each solve takes up to the full hour.

| | 10 days | 100 days | 200 days | 500 days | 1,000 days |
|---|---|---|---|---|---|
| SAA median solve (eps 0.05) | 0.5 s | 4 min | 50 min (1/5 at the limit) | limit in 5/5: 2 incumbents of cost 262, 3 without a plan | limit in 5/5, no plan |
| TPM MILP median solve | 21 s | 20 s | 20 s | 17 s | 18 s |

**Decisions** (share truly safe; paired counts treat no plan as not safe):
- **eps = 0.10:** TPM 80-100% safe vs SAA 53-100%; paired 13 vs 1.
- **eps = 0.05:** TPM 70-93% safe; its cost premium is +30-55% at 10-20 days and about 0-2% from 200 days. SAA is
  83-90% safe up to 100 days, then fails to solve. Paired 25 vs 9.
- **eps = 0.01:** the TPM decides in 0-23% of trials up to 50 days, as in Case A. From 200 days it decides in
  87-100%, always safely, and its premium falls to +3% at 1,000 days. SAA's plans at 10-50 days are mostly unsafe
  (below 1/K it cannot see the risk). Paired, SAA wins 45 vs 12 because the TPM declines to decide; among trials
  where both return a plan, the TPM wins 12 vs 0.

Three plans tie at cost 80 for eps = 0.10, and three at cost 110 for eps = 0.01. Both methods pick among ties
arbitrarily.

## G1-AC: AC power flow (20-21 Oct 2026)

**Question:** are the plans the DC methods return (TPM-DC, SAA-DC) safe when the network is AC? The TPM only needs
failure labels, so AC non-linearities could later be learned by an AC-trained TPM. A full AC reference and AC training
are out of budget, so this stage scores the DC campaign's plans under AC.

**Instance** (`case_b/acopf.py`, PYPOWER AC OPF): our G1 (Romero topology, reactances, ratings, candidates; bus 6 =
300 MW firm + 400 MW wind; the TSO-zone loads), plus the AC parameters Garver lacks. These follow the AC Garver variant
of Marecek, Mevissen and Villumsen (PSCC 2016), as in the colleague's notebooks (`notebooks/Garver6/`):
- resistance = 0.1 x reactance on every circuit (true of every line in their table);
- reactive load = 0.2 x active load;
- voltages 0.95-1.05 pu;
- generator reactive range up to 0.3 x active capacity, absorbing up to 10 MVAr; wind gives no reactive power.

Load is shed only as a last resort: dispatchable loads at 10^4 per MWh.

**Calibration (20 Oct):**
- **Without reactive support, almost every day fails under AC.** The long, high-reactance lines plus 150 MVAr of
  reactive load exceed the generators' reactive limits. Example: at 70% load with 200 MW of wind, the eps 0.05 DC
  optimum sheds 51 MW, where DC sheds nothing.
- **Fixed capacitors don't work.** Fixed capacitors of alpha x the peak reactive load clear ordinary hours from
  alpha = 1. But at light load (the lightest hour is 27% of design peak) they push voltages above 1.05 and the OPF does
  not converge.
- **Chosen: switched capacitor banks at every load bus** (reactive-only devices, 0 to 1 x the bus's peak reactive load).
  All test hours converge from 27% load to design peak. Shedding remains only on heavy, low-wind hours, and AC stays
  stricter than DC.

**Solver retries:** 9% of hours did not converge with PIPS defaults, due to poor scaling (shedding costs 10^4 x
generation). Retries with relaxed tolerances (1e-5, 500 iterations), then PIPS step control, solved all 46 failing
hours of the weakest plan. They give identical shedding on 109 hours where both settings converge. Hours that still
fail are recorded as unresolved, not hidden.

**Calibration check** (8 plans x 200 days, `data/case_b/ac/calibration.csv`, before the retries): AC raises the
failure-day rate 1.3-2x and keeps the order of plans. The eps 0.05 DC optimum (2 x 2-6 + 3-5) fails on about 8% of
days under AC, against 4% in DC.

**Main run** (`data/case_b/ac/plans/`): AC failure-day rate of the 28 distinct plans the DC campaign returned.
- Days: the first 5 plans by frequency 2,000 days, the next 3 1,000, the rare plans 200 (nested days, load seed 0).
- About 1.5 s per hourly OPF on 10 cores.
- Next: score every DC decision of the campaign for AC safety (notebook).

### Canonical G1-AC campaign (defined 21 Oct 2026)

**Claim tested:** the TPM learns AC failure behaviour from simulator labels, with an unchanged MILP, where SAA cannot
embed AC physics (that would be a non-convex MINLP with one network copy per day).

**Design** (`data/case_b/ac/full_campaign.py`; drivers `full_campaign.sh`, `full_campaign_trials.sh`,
`full_campaign_truth.sh`; all under `data/case_b/ac/`):
- **Labels:** AC failure labels for all 96 plans on the first 1,000 training days (load seed 10) and 100 validation
  days (load seed 20), done 22 Oct 16:41.
- **TPM-AC:** fits at K in {10, 20, 50, 100, 200, 500}, 31 trials per size. Trial 0 is the first K days (the DC
  campaign's trial 0); trials 1-30 draw K of the 1,000 labelled days (seed = trial). Checkpoint on the AC validation
  days. MILPs with group cuts at eps 0.01-0.10 (0.01 / 0.05 / 0.10 in `full-campaign/`, 0.02-0.08 in `eps-sweep/ac`).
  The 1,000-day fit exists (trial 0 only) and is left out of the results.
- **Baselines:** the DC campaign's 30 trials. TPM-DC fits also solved at eps 0.02-0.08 (`eps-sweep/dc`); SAA-DC only
  at its 3 eps. Compared as rates over trials, not paired by day.
- **Truth:** AC failure-day rate of all 96 plans on nested reference days (load seed 0): 5 plans 2,000 days, 34 plans
  1,000 days (every decision's plan still ambiguous around an eps was extended, `extend_truth.py`), 57 plans 200.
- **Score:** `eps_sweep_scores.csv` (`eps_sweep_score.py`); notebook `notebooks/case_b_ac.ipynb`, section 3.

**Result (23 Oct).** The DC optimum (02100, cost 80) fails 2.5% of days under DC and 6.1% under AC. For eps 0.03-0.06
the DC-planned methods keep choosing it and turn out unsafe (TPM-DC 3-13% safe at 500 days for eps 0.04-0.06), while
TPM-AC pays for the AC-safe plan (cost 110) at the AC optimum's cost: 84-100% safe at eps 0.03-0.04 from 50 days, and
55-94% at eps 0.05. Above (eps 0.07-0.10) TPM-AC is as safe as TPM-DC or safer; its misses are cost-80 neighbours it
underestimates (accuracy floor ~0.01, as in Case A). Below (eps 0.01-0.02) TPM-AC is worse: failures under 2% are too
rare in 1,000 days to certify a plan. Next levers if needed: more validation days, more training days (eps 0.01),
capacity C = 256 / 512.

## Open items and next steps

1. **G1-AC:** finish the plan evaluation and its notebook; an AC-trained TPM only if time allows.
2. **Strengthened SAA:** test one variant (tighter big-M, valid inequalities or decomposition) or state the limitation.
2. **SAA coverage:** more trials or eps values at K >= 200 if reviewers ask, at up to 1 h each.
3. **eps = 0.01 conservatism:** shared with Case A. The untested remedy is selecting the checkpoint by log-scale
   risk error.
4. **Wind:** the generic turbine curve gives a capacity factor of 0.17 (real onshore turbines there: about
   0.25-0.30). Acceptable because the wind capacity was calibrated with it, but to be stated in the paper.
5. **Scale:** G2 candidate sets; RTS-24 data if time allows.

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
