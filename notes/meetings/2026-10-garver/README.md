# Case B (Garver): decisions so far and next steps

Meeting note, October 2026. Full specification: [`notes/case_b_instance.md`](../../case_b_instance.md).
Figures: `uv run --group notebook python notes/meetings/2026-10-garver/make_figures.py`.

## 1. Why a second case

The editor and four of five reviewers asked for a network case. Case A (solar plus storage, 225 enumerable designs)
carries the statistical argument: how accurate the learned risk is and how often the decision is truly safe, as a
function of data. **Case B carries the network and computational argument:** with network constraints, the SAA
chance-constrained MILP needs one DC power-flow copy per scenario day, so it grows with the number of scenarios K.
The TPM MILP has a fixed size whatever the amount of data.

| Step | Instance | Purpose | Status |
|---|---|---|---|
| **G1** | Garver, 8 candidate circuits, 96 plans | Every plan can be simulated, so the true risk of every plan is known | instance, reference and SAA done; TPM in progress |
| **G2** | Garver with more candidate circuits | Past the point where enumerating plans and SAA become expensive | to start |
| **G3** | IEEE RTS-24 (reviewer 4) | Standard larger system | only if time allows |

## 2. The network

![Garver network](network.png)

- **Data:** Romero et al. 2002, the standard table of Garver's 1970 system. Published variants differ, so we pin this
  one and state it in full.
- **Reading:** a stylised north-south system, inspired by Germany. Bus 6 is a northern hub with no load and no lines
  today. The load and the conventional plants are in the south. Only the shape comes from Germany; all sizes are Garver's.
- **Why it is a real decision:** the south has 510 MW of generation against a 760 MW design peak, so bus 6 must be
  connected and must export. Circuits out of bus 6 cap what the north can send; bus 3 can export only 200 MW unless 3-5
  is reinforced.
- **Check against the literature:** without uncertainty, Romero's cost-110 plan (3× 4-6 + 3-5) sheds nothing and its
  cheaper neighbours shed (unit tests).

## 3. What we decide

The plan is the number of circuits added per corridor, n = (n_46, n_26, n_35, n_25, n_56), as in the TNEP literature.

| Corridor | Circuits that can be added | Cost per circuit (10³ US$) | Role |
|---|---|---|---|
| 4-6 | 0–3 | 30 | cheapest north-south route |
| 2-6 | 0–2 | 30 | second north-south route, reaches the largest load |
| 3-5 | 0–1 | 20 | relieves the bottleneck out of bus 3 |
| 2-5 | 0–1 | 31 | link between the two 240 MW load buses |
| 5-6 | 0–1 | 61 | expensive direct route |

- 4 × 3 × 2 × 2 × 2 = **96 plans**. Counts per corridor rather than one yes/no per circuit: parallel circuits are
  identical, so yes/no variables would give 256 vectors for 96 different networks.
- **Objective:** investment cost only, subject to P(failure day | plan) ≤ ε. Same structure as Case A.

## 4. What is uncertain: one real day

![Wind and demand](uncertainty.png)

- **One scenario is one day** (24 hours) of real weather at Husum, North Frisia: PVGIS hourly ERA5 data 2005–2023,
  6,938 complete days.
- **Wind at bus 6:** 400 MW of wind next to 300 MW of firm generation. The wind speed goes through a generic turbine
  curve.
- **Demand at each load bus:** a load model fitted on real German load (ENTSO-E, the four TSO zones, 2015–2020),
  driven by the calendar and by Husum temperature, with real day-to-day variability drawn jointly across zones (one
  zone per bus), plus future electric heating (+21% of energy below 15 °C).
- **Why it matters:** cold days are calm days ("Dunkelflaute"). 84% of the top 5% demand days fall in Dec–Feb, with
  40% less wind than an average day. Demand is high exactly when the north has the least to send.

## 5. When a day fails, and the risk of every plan

- For each day and plan we solve a DC dispatch (PyPSA): generators redispatch, line limits hold, load is shed only as a
  last resort. **A day fails if more than τ = 1% of its energy is shed.** Same event and ε grid (0.10 / 0.05 / 0.01) as
  Case A.
- **Reference:** every plan on all 6,938 days × 3 independent load draws (20,814 days per plan), frozen before any fit.

![Reference risk of the 96 plans](reference.png)

| ε | Optimal plan(s) | Cost | P(failure day) [95% CI] |
|---|---|---|---|
| 0.10 and 0.05 | 2× 2-6 + 3-5 | 80 | 0.026 [0.023, 0.028] |
| 0.01 | three plans tie: 3× 4-6 + 3-5 (Romero's plan); 2× 4-6 + 2-6 + 3-5; 4-6 + 2× 2-6 + 3-5 | 110 | 0.002 / 0.003 / 0.006 |

What this gives the study:

- **Topology matters, not just budget:** at ε = 0.05 a plan of the same cost (4-6 + 2-6 + 3-5) has P = 0.055 and is
  infeasible. A method must get the network right.
- **Every optimum is conclusive:** the nearest competitors are far outside the reference's confidence intervals.
- **ε = 0.10 and 0.05 share an optimum.** Plans fall into risk levels by cost (60: 0.20–0.35, 80: 0.03–0.11,
  110: 0.002–0.02), so no τ separates them. We accepted this rather than use non-standard ε values.
- **How τ was chosen:** τ = 0.1% made the cost-80 plan a statistical tie with 0.05 and merged the ε = 0.05 and 0.01
  optima; τ = 1% gives conclusive optima with Case A's event and ε grid.

## 6. How the methods are compared

- **Same days for every method.** Each sampled day is simulated on all 96 plans (common random days, as in Case A).
  Training and validation pools use load draws independent of the reference.
- **TPM:** a joint model of (plan, failure, the day's uncertainty) learned from those days and embedded in a Gurobi
  MILP through sp-tpm, as in Case A. The uncertainty is marginalised exactly, so the MILP size depends on the plan
  variables and the model, not on K.
- **SAA:** a chance-constrained MILP over K days: one DC power-flow copy per day (24 hours), a binary per candidate
  circuit with symmetry breaking, a binary per day for "this day fails", and at most ⌊εK⌋ failing days. Big-M values
  from shortest paths (Binato et al. 2001). Validated: on 40 days it returns the same cost as counting failures over all
  96 simulated plans.
- **Reported:** true feasibility and cost of each returned plan against the reference, build and solve time,
  formulation size, gap when the time limit is hit, and data used.

### First SAA scaling probe

![SAA scaling](saa_scaling.png)

| K | Variables | Constraints | Solve | Result |
|---|---|---|---|---|
| 10 | 7,000 | 10,600 | 0.8 s | cost 110 (εK < 1: no failing day allowed) |
| 20 | 14,000 | 21,100 | 6 s | cost 80 (the reference optimum) |
| 50 | 34,900 | 52,900 | 43 s | cost 110 (this sample's cost-80 plan failed on more than 2 days) |
| 100 | 69,700 | 105,700 | 281 s | cost 80 |
| 200 | 139,400 | 211,400 | 600 s (limit) | incumbent cost 262, gap 86% |

Size grows linearly with K; solve time about 6–7× per doubling. At K = 200, plain SAA cannot find a reasonable plan in
10 minutes, while the risk estimate from 200 days is still coarse (it cannot resolve ε = 0.01).

## 7. Plan

1. **TPM for G1** (in progress): fit on the training pool and check that it ranks the 96 plans correctly near the ε
   boundaries.
2. **MILP attachment** with sp-tpm (the corridor counts are categorical variables, as Case A's design).
3. **G1 campaign:** K ∈ {10, 20, 50, 100, 200, 500, 1000}, 30 trials each, the same days for TPM and SAA, equal budget
   (1 h, 9 threads per solve).
4. **A strengthened SAA** variant, or a stated limitation.
5. **G2:** larger candidate sets.

## 8. Decisions to discuss

1. **SAA budget and K grid:** 1 h and 9 threads per solve, K up to 1,000. Enough, or should SAA get more time?
2. **Strengthened SAA:** which variant do we commit to? Options: tighter big-M per scenario, valid inequalities for
   chance-constrained MILPs (e.g. quantile cuts), or scenario decomposition. Reviewers will ask whether the comparison
   holds against a good SAA.
3. **G2 design:** with more candidates we can no longer simulate every plan on every day, so training data must sample
   plans per day (for example uniformly, or focused near the cost boundary). Which candidate sets: more circuits per
   corridor (e.g. 15 corridors as in Romero), and how far?
4. **G3 (RTS-24):** commit now, or keep as a stretch goal depending on the G1/G2 results?
5. **AC power flow:** DC for now; the TPM only needs failure labels, so AC could replace DC later without changing the
   MILP. Worth it for the paper?
6. **Wind model:** the generic turbine curve gives a capacity factor of 0.17 (real onshore turbines there: 0.25–0.30).
   Accept and state it, or switch to a calibrated power curve?
