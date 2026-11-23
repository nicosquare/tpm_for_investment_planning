# Experiments: what we ran, how, and what it shows

Guide for rewriting the paper's experiments section (28 October 2026). Organized by case; every case states the
problem, the formulations with their case-specific details, the pipeline configuration, the solve budgets, the
results and the claims with their caveats. Section 0 holds what all cases share. Numbers are those of the canonical
runs (exact-risk TPM MILP; RTS-24 with the shortfall-weighted loss), as in `notes/meetings/2026-10-consolidation/` and
the notebooks in `notebooks/`; every case is reproduced by `experiments/<case>/pipeline.py` (`experiments/README.md`),
and `notes/runs.md` keeps the history of the runs.

Section 0.0 holds the protocol agreed on 29 October to make the cases homogeneous (common grid, one weighted objective,
canonical tie-break, SAA trial counts); the case sections below still list everything that was run.

Status: Case A, Garver (DC and AC), RTS-24 (DC) and the TPM reliability margin (section 6) are complete. RTS-24 under AC
(section 5) needs its AC model calibrated first; the end-to-end effort table (section 7.1) is to build.

## 0. Common elements

### 0.0 Global protocol (agreed 6 Nov; replaces the 29 Oct protocol)

One protocol for the three test systems. AC items apply to the two transmission cases only.

| Item | Rule |
|---|---|
| Training sizes | K in {10, 20, 50, 100, 200, 500, 1,000} in every case (Case A's K = 2,000 is dropped; its 10 and 20 are added). The main text may show 50-1,000; every K is reported somewhere |
| Trial draw | trial 0 the first K scenarios, trial t a seed-t draw from the case's training pool; every method of a trial uses the same scenarios, and under AC the same scenarios as under DC |
| TPM trials | 30 per K (trials 0-29), every case and physics |
| SAA and conservative SAA trials | 30 per K up to K = 100, 5 from K = 200, every case. From K = 200 SAA mostly ends at the time limit in the transmission cases, so more trials add solver hours and little information; the paper states n per cell, the share at the limit, and compares methods with paired tests on shared trials |
| Nonadequacy limits | eps in {0.01, 0.05, 0.10} in every comparison; Garver AC's extra limits (0.02-0.08) are a separate figure |
| Methods | TPM, TPM with reliability margin, SAA, conservative SAA (alpha in {eps/4, eps/2, eps}). Under AC: TPM-AC, TPM-AC with margin, TPM-DC, SAA-DC, conservative SAA-DC |
| TPM model | C = 128, 6-hour blocks, loss $\mathrm{NLL}(x, Y, \xi) + w \cdot \mathrm{NLL}(Y \mid x)$ with w = 0 (Case A, Garver) and w = 10 (RTS-24, many plans near eps; section 4.2); rule stated in the paper, no refit |
| Validation scenarios | checkpoint selection on the case's validation pool; TPM with margin and conservative SAA validate on the same K scenarios drawn from it (seed 1000 + trial), with the labels of the physics the method plans with (AC margin: AC labels, at least 1,000 AC validation scenarios) |
| Reference and verdicts | large-sample reference with Wilson 95% intervals; safe / indistinguishable / unsafe / no plan; optimum = cheapest plan whose interval lies below eps; reference extended for returned plans whose verdict depends on more scenarios, by rules written before running |
| MILP | exact-risk check and tie-break (lowest model risk among equal-cost plans) in every case; group cuts as decided after the no-cuts assessment |
| Solve budget | every solve of every method: 3,600 s, 8 threads, one thread per physical core, one machine type (ciai CPU nodes, AMD EPYC 7742); times in the paper come from this re-time |
| Analysis | safe share and Wilson bands per K, median premium of safe decisions, solve time and share at the limit, exact McNemar tests on shared trials |

- **Label convention.** As in the paper (equations and Fig. 1): $Y = 1$ adequate, $Y = 0$ shortfall; the constraint is
  $\mathbb{P}(Y = 1 \mid x) \ge 1 - \varepsilon$ everywhere. "Shortfall probability" is used in words for its complement, with no
  symbol. The code labels the shortfall as 1 and encodes the equivalent shortfall form.
- **Reliability margin.** The text explains why it is introduced: the learned risk errs both ways, and the margin
  validates the plan on the same extra scenarios conservative SAA uses.
- **Hardware** is stated with the end-to-end effort table.

### 0.0b Work to reach the global protocol (6 Nov)

| Case | Work |
|---|---|
| Case A | TPM fits, MILPs (with margin levels) and SAA at K = 10 and 20 (30 trials); conservative SAA from 10 to 30 trials at K <= 100 (extra failure-day counts only); drop K = 2,000 from the tables; margin optimum on the interval rule (code only, same optima) |
| Garver | AC labels on every DC trial scenario (running on srv-01); AC refit, 30 trials, K 10-1,000, MILPs; AC validation labels (about 2,000 days) and TPM-AC margin MILPs; conservative SAA-DC scored under AC; reference extensions for new plans |
| RTS-24 | SAA and conservative SAA from 10 to 30 trials at K <= 100; AC validation labels (about 2,000 days, cluster) and TPM-AC margin MILPs; reference extensions for new plans |
| All | re-time every solve under the protocol (ciai); notebooks, notes sections 1-6 and the paper tables from the final outputs |

### 0.0c Completion tracker (updated 6 Nov, 14:10)

Legend: ✅ done · 🔄 in progress · ⬜ pending. Protocol: TPM 30 trials at every K; SAA and conservative SAA 30 up to
K = 100 and 5 from K = 200. Surplus trials of earlier runs (e.g. Case A SAA trials 5-29 at K >= 200) stay in the data
and are not used.

| Campaign | Method | K = 10 | K = 20 | K = 50 | K = 100 | K = 200 | K = 500 | K = 1,000 |
|---|---|---|---|---|---|---|---|---|
| **Case A** | TPM | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ |
| | TPM with margin | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ |
| | SAA | 30 🔄¹ | 30 🔄¹ | 30 ✅ | 30 ✅ | 5 ✅ | 5 ✅ | 5 ✅ |
| | conservative SAA | 30 🔄¹ | 30 🔄¹ | 10 ✅ + 20 🔄¹ | 10 ✅ + 20 🔄¹ | 5 ✅ | 5 ✅ | 5 ✅ |
| **Garver DC** | TPM, TPM with margin | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ |
| | SAA, conservative SAA | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 5 ✅ | 5 ✅ | 5 ✅ |
| **Garver AC** | TPM-AC | 30 🔄² | 30 🔄² | 30 🔄² | 30 🔄² | 30 🔄² | 30 🔄² | 30 🔄² |
| | TPM-AC with margin | 30 ⬜³ | 30 ⬜³ | 30 ⬜³ | 30 ⬜³ | 30 ⬜³ | 30 ⬜³ | 30 ⬜³ |
| | TPM-DC | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ⬜⁴ |
| | SAA-DC | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 5 ✅ | 5 ✅ | 5 ⬜⁴ |
| | conservative SAA-DC | 30 ⬜⁴ | 30 ⬜⁴ | 30 ⬜⁴ | 30 ⬜⁴ | 5 ⬜⁴ | 5 ⬜⁴ | 5 ⬜⁴ |
| **RTS-24 DC** | TPM, TPM with margin | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ |
| | SAA, conservative SAA | 10 ✅ + 20 🔄¹ | 10 ✅ + 20 🔄¹ | 10 ✅ + 20 🔄¹ | 10 ✅ + 20 🔄¹ | 5 ✅ | 5 ✅ | 5 ✅ |
| **RTS-24 AC** | TPM-AC, TPM-DC | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ | 30 ✅ |
| | TPM-AC with margin | 30 🔄⁵ | 30 🔄⁵ | 30 🔄⁵ | 30 🔄⁵ | 30 🔄⁵ | 30 🔄⁵ | 30 🔄⁵ |
| | SAA-DC, conservative SAA-DC | 10 ✅ + 20 🔄¹ | 10 ✅ + 20 🔄¹ | 10 ✅ + 20 🔄¹ | 10 ✅ + 20 🔄¹ | 5 ✅ | 5 ✅ | 5 ✅ |

1. New SAA solves, produced by the protocol re-time (ciai cn-15, `experiments/retime/retime.py`), then scored.
2. Garver AC training labels on every DC trial scenario (srv-01, `experiments/garver_ac/labels.py`); then the refit
   (210 fits) and MILPs at eps 0.01-0.10 in steps of 0.01 (0.09 added 6 Nov).
3. Needs Garver AC validation labels (about 2,000 days), after the training labels.
4. Scoring only, on the AC reference (K = 1,000 is new under AC).
5. RTS-24 AC validation labels, 1,900 new days (ciai cn-16); then 840 margin MILPs and scoring.

| | Case A | Garver DC | Garver AC | RTS-24 DC | RTS-24 AC |
|---|---|---|---|---|---|
| eps 0.01 / 0.05 / 0.10 | ✅ | ✅ | ✅ (+ sweep 0.01-0.10) | ✅ | ✅ |
| Same scenarios across methods (and DC / AC) | ✅ | ✅ | 🔄² | ✅ | ✅ |
| TPM model (C = 128, w per the rule) | ✅ w = 0 | ✅ w = 0 | 🔄² w = 0 | ✅ w = 10 | ✅ w = 10 |
| Reference and verdict rules | ✅ (margin optimum: code fix ⬜, same optima) | ✅ | ⬜ extensions for new plans; optimum on the interval rule | ✅ | ⬜ extensions for new plans |
| Re-time (3,600 s, 8 threads, one thread per physical core) | 🔄 (K = 10, 20 at the next restart ⬜) | 🔄 | ⬜ after the refit | 🔄 | 🔄 (margin levels ⬜) |
| Paired McNemar tests | ⬜ | ⬜ | ⬜ | ✅ (to update) | ✅ (to update) |
| Group cuts kept or dropped (no-cuts assessment) | 🔄 | 🔄 | ⬜ | 🔄 | 🔄 |
| Notebook, notes, paper tables | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |

### 0.1 The problem

Choose the cheapest investment $x$ whose probability of a shortfall day is at most $\varepsilon$:

$$\min_{x \in \mathcal{X}} \; c(x) \quad \text{s.t.} \quad \mathbb{P}(Y = 1 \mid x) \ge 1 - \varepsilon,$$

with $Y = 1$ (adequate) unless the day's shortfall (Case A: unmet energy; Case B: shed energy) exceeds $\tau = 1\%$ of the day's
demand. One scenario is one day of 24 hourly steps, drawn from a simulator. $\varepsilon \in \{0.01, 0.05, 0.10\}$
(Garver under AC: 0.01-0.08 and 0.10). The objective is investment cost only; operation enters through the shortfall
event.

### 0.2 The TPM

- **Model.** A mixture of $C = 128$ components (sp-tpm's fixed-structure categorical/Gaussian mixture) over the
  decision variables (categorical, one per decision), the shortfall label (binary) and the day's uncertainty summarized
  in four 6-hour blocks per variable (Gaussian leaves). Within a component all columns are independent.
- **Risk.** $\mathbb{P}(Y = 1 \mid x) = p(x, Y{=}1) / p(x)$; the code computes the shortfall probability
  $p(x, Y{=}0) / p(x) = 1 - \mathbb{P}(Y = 1 \mid x)$, a ratio of two marginals of the same mixture; the
  uncertainty columns are integrated out exactly.
- **Training data.** Full coverage: every training day is simulated under every design (rows = days × designs).
- **Loss.** $\mathrm{NLL}(x, Y, \xi) + w \cdot \mathrm{NLL}(Y \mid x)$ (sp-tpm `categorical_mixture_step`,
  `conditional_weight`), a generalization of the joint likelihood ($w = 0$): $w = 0$ in Case A and Garver, $w = 10$ in
  RTS-24 (section 4); the joint term stays whole.
- **Training policy (all cases).**

  | Item | Value |
  |---|---|
  | Initialization | Lloyd's algorithm, 20 iterations, pseudocount 0.5, seed 0 |
  | Optimizer | Adam, learning rate 0.003 with a cosine schedule to 1e-5, betas (0.8, 0.998), eps 7.07e-9 |
  | Updates, batch | 1,000 updates, 65,536 rows per batch (sampled without replacement, reshuffled per pass) |
  | Gradient clipping | norm 10 |
  | Gaussian width floors | about 1% of each column's range (per case below) |
  | Checkpoint | every 25 updates; keep the one with the lowest mean absolute error between the model's risk and the validation pool's empirical risk, over all designs |
  | Hardware | one GPU per fit |

### 0.3 The TPM MILP

- **Variables.** One binary selector per decision level (one-hot per decision); investment cost linear in them.
- **Chance constraint (implemented in the equivalent shortfall form).** $\log p(x, Y{=}0) - \log p(x) \le \log \varepsilon$
  (paper: $\mathbb{P}(Y = 1 \mid x) \ge 1 - \varepsilon$; raised limit $\hat{\mathbb{P}}(Y = 1 \mid x) \ge 1 - \varepsilon e^{\delta}$). Each log-probability is a log-sum-exp
  over components, encoded by sp-tpm's categorical log-ratio graph as $\max + \log \sum \exp(\cdot - \max)$ with
  piecewise-linear exp and log curves of 9 points.
- **Exact-risk check (since 27 Oct).** The piecewise-linear risk errs both ways (up to about ±17% of the risk), so the
  constraint is attached at $\varepsilon e^{0.25}$, above its largest over-estimate, and every incumbent's exact model
  risk is checked against $\varepsilon$ in a Gurobi callback; an incumbent above $\varepsilon$ is removed with a lazy
  cut on the largest Cartesian group of plans around it that all exceed $\varepsilon$ exactly. The MILP returns the
  model's own decision (equal to enumeration on every case).
- **Group no-good cuts.** User cuts at node relaxations, excluding groups of plans whose approximate risk exceeds the
  limit; presolve off (with presolve on, valid cuts made Gurobi miss the optimum in a few solves).
- **Tie-break (canonical, every case).** Among plans of equal minimum cost (Gurobi solution pool, PoolSearchMode 2,
  PoolGapAbs 0.5), the one with the lowest TPM risk. Implemented in the transmission cases; in Case A it was not
  applied and would not have changed any decision (section 1.2).
- **Budget.** Gurobi 13, 10-minute limit, 3 threads. No canonical TPM solve ever reached the limit (5,094 solves;
  longest 193 s).

### 0.4 SAA and conservative SAA

- **SAA.** The $K$ training days in one MILP, each with its own copy of the operation, a binary $z_k$ ("day $k$ may
  fail") and $\sum_k z_k \le \lfloor \varepsilon K \rfloor$; a day with $z_k = 0$ must keep its shortfall within
  $\tau$ of its demand. Case-specific operation models below. Size grows with $K$.
- **Tie-break (canonical, every case).** A second stage with the cost fixed at its optimum minimizes the number of
  shortfall days, then the unserved or shed energy, in the remaining time. Implemented in the transmission cases; not
  applied in Case A (section 1.2).
- **Conservative SAA (every case).** Luedtke & Ahmed (2008), with $\alpha$ chosen as in Pagnoncelli, Ahmed & Shapiro
  (2009): SAA at $\alpha \in \{\varepsilon/4, \varepsilon/2, \varepsilon\}$; each plan is simulated on $K$ further
  independent days (validation pool, seed 1000 + trial) and the cheapest with a shortfall rate $\le \varepsilon$ is kept
  (none: no plan). It uses $2K$ days.
- **Budget.** Gurobi 13, 1-hour limit (both stages together), 9 threads.

### 0.5 Evaluation

- **Reference.** Each design's shortfall-day rate on a large independent reference (large-sample reference estimate), with its Wilson 95% interval.
- **Verdict per decision.** Feasible if the interval lies below $\varepsilon$, infeasible if above, undetermined if it
  contains $\varepsilon$; no plan counts as not feasible.
- **Measures.** Share of trials with a feasible plan; cost premium of the feasible decisions over the optimum (the cheapest design
  whose reference estimate meets $\varepsilon$); paired comparisons on the same days with the exact McNemar test.
- **Trials.** A trial is one training sample of $K$ days: trial 0 the pool's first $K$ days, trial $t$ a random draw
  with seed $t$. All methods of a (K, trial) use the same days.
- **Hardware.** srv-01: 80 cores, 8 GPUs, shared; every process pinned to at most 10 cores, solver threads as above.

## 1. Case A: solar-storage for one household

### 1.1 Problem

| Item | Definition |
|---|---|
| Decision | one battery option × one PV option: 2-30 BAT04 batteries in steps of 2 (10-150 kWh) × 20-90 PV01 panels in steps of 5 (8-36 kW); 225 designs |
| Cost | catalog: $7,200 per battery, $320 per panel |
| Simulator | OEL planning study: Abu Dhabi weather (monthly day-vector model fitted to the PVGIS TMY), household load with degree-hour cooling, PV self-consumption controller, grid import capped at 3 kW, battery starting at 50% |
| Shortfall day | unmet energy > 1% of the day's load |
| Optima | ε 0.10: 10 batteries + 75 panels, $96,000; ε 0.05: 14 + 60, $120,000; ε 0.01: 20 + 80, $169,600 |

### 1.2 Formulations

- **TPM.** Columns: battery (15 levels), PV (15 levels), shortfall, 4 GHI + 4 load 6-hour blocks. Width floors 0.0225
  kWh/m² (GHI) and 0.25 kWh (load) per block. Joint MLE.
- **SAA.** The controller's operation reproduced exactly per day and hour: residual load $r = L - g S$; charge
  $\min(\max(-r, 0), P_c, (E - e)/\eta)$; discharge $\min(\max(r, 0), P_d, \eta e)$; state of charge from $E/2$;
  unmet energy $\max(0, r - d - 3\,\text{kW})$. The min/max operations are Gurobi general constraints (exact). Tie-break
  not applied (see below).
- **Ties in Case A (check from frozen outputs, 29 Oct).** Ties are common: 84 of 141 cost levels hold more than one
  design (168 of 225 designs; two batteries cost the same as 45 panels), and the optima at epsilon 0.10 (10+75, twin
  12+30, reference risk 0.245) and 0.01 (20+80, twin 22+35, 0.073) have a twin. A tie-break only acts when a twin is
  also accepted by the method: for the TPM, none of the 420 decisions has a model-feasible twin of lower model risk;
  for SAA, 2 of 465 decisions have a twin with at most $\lfloor \varepsilon K \rfloor$ shortfall days among the trial's days
  (both at epsilon 0.10: K 200, trial 24, the returned plan 10+90 feasible and the tie-break plan 12+45 infeasible;
  K 50, trial 25, both infeasible). So the tie-break is canonical and inactive in Case A, with at most one verdict
  affected in 885 decisions.

### 1.3 Pipeline configuration

| Item | Value |
|---|---|
| Training pool | 10,000 simulated days (seed 13), every day under all 225 designs |
| Training sizes K | 50, 100, 200, 500, 1,000, 2,000 days |
| Trials | TPM 30 per K; SAA 30 up to 1,000 days, 5 at 2,000; conservative SAA 10 per K for K 50-1,000 (`csaa`, validation days from `val-s2001`) |
| Validation pool | 1,000 independent days (seed 2001), all designs |
| Reference | 20,000 independent days per design (seed 1001); 100,000 for 13 designs near the optima |

### 1.4 Results

- **Feasibility** (fig. 1 of the consolidation note): TPM more often feasible with scarce data at ε 0.05 (paired 46 vs 3, p < 0.0001);
  ε 0.10 a tie (13 vs 12; the flattest boundary, with the near-tie design 10+70 at P 0.1012); ε 0.01 the TPM
  declines with scarce data, is more often feasible from 500 days (37 vs 25 counting no plan as not feasible; 37 vs 0 among trials where
  both decide), at a 25-36% premium.
- **SAA stays solvable:** 1.5 s at 50 days, about 37 min at 2,000 (3 of 15 at the limit). SAA catches up at ε 0.10
  from 1,000 days.
- **TPM MILP:** median about 5 s, longest 12 s.
- **Conservative SAA** (10 trials per K, 50-1,000 days; 2K days each, K for SAA and K for validation): safe in 108 of
  150 decisions (ε 0.05: 44 of 50; 0.10: 43; 0.01: 21, with 9 no plan and 14 unsafe), median premium 7-10%. On trials
  0-9 it is safe at least as often as TPM and SAA in every cell (ε 0.05: 0.8-1.0 against TPM 0.7-0.9 and SAA 0.3-0.6;
  ε 0.10: 0.6-1.0 against 0.6-0.8 and 0.2-0.9), so in Case A, where SAA stays solvable, validating SAA's candidates on
  K extra days is the strongest baseline (`notebooks/case_a_results.ipynb`, section 3).

### 1.5 Claims and caveats

- Statistical behaviour of the learned constraint: accuracy improves with data; the TPM is cautious at small ε.
- Case A has no crossover within 2,000 days: SAA remains solvable and catches up. This is where sample-based
  methods are the right tool.

## 2. Case B: Garver transmission expansion (DC)

### 2.1 Problem

| Item | Definition |
|---|---|
| Network | Garver's 6-bus system (Romero et al. 2002): 510 MW of southern generation against a 760 MW design peak; bus 6 a northern hub with 300 MW firm and 400 MW of wind |
| Decision | circuits added per corridor: 4-6 (0-3), 2-6 (0-2), 3-5, 2-5, 5-6 (0-1); 96 plans; 20-61 (10³ US$) per circuit |
| Uncertainty | real Husum weather 2005-2023 (6,938 days): wind through a turbine curve; per-bus demand from a load model fitted on German TSO data, driven by calendar and temperature, with electric heating |
| Shortfall day | DC dispatch with redispatch and shedding as last resort (shed cost 10⁴ per MWh); shed energy > 1% of demand |
| Optima | ε 0.10 and 0.05: cost 80 (02100); ε 0.01: cost 110 (three plans tie) |

### 2.2 Formulations

- **TPM.** Columns: 5 corridor counts, shortfall, 4 wind-CF + 4 system-demand 6-hour blocks. Width floors 0.01 (CF)
  and 25 MWh (demand) per block. Joint MLE.
- **SAA.** One DC power flow per day and hour: existing corridors $f = e \cdot B (\theta_i - \theta_j)/x$, $|f| \le e F$;
  candidate circuits big-M disjunctive, $|f_{cj} - B(\theta_i - \theta_j)/x_c| \le M_c (1 - x_{cj})$, $|f_{cj}| \le F_c x_{cj}$;
  symmetry breaking $x_{c1} \ge x_{c2} \ge \dots$; $M_c$ from the shortest-path angle bound (Binato et al. 2001); bus
  balance with shedding; per day $\sum_{t,b} s_{kbt} \le \tau D_k (1 + z_k / \tau)$.

### 2.3 Pipeline configuration

| Item | Value |
|---|---|
| Training pool | all 6,938 weather days with one load draw (seed 10), every day under all 96 plans |
| Training sizes K | 10, 20, 50, 100, 200, 500, 1,000 days |
| Trials | TPM 30 per K; SAA and conservative SAA 30 up to 100 days, 5 from 200 |
| Validation pool | all days with another load draw (seed 20); conservative SAA draws its K validation days from it |
| Reference | all 6,938 days × 3 independent load draws (20,814 day-scenarios per plan) |

### 2.4 Results

- **Feasibility** (fig. 2): TPM more often feasible than plain SAA at ε 0.10 with little data (17 vs 1, p = 0.0001); at ε 0.05 comparable
  (13 vs 10); at ε 0.01 SAA ahead counting no plan (45 vs 17), the TPM ahead among trials where both decide (12 vs 0).
- **Conservative SAA:** no TPM edge where SAA solves (ε 0.10: 8 vs 5, p = 0.58; ε 0.01: 44 vs 12 for conservative SAA,
  at about 10% premium against the TPM's 30%).
- **Computation:** SAA 2 s at 10 days, 47 min at 200, every solve at the limit from 500 (no plan in most trials at
  1,000); TPM MILP about 20 s at every K.

### 2.5 Claims and caveats

- Crossover at about 200-500 days: below, (conservative) SAA is as often feasible; above, only the TPM returns plans.
- Garver's plans sit in a few separated risk levels, so the TPM's error (0.023 at 500 days) rarely changes decisions.

## 3. Case B under AC (Garver)

### 3.1 Problem and AC model

- Same instance, shortfall judged by an AC optimal power flow (PYPOWER) per hour with shedding through dispatchable
  loads. Missing AC data follow the Garver AC variant of Marecek, Mevissen & Villumsen (2016): r = 0.1 x per circuit,
  Q = 0.2 P at every load bus, voltages 0.95-1.05 p.u., thermal Q up to 0.3 × P capacity, wind without reactive power,
  a switched capacitor bank at every load bus (0 to the peak reactive load). A non-converged hour counts as a shortfall.
- **AC window:** the DC optimum 02100 fails on 2.5% of days under DC and 5.8% under AC, so for ε in 0.03-0.05 AC
  changes the answer (cost 80 → 110).

### 3.2 Configuration

| Item | Value |
|---|---|
| Labels | AC for all 96 plans on the first 1,000 training days and 100 validation days |
| TPM-AC, TPM-DC | 31 trials per K (trial 0 first K days; 1-30 random draws from the 1,000), K 10-500, ε 0.01-0.08 and 0.10 |
| SAA-DC | the DC campaign's SAA decisions (ε 0.01, 0.05, 0.10) scored under AC |
| AC reference | 200 days for most plans (57), 1,000-2,000 for 37 near some ε, all 6,938 for 02100 and 30100 |

### 3.3 Results, claims, caveats

- In the window, TPM-AC is 55-100% feasible from 50 days; TPM-DC falls to 3-50% (7-13% at 500 days for ε 0.04-0.05) and
  SAA-DC to ≤ 40%. Outside the window AC does not change the answer and both TPMs are 81-100% feasible.
- Claim: the learned constraint takes its physics from the simulator's labels; SAA cannot embed AC.
- Caveats: one small network; a narrow window; at ε ≤ 0.02 TPM-AC is data-limited.

## 4. Case B at scale: IEEE RTS-24 (DC)

*DC-pre-screened list (1,536 plans), the record up to 28 Oct. The paper's RTS-24 results are the 864-plan instance of
section 5, used for both DC and AC.*

### 4.1 Problem

| Item | Definition |
|---|---|
| Network | PYPOWER's IEEE RTS-24 with Fang & Hill's (2003) expansion data at their ×3 scenario (10,215 MW, 8,550 MW peak), in a transition variant: the south (buses 1-10) retires 40% of its thermal for a 1,642 MW solar hub at bus 2, the north 10% for a 1,633 MW wind hub at bus 21 |
| Decision | 10 projects on existing corridors (3-24, 4-9, 6-10, 8-9, 10-11, 11-13, 12-13, 14-16, 16-17 yes/no; 9-12 up to 2 circuits); 1,536 plans; Fang & Hill costs (10⁴ US$) |
| Uncertainty | Husum wind and irradiance (solar output GHI/1000), per-bus loads (zones by voltage area) |
| Shortfall day | DC dispatch with shedding (direct HiGHS LP, one reference angle per connected part); shed > 1% |
| Optima (reference, cheapest plan whose interval lies below ε) | ε 0.10: 120; ε 0.05: 170; ε 0.01: 322. Dense: 276 / 148 / 123 plans within ±0.01 of ε 0.10 / 0.05 / 0.01 |

### 4.2 Formulations

- **TPM.** Columns: 10 project levels, shortfall, 4 wind + 4 solar + 4 demand 6-hour blocks. Width floors 0.01 (wind,
  solar) and 300 MWh (demand). **Loss: joint NLL + 10 × NLL(shortfall | plan).**
- **Why the weighted loss.** With joint MLE the error stalled at 0.021 (1,000-day trials). More data (500 → 1,000
  days) did not help; C = 256 / 512 gave 0.019 / 0.018 with MILPs up to 10 minutes; LearnSPN structures ignored the
  plan (0.039). Joint-MLE fits were most accurate around update 150 and then drifted, because the likelihood is
  dominated by the 12 uncertainty columns. With w = 1 / 10 / 100 the error fell to 0.019 / 0.013 / 0.010, and the
  joint NLL on validation days did not get worse (33.89 at w = 0, 33.44 at w = 10). w = 10 makes the shortfall term
  about a tenth of the loss; w = 100 (about half) was not adopted.
- **SAA.** As Garver, generalized to any network: thermal generation per bus, wind and solar hubs, shortest-path
  big-M (also for buses without existing circuits).

### 4.3 Configuration

| Item | Value |
|---|---|
| Training pool | 2,000 weather days (load draw 10), every day under all 1,536 plans |
| Training sizes K | 10, 20, 50, 100, 200, 500, 1,000 |
| Trials | TPM 30 per K; SAA and conservative SAA 10 up to 100 days, 5 from 200 |
| Validation pool | 2,000 days (load draw 20), all plans |
| Reference | all 6,938 days (load draw 0), all plans |

### 4.4 Results

- **Feasibility** (fig. 6): TPM 87-93% feasible at ε 0.05 and 0.10 from 500 days at a 0% median premium; SAA and conservative
  SAA return no plan in any trial from 500 days (every solve at the 1-hour limit). Up to 100 days the TPM leads at
  ε 0.05; at 100-200 days conservative SAA is more often feasible at ε 0.10.
- **ε 0.01:** the TPM mostly declines (no plan in 67-100% from 50 days); when it decides it is often infeasible. SAA is
  ahead while it solves (conservative 30-80% at 50-200 days).
- **Exact-risk check (w = 0):** ε 0.10 at 1,000 days 37% → 50%; with w = 10: 93%.
- **Computation:** SAA 18 s at 10 days, at the limit from 100; TPM MILP median 28 s, longest 193 s.

### 4.5 Claims and caveats

- Crossover at about 100-200 days; above it only the learned constraint returns plans, and they are feasible and
  near-optimal.
- Needs the shortfall-weighted loss when many plans sit near ε.
- ε 0.01 is beyond the model's accuracy (error about 0.014 at 1,000 days).

## 5. Case B at scale under AC (RTS-24): one instance for DC and AC

The DC campaign of section 4 used a candidate list pre-screened in DC. Under AC that list is not adequate even fully
built, and the reason is physical: AC needs corridors the DC pre-screen drops. From 29 Oct the RTS-24 instance is a
list pre-screened under AC, used by both the DC and the AC campaigns (section 4 stays as the DC-pre-screened record).
Every rule below was written into `notes/case_b_rts24_design.md` before its run. Probes in `experiments/rts24/ac/`,
outputs in `data/case_b/rts24/ac-probe/`; notebook `notebooks/case_b_rts24_ac.ipynb`.

### 5.1 AC model

| Item | Definition |
|---|---|
| Solver | Polar AC OPF in Pyomo, solved by Ipopt (`acopf.shed_ipopt`). PYPOWER's interior point left about 12% of hours unconverged and moved them around when the model changed; Ipopt solves every hour and agrees with it where it converges |
| Network | PYPOWER's RTS-24 AC data at ×3 with the transition retirements; added circuits copy their corridor's branch (new corridors: median r/x and b/x of their voltage level); the bus-6 reactor unscaled |
| Cable reactors | each 6-10 circuit is a cable charging about 246 Mvar, compensated by the 100 Mvar bus-6 reactor; **every added 6-10 circuit carries its own reactor** (without it, earlier ×3 AC probes failed for that reason) |
| Reactive support | switched banks at the load buses (as Garver-AC); five installed 100 Mvar capacitors at buses 4, 5, 6, 12, 24 (where voltage limits bind in shedding hours); grid-code capability of the wind and solar hubs (±0.33 Mvar per available MW) |
| Failure day | AC OPF sheds more than 1% of the day's energy, or an hour does not converge |
| Cost | about 6-8 s per plan-day |

### 5.2 How the instance was reached (28-29 Oct)

| Step | Outcome |
|---|---|
| DC list, all projects, under AC | 5.5-8% failing days against 0.5% in DC; more load-bus banks stop helping |
| Native load (no ×3) | no transmission problem: DC failures equal for the unexpanded and the maximal network (generation shortfalls); dropped |
| Gate: unlimited reactive power at every bus | 1.5%: reactive support can in principle make the reinforced network adequate |
| Five 100 / 300 Mvar capacitors | 5.5% at both sizes: size is not the problem |
| Diagnostic: + 7-8 ×2, 6-10 ×2 with cable reactors | **1.0%** (equal to the unlimited bound): the DC list lacks 7-8 and the second 6-10 circuit, and added cables lacked their reactor |
| AC pre-screen (the DC backward elimination under AC, stop at 2% on 300 days) | 70 of 300 days fail unexpanded; stops at cost 328, 2.0% |

### 5.3 The instance (864 plans)

4-9, 6-10, 7-8 at 0-2 added circuits; 9-12, 10-11, 14-16, 16-17, 17-18 yes/no: 3³ × 2⁵ = 864 plans
(`rts24.CANDIDATES`; the DC list stays as `rts24.CANDIDATES_DC`). Against the DC list it adds 7-8, 17-18 and the
second 4-9 and 6-10 circuits and drops 3-24, 8-9, 11-13, 12-13; the AC planning literature on the same network builds
the same corridors (Rider et al. 2007; Rahmani et al. 2010; Das et al.).

### 5.4 Configuration

| Item | DC campaign | AC campaign |
|---|---|---|
| Labels | full coverage: train 2,000 days, validation 2,000 (`pipeline.py pools`) | every plan on the same 2,000 training days and 100 validation days (`ac/labels.py`; cluster job `ac/labels.sbatch`, 2 × 120 CPUs) |
| Reference | every plan on all 6,938 days | nested reference days (`ac/truth.py`): 200 per plan, extended to 1,000 and 2,000 days for plans whose interval contains an ε (stages 2-7 in `notes/case_b_rts24_design.md`, each rule fixed before running) |
| Methods | TPM (w = 10), SAA, conservative SAA | TPM-AC (TPM trained on AC labels), TPM-DC (the DC campaign's TPM), SAA-DC and conservative SAA-DC, all scored under AC |
| Trials | TPM 30 per K; SAA 10 up to K = 100, 5 beyond; trial t draws the same days in both campaigns | as DC |
| Solve budgets | TPM MILP 600 s, 3 threads; SAA 3,600 s, 9 threads (18 × the TPM's core-seconds) | as DC |
| ε | 0.01, 0.05, 0.10 | 0.01, 0.05, 0.10 |

SAA cannot embed the AC OPF, so under AC it plans with DC physics; the TPM learns from whatever the simulator labels.
Outputs: `data/case_b/rts24-864/` (`campaign-w10/scores.csv`, `ac/scores.csv`); notebook `notebooks/case_b_rts24_864.ipynb`.

### 5.5 Results

**Reference.** No plan meets ε 0.01 under either physics: the best plan fails on 1.7% of days in DC (6,938 days) and
3.6% in AC (2,000 days). Optimal cost: ε 0.05 170 (DC) and 238 (AC); ε 0.10 120 (DC) and 136 (AC). The three levels
therefore play different roles: **ε 0.01 tests whether a method recognises that no plan exists, ε 0.05 is feasible but
tight under AC, and ε 0.10 is the main comparison.**

**AC** (share of decisions; TPM 210 per ε, SAA 55):

| | TPM-AC | TPM-DC | SAA-DC | conservative SAA-DC |
|---|---|---|---|---|
| ε 0.10, safe | 0.44 | 0.09 | 0.13 | 0.27 |
| ε 0.10, unsafe | 0.36 | 0.48 | 0.55 | 0.22 |
| ε 0.05, safe | 0.12 | 0.02 | 0.02 | 0.02 |
| ε 0.01, no plan (correct) | 0.92 | 0.85 | 0.47 | 0.84 |

- At ε 0.10 TPM-AC's safe share rises with K to 0.60-0.67 at 500-1,000 scenarios. Conservative SAA-DC is ahead at
  K = 200 (0.6 against 0.4, 5 trials).
- Median premium of the safe decisions at ε 0.10: TPM-AC 11.8%, both SAA-DC variants 25%.
- TPM-DC trails TPM-AC by as much as SAA-DC does: the gap comes from the physics of the labels, not from the method.

**DC:** TPM safe 0.59 / 0.53 at ε 0.10 / 0.05, against 0.27 / 0.29 (SAA) and 0.49 / 0.36 (conservative SAA).
Conservative SAA is ahead at K = 100-200 (ε 0.10: 0.9-1.0 against 0.67 / 0.53); from K = 500 the TPM is safe in
0.87-0.90 of decisions and SAA returns no plan.

**Computation and "no plan".** The TPM MILP solves in a median of 9-13 s at every K; its "no plan" is always
infeasibility (the learned model finds no plan with risk at most ε), with one time limit in 1,260 solves. SAA's
"no plan" is infeasibility at K = 20-100 (12 solves) and the time limit from K = 100 (every solve from K = 500; 8 solves
at K = 200 stopped at the limit with an incumbent, which is scored).

### 5.6 Claims and caveats

- DC planning picks the wrong candidate set, not only the wrong plan: the DC list is not AC-adequate even fully built.
- Under AC the TPM is the only method trained on the physics it is scored on; it is the most often safe at ε 0.05 and
  0.10 and the most often correct at ε 0.01, at about half the cost premium of SAA-DC.
- In DC the advantage is computational: conservative SAA is competitive while it solves (K ≤ 200); from K = 500 only
  the TPM returns plans.
- The shortlist is enumerable so that every method is scored against a reference; the methods scale with corridors and
  levels, not plans. Evaluating a plan on a day under AC costs about 6-8 s, so full-coverage AC truth would take about
  3 core-years and the AC reference uses nested days with extension rules.
- **Trial overlap:** all trials draw from one 2,000-scenario pool, so trials share about K / 2,000 of their days
  (25% at K = 500, 50% at K = 1,000).
- **SAA trials:** 5 from K = 200, so its K = 200 lead rests on 5 decisions.
- **Indistinguishable verdicts** (18-50% of decisions for some methods) are reported as their own category, never
  counted as safe.
- **Loss ablation:** the w = 0 vs w = 10 comparison exists for the 1,536-plan instance only (section 4.2); the 864-plan
  campaigns use w = 10.

## 6. TPM reliability margin

Status (29 Oct): in the paper (section 0.0); the text explains why the margin is introduced.

### 6.1 Formulation (validated stricter level)

The conservative-SAA recipe (Luedtke & Ahmed 2008; α chosen as in Pagnoncelli, Ahmed & Shapiro 2009) applied to the
TPM. For each fit and ε, the exact-risk TPM MILP is solved at α ∈ {ε/4, ε/2, ε}; each resulting plan's shortfall rate
is measured on $K$ validation days, the same days conservative SAA uses (validation pool, seed 1000 + trial; Case A:
all 1,000 when $K$ > 1,000), and the cheapest plan whose rate is ≤ ε is kept (ties: lower rate; none: no plan). The
validation pools label every plan on every day, so no new simulation is needed. Same fits as the canonical campaigns
(Case A and Garver joint MLE, RTS-24 w = 10), all trials; 2,400 extra MILPs (`experiments/margin/margin.py`). RTS-24 is
the 864-plan DC campaign (case `rts24-864`, 840 MILPs, 2 Nov; the 1,536-plan record stays as case `rts24`, `data/margin/rts24.csv`).

### 6.2 Results

| Share feasible, TPM → TPM with margin | ε 0.05 | ε 0.10 |
|---|---|---|
| Case A (50-2,000 days) | 70-87% → 83-100% (100% from 200 days) | 50-60% → 83-100% |
| Garver (10-1,000 days) | 73-100% → 83-100% | 80-100% → 93-100% |
| RTS-24, 864 plans (10-1,000 days) | 30-87% → 30-93% | 20-90% → 37-100% (97-100% from 100 days) |

- **Against conservative SAA** (same validation days): as often feasible or more often at ε 0.05 and 0.10 at almost every K, and it
  stays at 87-100% from 500 days where conservative SAA returns no plan (RTS-24) or falls to 60-80% (Garver, 1,000 days).
  Exception: RTS-24 at ε 0.05 and 100-200 days, where conservative SAA is ahead (0.7-0.8 against 0.47-0.70).
- **RTS-24 pooled over K:** ε 0.10 feasible 0.59 → 0.80, infeasible 0.32 → 0.11 (conservative SAA 0.49 / 0.16); ε 0.05
  feasible 0.53 → 0.58, infeasible 0.27 → 0.05 (conservative SAA 0.36 / 0.09).
- **Cost:** median premium of the feasible decisions Case A 4-5% → 12-18%; RTS-24 at ε 0.05 9.4% → 10.6% (conservative
  SAA 21%), at ε 0.10 0% for both; Garver unchanged (0%). RTS-24 finds no plan in 32% / 8% of trials at ε 0.05 / 0.10 (no
  candidate passes validation).
- **ε 0.01: unchanged.** The stricter levels give no feasible plan under the model, and $K$ validation days cannot
  confirm risks this small; on the 864-plan instance no plan meets ε 0.01 in the reference (section 5.5).

### 6.3 Claims and caveats

- With the margin the TPM is the most often feasible method at ε 0.05 and 0.10 in all three cases from about 50-200 days
  (RTS-24 at ε 0.05: from 500 days), and the only one that still decides from 500 days. It mostly removes infeasible
  decisions (RTS-24: 27-32% → 5-11%), at the price of more "no plan" at ε 0.05.
- It uses the same extra data as conservative SAA ($K$ validation days, $2K$ in total).
- Both are reported in the paper (decided 29 Oct). The plain TPM is canonical and is compared with SAA at $K$ days;
  the TPM with margin is compared with conservative SAA at $2K$ days, so each pair uses the same data (decided 30 Oct).
- (b) Ensemble upper bound (bootstrap TPMs, every member ≤ ε): not run; the natural next step if a model-internal
  margin is wanted.

## 7. Cross-case

### 7.1 End-to-end effort (to build)

Per case and K: TPM simulation (labels × time per label), fit (GPU minutes), MILP (seconds per ε); SAA build + solve
per ε; conservative SAA's validation simulations; what is reused across ε and re-solves.

### 7.2 ε 0.01

Report two measures: decision rate and feasibility when deciding. Garver: the TPM declines with little data and is feasible
when it decides; RTS-24: it mostly declines and is often infeasible when it decides. Every method is data-limited here
(SAA cannot see risks below 1/K; the TPM's error is about as large as ε). The reliability margin (section 6) does not change
it. Framing to decide: the limit of the data regime for every method.

### 7.3 Robustness (Garver)

| Check | Result |
|---|---|
| Reference without the decision's own training days | verdicts unchanged: 0 of 916 DC, 2 of 3,233 AC |
| Three-way verdicts | DC almost never ambiguous; under AC 8%, on 02100 at ε 0.06 and plans near 1% |
| Paired McNemar tests | real: Case A ε 0.05, Garver ε 0.10 (TPM), Garver ε 0.01 (SAA) |
| Shortfall threshold τ 0.5% and 2% | same pattern; optimal costs unchanged |
| Trial overlap | trials share days at large K: intervals there somewhat narrow |
| Conservative SAA | section 2.4 |

### 7.4 Kept out of the paper (response letter only)

Classifier probe, shift test, fix probe and sparse-labels probe (`notebooks/surrogate_baselines.ipynb`, consolidation
note section 7): a plan-only classifier embedded in the same pipeline matches or beats the TPM; the TPM's conditional
queries are less accurate than per-query classifiers; with sparse labels restricting the optimizer to simulated plans
is the most often feasible policy. The paper states that the pipeline accepts any MILP-encodable model and reports comparable
accuracy in preliminary tests.
