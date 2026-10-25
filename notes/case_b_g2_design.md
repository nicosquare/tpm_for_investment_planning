# Case B G2: Garver with a non-enumerable candidate set (design, 20 Oct 2026)

Draft for approval. G1 (`notes/case_b_instance.md`) has 96 plans, so every plan can be simulated and counted. The
computational argument (E2, R2-6, R2-9, R3-3, R4-2: "a small problem can be solved by grid search") needs plans that
cannot be enumerated. G2 keeps everything else from G1: Romero's network data, Husum weather, the TSO-zone load model,
the failure event (shed > tau = 1% of daily energy), the eps grid, the 6-hour TPM.

## 1. Candidate sets and the dimensionality sweep

Each candidate corridor takes 0-3 new circuits, so a set of D corridors has 4^D plans. The sets are nested, adding
corridors from the cheapest (Romero's costs) to the full table:

| D | Corridors (new ones in bold) | Plans |
|---|---|---|
| 5 | 4-6, 2-6, 3-5, 2-5, 5-6 (G1's corridors, now 0-3 each) | 1,024 |
| 8 | + **1-5, 2-3, 1-3** | 65,536 |
| 11 | + **1-2, 2-4, 3-6** | 4.2 million |
| 15 | + **3-4, 1-4, 4-5, 1-6** (all of Romero's corridors) | 1.1 billion |

- **Why 0-3 per corridor:** G1 needed up to 3 on 4-6. A uniform cap keeps the sweep clean.
- **What D does to each method:**
  - **TPM MILP:** grows linearly in D (4 selector binaries per corridor; the K = 128 mixture is unchanged).
  - **SAA:** grows with D x K (one disjunctive flow per candidate circuit per day).
  - **Enumeration:** grows as 4^D.

## 2. Training data: sampled plans per day

We can no longer simulate every plan on every day. Each training day is simulated on **M = 32 plans** drawn from a
known design q(x):
- **Design:** independent per corridor, with P(0) = 0.75 and P(1) = P(2) = P(3) = 0.25/3.
- **Why sparse:** uniform counts would average 1.5 circuits per corridor (cost ~1,000 at D = 15), far from the useful
  region (the G1 optima cost 80-110). The sparse design averages about 0.5 x D circuits and still visits every level
  of every corridor.
- **The days stay common:** SAA uses the same K days, and the TPM uses those days with their sampled plans.
- **Denominator:** the TPM keeps the fitted denominator, as in G1. q(x) is a product distribution, so the known
  sampling distribution is also available for the D3 ablation.
- **Cost:** about 0.01 s per plan-day on 10 cores, so a 5,000-day pool x 32 plans takes about 30 minutes per D.

## 3. Validation (checkpoint selection)

G1 compared the fitted risk with empirical risk on all 96 plans. G2 uses a fixed panel instead: **200 plans** drawn
from q, simulated on a 1,000-day validation pool (about 35 minutes per D), with the same criterion (risk MAE over the
panel).

## 4. Truth for returned plans

Nothing is enumerated. Each plan a method returns is simulated on the reference days, cached per plan:
- **Screen first:** 6,938 days with one load draw, about 1.2 minutes per plan.
- **Full reference only near eps:** all three load draws (20,814 days) only when the Wilson interval overlaps eps.

**Cost gap without a known optimum:**
- **D = 5 (anchor, exact):** all 1,024 plans are screened on 2,000 days (about 6 hours on 10 cores), then the
  shortlist goes through the full reference. That gives the true optimum, and it links G2 back to G1.
- **D = 8-15:** gaps are reported against the **best known plan**: the cheapest truly feasible plan returned by any
  method (TPM, SAA, strengthened SAA). A lower bound would need SAA with a proof of optimality, which is what fails at
  scale, so we say so.

## 5. Experiments

1. **Dimensionality sweep:**
   - D in {5, 8, 11, 15} at 500 and 2,000 days, 10 trials, eps in {0.05, 0.01}.
   - Measured: TPM MILP size and time, SAA (strengthened) size and time at K in {100, 200} with a 1-hour limit,
     true feasibility, cost vs best known.
2. **Data scaling at D = 15:**
   - 50 / 200 / 1,000 / 5,000 days, 10 trials, the same metrics.
   - SAA only where it can be solved.
3. **Calibration probe first (half a day):** check that at D = 15 the risk still separates plausible plans at eps
   0.10 / 0.05 / 0.01 (not all trivially safe or unsafe), and that K = 128 components suffices (128 vs 256 on the
   validation panel).

## 6. Code changes

- **Candidate set as a parameter:** today it is hard-coded in `garver.CANDIDATES` and read by `model`, `milp`, `saa`,
  `study` and `campaign`. An instance name (g1, g2-5, g2-8, g2-11, g2-15) selects it.
- **Study runner:** a sampled-plans mode (M plans per day from q, seeded), recording the plans and q.
- **Truth evaluator:** reference simulation of given plans, cached and adaptive.
- **Campaign and notebook:** a G2 campaign driver and a `case_b_g2_results.ipynb`.

## 7. Compute and timeline

| Step | Compute (10 cores unless noted) |
|---|---|
| Pools: 4 D x (5,000 training days x 32 plans + 1,000 validation days x 200 plans) | about 4.5 h |
| D = 5 anchor (screen 1,024 plans, then the shortlist) | about 6-8 h, background |
| TPM fits + MILPs (GPU + 3 threads) | about 2 h |
| SAA at K in {100, 200}, 4 D x 5 trials x 2 eps, up to 1 h each, 2 queues | up to 40 h |
| Truth for returned plans (a few hundred distinct) | about 5-10 h, background |

- **Code:** about 2 days.
- **Simulations and campaign:** 3-4 days, mostly in the background.
- **Target:** results by about 31 Oct, inside the 10 Nov experiment deadline.

## Decisions (approved 25 Oct 2026)

| # | Decision |
|---|---|
| 1 | **Candidate sets:** D in {5, 8, 11, 15}, 0-3 circuits per corridor, nested by cost. |
| 2 | **Plan sampling:** M = 32 plans per training day from the sparse product design (P(0) = 0.75). |
| 3 | **Truth:** exact optimum at D = 5 (DC) only; elsewhere cost gaps against the best known plan (the cheapest truly safe plan any method returned). |
| 4 | **SAA baseline: conservative SAA** (Luedtke & Ahmed 2008; alpha in {eps/4, eps/2, eps}, each candidate validated on K independent days, the cheapest passing kept; Pagnoncelli, Ahmed & Shapiro 2009), as settled on Garver (`notebooks/case_b_robustness.ipynb`). Plain SAA is its alpha = eps candidate, so it comes for free. K in {100, 200}, 1-hour limit. Replaces the "strengthened SAA (start solution, big-M)" of section 5. |
| 5 | **Trials:** 10 per setting. |
| 6 | **eps:** 0.01, 0.05 and 0.10, as in G1 and Case A. |
| 7 | **Physics:** DC throughout; **plus AC at D = 5** for the representation claim: AC labels on 1,000 training days x 32 plans (about 7 h on 30 cores at G1's rate of about 4,400 plan-days per hour), AC truth for returned plans only (cost gaps against the best known AC plan; an exact AC optimum would mean screening 1,024 plans under AC, hundreds of hours). |
| 8 | **RTS-24:** stretch goal. |

**Carried over from G1:** group cuts (presolve off), the tie-break among equal-cost plans (TPM: lowest model risk;
SAA: fewest sampled failure days, then shed), outcome reporting (safe at the best known cost / safe but overpaid /
indistinguishable from eps / unsafe / no decision), paired McNemar tests, and near-ties reported as ties.

**Budget change:** a third eps and conservative SAA's extra alpha values raise the SAA compute in section 7 (at most
three failure-day counts per eps and K, the rest reused); with 4 queues of 10 cores the SAA part takes about 3-4
days. The AC labelling at D = 5 adds about 7 h on 30 cores.

## Outcome of the calibration probe (25 Oct 2026): G2 deprioritized

Probe at D = 5, 8, 11, 15 (C = 128, 500 / 2,000 days, trial 0; `data/case_b/g2/probe/summary.csv`):
- **The instance is calibrated:** panel risks spread from very safe to very risky at every D, and each eps is met by
  plans of increasing cost.
- **The TPM is less accurate with sampled plans:** panel risk error 0.05-0.12 at every D, against 0.02-0.04 on G1,
  even at D = 5 (1,024 plans, 32 sampled per day), so coverage costs accuracy, not only dimension. Its plans are
  mostly safe but overpay (G1's plans, cost 80 / 80 / 110, are feasible at every D); two clear misses.
- **The MILP grows with D:** 16-75 s at D = 8; at D = 11-15 eps 0.01 does not solve in 10 minutes. The group cuts
  make it 5-10x faster (no-cut re-solves, `milp-nocut-eps*.json`).
- **G2 only adds distractors:** no D = 8 plan cheaper than G1's optima is safe (all 251 plans below cost 110,
  `data/case_b/g2/screen_d8.csv`), so the optimum is G1's.

Decision (RTS-24 design, decision 6): no G2 campaign; the scaling argument moves to IEEE RTS-24
(`notes/case_b_rts24_design.md`), with full plan coverage. The code built for G2 (instances, the direct dispatch LP,
truth for returned plans, conservative SAA) is reused there.
