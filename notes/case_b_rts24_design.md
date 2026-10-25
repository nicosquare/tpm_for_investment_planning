# Case B on IEEE RTS-24: the network-size test (design, 25 Oct 2026)

Draft for approval. G1 (Garver, 6 buses, 96 plans) carries the statistical and AC arguments. G2 showed that growing
Garver's candidate set only adds distractors: at D = 8 no plan is cheaper than G1's optima (screen of all 251 plans
below cost 110, `data/case_b/g2/screen_d8.csv`), and sampling plans per day costs the TPM accuracy even at D = 5
(`data/case_b/g2/probe/summary.csv`). **RTS-24 tests the dimension that matters in practice: the network.** The TPM's
MILP never sees the network (only the decision columns and the mixture); SAA's MILP holds one copy of the network per
scenario day. Reviewer 4 asked for RTS-24 explicitly.

## 1. Role and claim

- **Claim tested:** with a realistic network and a pre-screened candidate list, the TPM's decision quality matches
  strong SAA where SAA solves, while its MILP solves in seconds at any amount of data and SAA's grows with
  buses x lines x days until it stops.
- **What it is not:** a decision-dimension test (that is G2's supporting role) or an AC test (DC only).

## 2. Network

- **Data:** IEEE RTS-24 as shipped by PYPOWER (`case24_ieee_rts`): 24 buses (138 kV south, 230 kV north), 38 branches,
  33 units (3,405 MW), 2,850 MW peak load. Line reactances and ratings as in the case.
- **TNEP layer:** the standard RTS-24 TNEP data of Fang and Hill (2003, IEEE Trans. Power Syst. 18(1), 374-380;
  PDF in `data/`): 41 rights of way, the 34 existing branches (their Table VI) and 7 new corridors (Table I: 1-8, 2-8,
  6-7, 13-14, 14-23, 16-23, 19-23), each with length, resistance, reactance, rating (175 / 400 / 500 MW) and cost per
  circuit (10^4 $), up to 3 new circuits each. (Romero et al. 2002, our Garver source, does not include RTS-24.)
- **Their planning scenario:** generation capacity and load at three times the original (10,215 MW, 8,550 MW peak),
  generation free between zero and its maximum; the network then needs new lines. Their optimal plans (Table III) use
  14 corridors: 1-5, 2-8, 3-24, 6-10, 7-8, 10-12, 12-13, 14-16, 14-23, 15-21, 15-24, 16-17, 16-19, 17-18.
- **Stress, as for Garver:** start from Fang and Hill's x3 scenario, add the wind and solar hubs, and calibrate like
  G1 (17 Oct): the no-expansion network sheds on a meaningful share of days, and the cheapest plan meeting each eps
  differs across eps.

## 3. Uncertainty

Weather-driven days, as for Garver (thousands of distinct, correlated days are needed: up to 1,000 for training, a
validation pool and about 6,900 for the truth), on RTS-24's own system data:
- **Load:** the TSO-zone hourly model (`case_b.demand`), scaled to RTS-24's published peak and split over its 17 load
  buses by their published shares, one load draw per day as in G1. RTS-24's own hourly profile (one deterministic year,
  364 days) is not used for the scenarios: too few days and no weather behind it.
- **Wind:** Husum wind (`case_b.wind`) at a hub in the 230 kV north (candidates: 16, 21, 23, near RTS-24's large
  northern units).
- **Solar:** Husum irradiance (GHI, already in the weather file, same days) at a hub in the 138 kV south, so that
  north-south transfers are the planning question, as bus 6 in Garver; wind (winter, night) and solar (summer, midday)
  make the uncertainty genuinely joint, which is the TPM's case, and echo Case A.
- **Optional:** random generator outages from RTS-24's published forced-outage rates, only if the calibration shows
  the instance needs more risk.
- **Failure event:** shed energy > tau = 1% of daily demand; eps in {0.01, 0.05, 0.10}.
- **TPM columns:** 6-hour blocks of wind, solar and system demand (12 columns).

## 4. Decisions: a pre-screened candidate list

As real planners do, a short list of credible projects, small enough that **every plan is simulated on every day**
(full coverage, as G1; G2 showed sampled coverage costs accuracy):
- **About 10 yes/no projects** (2^10 = 1,024 plans), or 8 projects with up to 2 circuits on the most loaded corridors.
- **Screening:** from the 14 corridors of Fang and Hill's optimal plans, ranked by how often their lines bind on
  stress days of the no-expansion network (congestion frequency from the direct LP).
- **Exact truth for free:** with about 1,000 plans, every plan's risk is known (enumerated on the reference), so cost
  gaps are against the true optimum, as in G1.

## 5. Methods and runs

- **TPM:** C in {128, 256} (chosen on the validation pool), 6-hour blocks, group cuts, tie-break; MILP size fixed by
  the ~10 decision columns.
- **SAA:** plain and conservative (alpha in {eps/4, eps/2, eps}), with RTS-24's DC network per day, tie-break,
  1-hour limit. Expected to stop solving at much smaller K than on Garver; finding that point is part of the result.
- **Training sizes:** K in {10, 20, 50, 100, 200, 500, 1,000}; TPM 30 trials (cheap), SAA 10 trials up to where it
  solves, 5 beyond.
- **Truth:** all ~1,000 plans on all 6,938 weather days (load draw 0).

## 6. Code

- **A network description instead of Garver constants:** buses, lines, generators, load shares, wind hubs and
  candidates as one object (`case_b.network`), with Garver and RTS-24 as two instances. The direct LP
  (`garver.shed_ratio`), the SAA MILP and the TPM columns already take a candidate set; they would take the network.
- **RTS-24 instance:** PYPOWER data, TNEP candidates, load split, wind hubs; calibration probe.
- **Pools with full coverage** (every plan every day; the G1 study path, via the direct LP).

## 7. Compute (to be measured; the direct LP on 24 buses is expected at ~20-40 ms per day)

| Step | Estimate |
|---|---|
| Full-coverage training pool: 1,024 plans x 2,000 days | about 15-20 h on 10 cores (about 5 h on 40) |
| Validation pool: 1,024 plans x 500 days | about 4-5 h on 10 cores |
| Truth: 1,024 plans x 6,938 days | about 2 days on 10 cores (half a day on 40) |
| TPM fits + MILPs | a few hours (GPU) |
| SAA (plain + conservative) | 1-2 days on 4 queues |

- **Code:** about 2 days (network object, instance, calibration).
- **Simulations and campaign:** about 4-5 days, mostly background. Tight for 10 Nov; the training pool can stop at
  1,000 days if needed.

## Decisions (approved 25 Oct 2026)

| # | Decision |
|---|---|
| 1 | **TNEP data:** Fang and Hill (2003), Tables I and VI (41 rights of way), transcribed from the paper the user provided; their x3 scenario as the calibration's starting point. |
| 2 | **Planning scenario:** set by a calibration probe (load growth, northern wind hub bus and size), as for Garver. |
| 3 | **Candidate list:** about 10 yes/no projects (1,024 plans), screened as in section 4; every plan simulated every day. |
| 4 | **Physics:** DC, plus an AC check of the returned plans at the end if time allows. |
| 7 | **Uncertainty:** weather-driven load (RTS-24's peak and bus shares), a northern wind hub and a southern solar hub (Husum GHI, same days); generator outages optional, per calibration. |
| 5 | **Trials:** TPM 30, SAA 10 (5 where solves take an hour). |
| 6 | **G2 has lower priority:** the larger haystack on the same network is not that interesting. No G2 campaign for now; the probe (`data/case_b/g2/probe/summary.csv`) and the D = 8 screen explain why in the notes and the response letter. |

## Calibration outcome (25 Oct 2026)

All on 300 random weather days, load draw 0 (`data/case_b/rts24/`):
- **Fang and Hill's x 3 scenario alone** fails on about 6% of days unexpanded, and adding wind or solar changes almost
  nothing: thermal is ample and free to dispatch, so only load matters (`calibrate.csv`).
- **Transition scenario (chosen):** the south (138 kV, buses 1-10) retires 40% of its thermal for 1,642 MW of solar at
  bus 2; the north retires 10% for 1,633 MW of wind at bus 21. Unexpanded about 17% of days fail; with every corridor
  at its maximum, none (`calibrate_transition.csv`; 50% south left eps 0.01 at the edge, `*-south50.csv`).
- **Candidates:** single additions help at most 7 points, greedy forward selection stalls at 1% on winter peaks
  without wind or sun, and a backward elimination finds an eps 0.01 plan (cost 442, 0.33%). The list is that plan's
  9 corridors plus 11-13: 3-24, 4-9, 6-10, 8-9, 9-12 (0-2), 10-11, 11-13, 12-13, 14-16, 16-17 -> 1,536 plans
  (`prescreen.csv`, `greedy.csv`, `backward.csv`).
- **Optima differ by eps** (enumeration of all 1,536 plans, `enumerate_short.csv`): eps 0.10 cost 66 (6-10, 9-12),
  eps 0.05 cost 120 (6-10, 10-11, 14-16), eps 0.01 cost 272 (two tied plans). With this many plans the optimum sits
  just under eps (here exactly at it on 300 days); the full truth (about 20,800 days) narrows that, and three-way
  verdicts report what stays ambiguous.
- **Speed:** the direct LP takes about 26 ms per day on 24 buses.

Fixed in `case_b.rts24` (`SOUTH_RETIRED`, `NORTH_RETIRED`, `CANDIDATES`, `transition()`).
