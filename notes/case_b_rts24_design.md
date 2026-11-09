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

## AC model (28 Oct 2026)

`case_b.acopf.rts24_case`, solved by Ipopt (`acopf.shed_ipopt`; PYPOWER's PIPS left about 12% of hours unconverged
and moved the failures around when the model changed; Ipopt solves every hour, agrees with PIPS where PIPS converges,
and takes about 4 s per day-plan). PYPOWER's RTS-24 AC data scaled ×3 as the DC scenario (load, generator limits;
not the bus-6 reactor, which compensates the unscaled 6-10 cable); grid-code reactive capability of the wind and solar
hubs (±0.33 Mvar per available MW); switched capacitor banks at the load buses; shedding at 10⁴ per MWh; a day fails
when more than 1% of its energy is shed. Probes in `experiments/rts24/ac/`.

**Voltage-support calibration rule (fixed before running it, 28 Oct).** At ×3 load the southern 138 kV buses run out
of reactive support (low voltages at buses 2-5 in most AC-only shedding hours), as any network planned for three times
its load would without new voltage support. The banks are sized as a multiple f of each load bus's peak reactive
demand: **f is the smallest value in {1, 1.5, 2, 3, 4} for which the all-projects plan's AC failure-day rate on the
probe's 200 days is within 2 points of its DC rate (0.5%)**. The criterion concerns only the fully reinforced
network's AC adequacy at its planning load; it is chosen without looking at which plan is optimal at any ε or at how
any method performs. The AC-vs-DC comparison is then reported at the chosen f and at its neighbours (sensitivity).

**Outcome of the ×3 AC probes (28 Oct).** Under AC the ×3 network needs more than its DC-chosen candidates: the
voltage-support rule above is not met for any f (the all-projects plan stays at 5.5-8% AC failure days against 0.5%
in DC; extra banks stop helping beyond f = 2, and the remaining AC-only shedding comes with lines at their apparent-power
rating), so no plan meets ε ≤ 0.05 under AC. The ×3 scenario comes from a DC study (Fang and Hill): tripling load on
unchanged impedances is consistent in DC but not in AC. Decision (28 Oct): **one RTS-24 instance for DC and AC, built at
native load**, replacing the ×3 scenario in the paper; the ×3 runs stay in `data/` and `notes/runs.md` as history.

## Native-load instance (rules fixed 28 Oct, before any run)

Every choice below is a stated procedure, fixed before looking at any AC-vs-DC comparison or method result.

1. **Network:** PYPOWER's RTS-24 at its native load and generation (no ×3), AC data as given (line resistance and
   charging, taps, generator and condenser reactive limits, the bus-6 reactor), ratings as Fang and Hill (175 / 400 /
   500 MVA per circuit, as PYPOWER), **no added reactive equipment**; wind and solar hubs with grid-code reactive
   capability (±0.33 Mvar per available MW); AC OPF by Ipopt, shedding at 10⁴ per MWh; a day fails when more than 1%
   of its energy is shed. DC model: the same network in the DC dispatch.
2. **Transition scenario (calibrated under AC):** the south (buses 1-10) retires a share s of its thermal capacity,
   the north (buses 11-24) a share n, replaced by a solar hub at bus 2 and a wind hub at bus 21 of twice the retired
   capacity each (as the ×3 scenario). Grid s ∈ {0.2, 0.3, 0.4, 0.5, 0.6}, n ∈ {0.1, 0.2, 0.3}. On 300 random
   weather days (load draw 0), AC failure-day rate of the unexpanded network and of the maximal network (every one of
   the 41 corridors at 3 added circuits). **Chosen: among pairs whose maximal network fails on at most 0.5% of days,
   the one whose unexpanded failure rate is closest to 20%** (ties: smaller retirements).
   *Amendment (28 Oct, before any calibration run):* the maximal network is **one added circuit on every corridor**
   (41 circuits). With three on every corridor (123 circuits) Ipopt finds no feasible AC point in a moderate hour under
   any variant (as is, absorbing banks, voltage band 0.90-1.10), most likely the reactive power of that much line
   charging; that network is not operable under AC. Same in step 3 (backward elimination starts from it). New corridors
   (Table I) take their reactance with the median r/x and b/x of the existing lines at their voltage level.
3. **Candidates (pre-screen under AC, as the DC procedure):** single additions (one circuit on each of the 41
   corridors) on the same 300 days; greedy forward selection of single circuits until the failure rate stops falling;
   backward elimination from the maximal network for ε 0.01. **List: the corridors of the backward-elimination ε 0.01
   plan, plus the greedy path's strongest step if not among them; a corridor with 2 circuits in that plan gets levels
   0-2, the others are yes/no.**
4. **Campaigns on the same instance:** full-coverage pools labelled under both DC and AC (training, validation, truth);
   DC campaign as before (TPM w = 10, SAA, conservative SAA, margin) and AC campaign as Garver-AC (TPM-AC, TPM-DC,
   SAA-DC scored under AC), ε 0.01-0.10.

**Native-load outcome (28 Oct).** No pair meets step 2. At native load the maximal network's DC failure rate equals
the unexpanded network's for every pair (0-11.7%): failures are generation shortfalls, not congestion, so there is no
transmission expansion problem to solve. (Checked 29 Oct, south 0.6 / north 0.3: on a failing day the DC shed is
identical with no added circuit, one or three on every corridor, 2.47%; thermal 2,178 MW against a 2,417 MW day peak.) Under AC the maximal network (+1 circuit per corridor) fails on 93-100% of
days. The native-load route is dropped.

## Joint transmission and reactive planning on the ×3 instance (option under evaluation, 28 Oct)

Reactive devices (shunt capacitors or reactors) become decisions next to the line candidates. Before choosing sites,
sizes or costs, one gate (fixed before running it):

**Gate 1 (upper bound).** The all-projects plan (1535) with unlimited reactive injection and absorption at every bus
(the ×3 AC model plus a ±10⁴ Mvar reactive-only source at each of the 24 buses), on the window probe's 200 days.
Option 2 continues only if its AC failure-day rate is within 2 points of its DC rate (≤ 2.5%). If not, no placement of
reactive devices can make the reinforced network AC-adequate (what remains are line apparent-power limits), and AC
stays on Garver. Script: `experiments/rts24/ac/reactive.py bound`.

**Gate 1 outcome (28 Oct): passed.** With unlimited reactive power at every bus the all-projects plan fails on 3 of
200 days (1.5%, against 5.5% with the load-bus banks and 0.5% in DC); no unresolved hours. The 3 failing days are
winter peaks with many lines at their rating. Reactive devices can, in principle, make the reinforced network
AC-adequate. Output `data/case_b/rts24/ac-probe/reactive-bound.csv`.

**Device rule (fixed 28 Oct, before the pre-screen).**
- *Sites:* candidate buses are the buses without generators or condensers (3, 4, 5, 6, 8, 9, 10, 11, 12, 17, 19, 20,
  24), as in the AC planning literature, which places reactive sources at load buses. AC OPF (details) of the
  unexpanded and all-projects plans on 100 calibration days not used by any earlier probe (positions
  `permutation(6938)[200:300]`, rng 0). A bus is a site if its voltage limit binds in at least 5% of the shedding hours
  (shed > 0.001 MW) of the two plans; at most 5 sites, the most frequent. Low limit: a capacitor (0 to +100 Mvar);
  high limit: a reactor (0 to −100 Mvar); both: the more frequent.
- *Size:* 100 Mvar per site (the size of RTS-24's own bus-6 reactor), one yes/no decision per site, dispatched
  continuously within its range by the OPF.
- *Cost:* Rahmani, Rashidinejad, Carreño and Romero, "Efficient method for AC transmission network expansion
  planning", EPSR 80 (2010) 1056-1064, as used on RTS-24 by Das, Verma and Bijwe (arXiv 1809.08374): US$1,000 fixed
  plus US$3/kvar. In that literature RTS-24 line costs (the same numbers as Fang and Hill's) are read in 10⁶ US$, so
  a 100 Mvar device costs 0.301 in line-cost units. Taken as published.
- *Checks 2-3:* the 30 DC risk-cost frontier plans on the window probe's 200 days with every site built, against
  the same plans without devices (window-reactor) and in DC. Check 2: the cheapest plan meeting ε (0.05, 0.10) under
  AC with devices differs from the DC one or needs the devices. Check 3: AC failure rates of the frontier plans span
  both sides of ε.

**Sites (28 Oct).** 1,145 shedding hours (911 unexpanded, 234 all projects). Share at a voltage limit: bus 6 43%,
12 37%, 5 24%, 24 22%, 4 18%, 8 18%, 17 3%, 11 3%, 3 2%, others below 1%; every one at the low limit. Sites:
**capacitors at buses 6, 12, 5, 24, 4** (bus 8, 18.3% against bus 4's 18.4%, falls outside the cap of 5).
`data/case_b/rts24/ac-probe/reactive-sites.csv`.

**Checks 2-3 outcome (28 Oct).** Five 100 Mvar capacitors lower the frontier plans' AC failure rates by 0-5 points
(all-projects 8.0% → 5.5%, against 1.5% with unlimited reactive power and 0.5% in DC); no unresolved hours.
- ε 0.05: no frontier plan meets it under AC, with or without the capacitors (check 3 fails at 0.05).
- ε 0.10: under AC the cheapest passing frontier plan costs 322 with the capacitors (plan 1019) and 415 without (1407);
  in DC on the same days it costs 120 (210). Check 2 passes at 0.10: the capacitors change the AC-optimal lines.
- The 100 Mvar size closes about a third of the gap to the unlimited bound: at ×3 load (peak reactive demand about
  5,200 Mvar) it is small. Any change of size is an amendment made after seeing this check, and is reported as such.
`data/case_b/rts24/ac-probe/reactive-check.csv`.

**Amendment (28 Oct, after checks 2-3, approved by the user): device size 300 Mvar.** RTS-24's bus-6 reactor
(100 Mvar) is a native-load reference; the ×3 scenario scales load, generation and reactive capability by 3, so the
device size scales with them. Same sites and cost rule (300 Mvar = 0.901 in line-cost units). Checks 2-3 rerun with
300 Mvar; both sizes are reported. If ε 0.05 is still unreachable under AC, AC stays on Garver.

**300 Mvar outcome (28 Oct): stop.** Tripling the capacitors changes the frontier plans' AC failure rates by at most
1.5 points over 100 Mvar (all-projects plan 5.5% at both sizes; no unresolved hours). ε 0.05 stays unreachable under
AC, so by the amendment's rule **AC stays on Garver**; the ×3 RTS-24 remains the DC scale case. The gap between the
five capacitors (5.5%) and unlimited reactive power at every bus (1.5%) is not closed by size, so it lies in where the
support sits or in absorption, not in how much. Not pursued: searching sites or device types after this point would be
fitting the instance to the outcome. `data/case_b/rts24/ac-probe/reactive-check-300.csv`.

## AC candidate list (28 Oct, after the stop above)

The DC pre-screen kept 10 corridors (`rts24.CANDIDATES`); it has no 7-8 and at most one added 6-10 circuit, while
6-10 and 7-8 are at their rating in 811 and 702 of the 815 AC-only shedding hours, and the AC planning literature on
the same ×3 RTS-24 (Rider, Garcia and Romero 2007; Rahmani et al. 2010; Das, Verma and Bijwe) builds 7-8 two or three
times and 6-10 twice. **Quick check (fixed before running):** the all-projects plan with 6-10 at 2 added circuits and
7-8 at +1 or +2, with the five 100 Mvar capacitors, and (+2 only) with unlimited reactive power at every bus, on the
window probe's 200 days. If the AC failure-day rate comes near 1%, the AC pre-screen (the DC procedure run under AC)
is the route; its rule is written here before it runs.

**Quick check outcome (28 Oct).** With the five capacitors both 7-8 variants fail every day (about 20 unsolved hours
per day); with unlimited reactive power (both directions) 7-8 +2 fails on 1.0% of days (DC 0.5%). Likely cause: each
6-10 circuit is a cable charging about 246 Mvar (b = 2.459 pu), compensated in RTS-24 by the 100 Mvar bus-6 reactor;
added 6-10 circuits copy the cable but not its reactor. **Diagnostic (fixed before running):** (a) 6-10 +2, 7-8 +2,
capacitors, plus a 100 Mvar reactor at bus 6 per added 6-10 circuit; (b) 6-10 +1 (as plan 1535), 7-8 +2, capacitors;
(c) plan 1535 with capacitors and its added 6-10 circuit's reactor.

**Diagnostic outcome (28 Oct).** With the five 100 Mvar capacitors, no unresolved hours in any variant:
(a) 6-10 +2, 7-8 +2, cable reactors: **1.0%** (the unlimited-reactive bound for the same lines: 1.0%);
(b) 6-10 +1, 7-8 +2, no extra reactor: 5.5%; (c) plan 1535 with its cable reactor: 2.5% (5.5% without).
Two findings. **Model fix:** an added 6-10 circuit must carry its own 100 Mvar reactor, as the existing cable does
(`rts24_case` copied the cable but not its compensation); every earlier ×3 AC probe lacks it. **Candidates:** the
DC pre-screen omits 7-8 and the second 6-10 circuit that AC needs; with them the reinforced network is AC-adequate
(1.0% against 0.5% in DC). Route: fix the model, then pre-screen the candidates under AC (rule to be written here
before it runs).

**AC pre-screen rule (approved and fixed 28 Oct, before running).**
1. *Model fix* in `acopf.rts24_case`: every added 6-10 circuit carries its own 100 Mvar reactor at bus 6, as the
   existing cable. The five 100 Mvar capacitors (buses 4, 5, 6, 12, 24; 0.3 each in line-cost units) are installed
   equipment of the instance, not decisions (at that cost every plan would build them).
2. *Procedure:* the DC backward elimination (`experiments/rts24/scenario/backward.py`) run under AC: the same pool
   (greedy path ∪ single additions with positive gain ∪ Fang and Hill's 14), each corridor at 2 added circuits; the
   same 300 pre-screen days; evaluated on the days the unexpanded network fails under AC, with a final check on all
   300. Repeatedly remove the circuit whose removal saves the most cost (ties: fewer failing days) while **at most 6
   of the 300 days (2%) fail**.
3. *List:* the corridors of the final plan, a corridor at 2 circuits with levels 0-2, the others yes/no. If that
   gives more than about 2,000 plans, the trimming is decided with the user and reported, not tuned.
Script: `experiments/rts24/ac/backward_ac.py` -> `data/case_b/rts24/ac-probe/backward-ac.csv`.

**AC pre-screen outcome (29 Oct).** 70 of the 300 days fail unexpanded under AC (23%); the 46-circuit start (cost
2,148) fails on 1. Thirty-five removals later the elimination stops at **cost 328, 6 of 300 days failing (2.0%)**:
4-9 ×2, 6-10 ×2, 7-8 ×2, 9-12, 10-11, 14-16, 16-17, 17-18. **AC candidate list (by the rule):** 4-9, 6-10, 7-8 at
levels 0-2; 9-12, 10-11, 14-16, 16-17, 17-18 yes/no: 3³ × 2⁵ = **864 plans** (no trimming needed). Against the DC list
(1,536 plans) it adds 7-8 and 17-18 and the second 4-9 and 6-10 circuits, and drops 3-24, 8-9, 11-13, 12-13. The AC
planning literature on the same ×3 network builds the same corridors (6-10 ×2, 7-8 ×2-3, 14-16, 16-17, 17-18).
`data/case_b/rts24/ac-probe/backward-ac.csv` and `.log`.

**Decision (29 Oct): the 864-plan list is the RTS-24 instance for both the DC and the AC campaigns**
(`rts24.CANDIDATES`; the DC-pre-screened list is kept as `rts24.CANDIDATES_DC` for the studies built on it, in
`data/case_b/rts24/`). The canonical pipeline writes to `data/case_b/rts24-864/`. The paper's claim is not that the
plans cannot be listed: the shortlist is enumerable so that every method is scored against the exact truth; the
methods (TPM and SAA MILPs) scale with corridors and levels, not plans; and under AC the cost that matters is
evaluating a plan on a day (about 6 s), which makes full-coverage AC truth (864 plans × about 20,000 days, about 3
core-years) unaffordable even for the referee: the AC truth set uses fewer days, as Garver-AC.

**AC truth, stage 2 (30 Oct, fixed before running).** Stage 1 gave every plan 200 nested reference days. The plans on
the AC risk-cost frontier at 200 days (no cheaper plan has a lower failure rate; 17 plans, cost 0-238, rate 31.5% down
to 6.0%: config indices 0,96,128,416,112,100,144,132,420,108,140,236,124,220,252,222,254) are extended to the first 1,000 days of the same order. They decide the AC optimum at
every ε. Plans returned by the AC campaign's decisions whose interval still contains their ε get more days after the
campaign, as Garver-AC. (At 200 days no plan is at or below 5%; the all-projects plan is at 6%, against 2% in the
pre-screen's 300 days.)

**AC truth, stage 3 (30 Oct, fixed before running).** After the AC campaign (fits and MILPs done 30 Oct, 20:03) a first
`ac/campaign.py score` (DC SAA still running) left decisions whose plan's interval contains their ε. Every plan returned
at ε 0.05 or 0.10 with verdict "indistinguishable" and fewer than 1,000 truth days is extended to the first 1,000 days of
the same order: 43 plans (config indices 110,116,126,133,142,148,156,158,159,164,165,172,174,190,191,204,205,223,238,
244,253,255,268,284,285,286,287,412,428,436,444,446,447,476,524,532,540,542,574,828,830,831,860; about 800 x 43
plan-days, about 7 h on 10 cores). ε 0.01 needs none: the best plan's interval (4.0%, 1,000 days) lies above it. Plans
returned only by SAA decisions still to come get the same rule after the DC SAA ends. Scores are then recomputed.

**Stage 3 outcome and AC truth, stage 4 (31 Oct, fixed before running).** After stage 3 the TPM-AC's share safe at
ε 0.10 dips at 200-500 days (0.27, 0.17) because it often returns plan 108 (cost 120): 8.2% on 1,000 days, interval
6.7-10.1%, so "indistinguishable" although very likely feasible and cheaper than the current optimum (plan 140, cost 136,
7.2%). Rule: every returned plan whose verdict is "indistinguishable" and whose upper bound is within 1 point of its ε
goes to the first 2,000 days of the same order: 15 plans (108, 148 at ε 0.10; 159, 191, 223, 254, 255, 286, 287, 446,
447, 542, 574, 830, 831 at ε 0.05, rates 3.7-4.5%; about 3 h on 10 cores). Scores are then recomputed; the optimum
follows the same definition (cheapest plan whose interval lies below ε). Reporting: only 1,000 training days carry AC
labels, so at K = 1,000 every trial trains on the same days (one decision, reported as n = 1) and at K = 500 two trials
share about half their days.

**Stage 4 outcome and AC truth, stage 5 (31 Oct, fixed before running).** On 2,000 days plan 108 fails 9.1% (7.9-10.4%):
a genuine borderline plan, so the ε 0.10 dip at 200-500 days stays and the optimum stays at cost 136. At ε 0.05 eight of
the thirteen plans now lie below 5% (3.6-3.9%) and ε 0.05 becomes feasible under AC (optimum cost 238); only ε 0.01 has
no plan. Stage 5 confirms that optimum: every plan cheaper than 238 with a point rate at or below 5% goes to 2,000 days.
Two plans qualify, 158 and 222 (cost 222, 4.7-4.8% on 1,000 days). Scores are then recomputed.

**Stage 5 outcome, AC labels to 2,000 days and AC truth stage 6 (1 Nov, fixed before running).** On 2,000 days plans
158 and 222 fail 4.6% (3.8-5.6%) and 4.4% (3.6-5.4%): still indistinguishable at ε 0.05, so the AC optima stay
{0.01: none, 0.05: 238, 0.10: 136}. To give K = 500 and 1,000 distinct trials, the AC labels now cover the 2,000-day
training pool (training positions 1,000-1,999 labelled on ciai, job 356883; the first 1,100 days unchanged), and the AC
campaign draws trial t from the same 2,000 days as the DC campaign, so every method of a trial trains on the same days.
The 1,000-day campaign is kept in `ac/campaign-pool1000/`. Stage 6 applies the stage-3 rule to the plans the completed
DC SAA returns: 735 and 863 (6.0%, 3.5-10.2% on 200 days) go to 1,000 days; 4, 16, 20, 32 and 48 are unsafe at every
ε at 200 days (lower bound at least 16.8%) and stay. Plans the refitted TPM-AC returns get the same rule after its
rescore.

**Refit outcome and AC truth, stage 7 (1 Nov, fixed before running).** The refitted AC campaign (630 MILPs, done 17:21)
and the completed DC SAA scored under AC. Stage 6 put 735 and 863 at 4.2% (3.1-5.6%) and 3.7% (2.7-5.1%) on 1,000 days.
Stage 7 applies the stage-3 and stage-4 rules to every decision: (a) returned plans with verdict "indistinguishable" and
fewer than 1,000 truth days go to 1,000 days: 14 plans (109, 111, 134, 141, 180, 206, 237, 430, 460, 525, 543, 716,
766, 862); (b) then returned plans with verdict "indistinguishable" whose upper bound is within 1 point of their ε go to
2,000 days: now 735 and 863 (ε 0.05), plus any plan that (a) puts there. Scores are then recomputed.

**Stage 7 outcome (1 Nov).** (a) put 109, 180 (ε 0.10) and 543, 735, 766, 862, 863 (ε 0.05) within 1 point of ε; on
2,000 days 543, 735, 862 and 863 lie below 5% (3.6-4.0%, upper bounds 4.5-5.0%), 766 stays indistinguishable (4.2%,
3.4-5.1%), 109 and 180 stay indistinguishable at ε 0.10 (9.2%, 9.6%). No returned plan meets either rule any more; the AC
optima stay {0.01: none, 0.05: 238, 0.10: 136}. Final scores in `ac/scores.csv` and `campaign-w10/scores.csv`; results in
`notebooks/case_b_rts24_864.ipynb`.

**AC truth, stage 8 (9 Nov, fixed before running; both transmission cases).** After the re-time was promoted and both AC
campaigns scored under the global protocol (TPM-AC with margin included; `experiments/retime/extensions.py`), the rule of
stages 3-4 applied to every returned plan. RTS-24 AC: 125, 188, 189, 437, 492, 572, 575 to 1,000 days; none to 2,000.
Garver AC: 21101, 30001 to 1,000 days; 12100, 22100, 30000, 30110, 31100, 31110 to 2,000 (`garver_ac/truth_days.csv`).
Scores are then recomputed and the rule applied again to the plans the extension moves.
Stage 8 outcome: Garver AC has no plan left under the rule, its optima are 110 at eps 0.01-0.06 and 80 at 0.07-0.10. In RTS-24 AC plan 575 now has its upper bound within 1 point of eps and goes to 2,000 days.
Plan 575 on 2,000 days: 3.55%. TPM-DC with margin added under AC (9 Nov, the DC margin's plans scored on the AC reference); under the same rule its plans 468, 478, 684, 734 go to 1,000 days.
