# Paper structure, rules and glossary (ground truth; 30 October 2026)

How the revised paper is organized, why, and in which words. Replaces the experiments-only plan of 28 October.
Detailed model for the Case Studies: `notes/experiments.md`.

## Rules

- Constraint: 11 pages including references and bios.
- Work in stages; each stage is discussed first, then edited (purple `\revised{}`), then the response letter is
  updated and a language check is run.
- `notes/` is not cited by the paper. The companion SPN-for-SP paper is not cited; everything it contributes is
  introduced here as ours, in power-systems vocabulary.
- Headings follow TPWRS usage (Problem Formulation, Proposed Methodology, Case Studies), in Title Case; American
  spelling (labeled, modeling).
- Each item is stated once, in the section where the reader first needs it: the problem in II, the method in III,
  results only in IV.

## Structure

The paper reads as: what we solve (II) → how we solve it (III) → whether it works and at what cost (IV). The
submitted draft broke this order (problem stated three times, pipeline described after the encoding, results inside
the Methodology), which is behind most of the E3, E2 and R1-2 comments.

### Nomenclature

Standard in TPWRS; update it to the method.
- Keep: x, Y, ξ, ε, τ, K, C, C^inv, SPN graph symbols.
- Add: z_{d,ℓ} (level selectors), δ (raised limit), piecewise-curve points, validation-scenario count.
- Drop: m_{a,n}, T^LL (if the max encoding becomes a remark), C^total, and G(x, ξ) if II-B defines Y directly.

### I. Introduction

Largely revised (E1, R2-2, R2-3, R1-1); the contributions must match what the paper now shows.
- Contributions:
  1. The reliability constraint as a conditional probability P(Y=1|x) from a learned joint model of plans,
     uncertainty and outcomes; probability evaluation exact within the fitted model.
  2. A MILP reformulation of that constraint (piecewise-linear log-sum-exp) with a posteriori verification and
     combinatorial cuts, so every returned plan satisfies the reliability constraint under the native SPN.
  3. A reliability margin that validates the plan on independent scenarios, as conservative SAA does.
  4. An evaluation on three test systems (solar–storage GEP, Garver TNEP under DC and AC, RTS-24 TNEP) against
     SAA(K) and conservative SAA, scored on a large-sample reference estimate: feasibility, investment cost,
     computational effort.
- The A1 sentence (no DRO guarantee without an ambiguity-set layer).
- Remove the R2-2/R2-3 research note (resolved by the pipeline-agnostic statement and the Limitations sentence).

### II. Problem Formulation

Merges the Preliminaries and Methodology III-A into the only problem statement. Removes two flaws of the old
Preliminaries: ξ_t listed operational decisions as uncertainty, and eq. (3) was not the SAA we compare against.
Defining SAA here gives the scaling argument (III-F) and the baselines (IV-A) one place to point to.

- **A. Investment Plans and Scenarios.** Plan x = (x_1, …, x_D) ∈ 𝒳 = 𝒳_1 × … × 𝒳_D, each 𝒳_d finite (no one-hot z
  here; z is introduced in III-C); planning constraints g(x) = 0, h(x) ≤ 0. A scenario is a realization of the
  uncertain inputs over an operating period of T steps (the period is set in IV-A). Operation is not part of ξ: the
  operating outcome (C^op and energy not served Δ relative to demand D) follows from plan and scenario. Ends with the
  generic expansion problem: min C^inv + E[C^op] s.t. Δ(x, ξ) = 0 for every ξ, g, h (agreed 2 Nov).
- **B. Inadequacy Event and Reliability Constraint.** Relaxes the generic problem: serving demand in every scenario
  is costly, so a chance constraint (literature); Y = 1 (adequate) unless Δ exceeds τ of the demand; at most ε
  inadequacy probability. Then the problem studied, written once: investment cost only, operation entering through
  the inadequacy event (A2). No separate chance-constrained problem with C^op (it only repeated the studied one).
  This is the bridge from "chance constraint" to "reliability constraint".
- **C. Scenario-Based Formulation.** SAA(K): the K scenarios, one copy of the operation each, a binary z_k,
  Σ z_k ≤ ⌊εK⌋. Its size grows with K: the reference approach and the source of the scaling issue.

### III. Proposed Methodology

Starts from the overview, then follows Fig. 1's stages: data (B), model (C), MILP (D), safeguards (E, F),
formulation size (G). No results here; the scaling figure moves to IV-G.

- **Lead paragraph (no heading; decided 7 Nov).** Fig. 1 and one paragraph on its six stages. The pipeline needs any model of P(Y=1|x) that admits
  a MILP encoding; the TPM is our choice (R2-2). Delete the "three layers" text; fix the Fig. 1 caption wording
  ("design" → "plan", "adequacy queries/requirement").
- **A. Labeled Scenarios from a Simulator.** f(x, ξ) → y; plans drawn uniformly from 𝒳, independently of the
  scenario; full coverage (every scenario under every plan, N = K|𝒳|) is the special case used in the case studies,
  not a requirement of the method (8 Nov); uncertainty can be aggregated over blocks of the operating period, with the resolution argued as a modeling choice (no number of blocks here, it brings back the day); IV-A states only the choice (four 6-hour blocks, Table I row); no sensitivity study in the paper. Evidence kept for a rebuttal: solar-storage screen in notebooks/case_a_results.ipynb, cells 7-8 and 29 (6 h error 0.011 vs 0.017 / 0.047 / 0.096 at 4 h / 2 h / hourly, 2,000 scenarios; daily totals 0.006 but feasible in 43-67% vs 70-87% at eps 0.05); Garver and RTS-24 not screened (8 Nov). Case-specific simulators go in Table I
  (R4-5). Only the adequacy label of each simulation is needed, so the operation model can be any simulator,
  including an AC optimal power flow; use the acronym ACOPF, defined in the Introduction (Ghaddar and Jabr), for the AC labels of Garver and RTS-24 here and in IV (moved here from II-C, 2 Nov: II-C ends with SAA's limitation, no forward
  reference).
- **B. Tractable Probabilistic Model of the Adequate Outcome.** Compressed SPN definition (leaf, product, sum;
  decomposability, smoothness), about half of the current text. The model used: a mixture of C components,
  categorical leaves for plan levels and label, Gaussian leaves for the uncertainty blocks.
  P(Y=1|x) = TPM(x, y=1)/TPM(x), ξ integrated out exactly; fitted denominator kept, since the same circuit gives a true conditional in [0,1] and TPM(x, y=1)/p_X(x) can exceed one (R4-1 iii; taken over from JM, 9 Nov; no known-denominator run). θ = mixture weights and leaf parameters (add to Nomenclature). Training
  objective NLL(x, Y, ξ) + λ·NLL(Y|x): λ = 0 the joint likelihood, λ > 0 when many plans lie near ε (RTS-24,
  λ = 10). Model selection on a validation set of scenarios; optimizer details go in Table II.
- **C. MILP Reformulation of the Reliability Constraint** (M). Log-ratio form; each log-probability a log-sum-exp
  over components, encoded as max + log Σ exp(· − max) with piecewise-linear exp and log curves. The max-only
  encoding as a remark with max ≤ LSE ≤ max + log d (R4-1 i). The adequacy and inadequacy forms are equivalent, stated
  once. Formulation size (variables, binaries, constraints) as a function of C, decisions and levels, and curve
  points (R1-2, R1-3).
- **D. A Posteriori Verification and Combinatorial Cuts.** The existing subsection (raised limit δ, native-SPN
  verification, group cuts, presolve off), plus the tie-break (equal cost → lowest native inadequacy probability).
  The claim "same plan as enumeration with the native SPN" is supported in IV-B.
- **E. Reliability Margin.** Why: verification removes the encoding error, not the model error, so a plan accepted
  by the model can be infeasible against the reference. What: solve at α ∈ {ε/4, ε/2, ε}, simulate each plan on K
  validation scenarios, keep the cheapest with a inadequacy rate ≤ ε. Same recipe and extra data (2K scenarios) as
  conservative SAA, so the comparison is fair.
- **F. Formulation Size and Number of Scenarios.** The argument only: for a fixed architecture the MILP size is set
  by C and the candidate plans, not by K; a larger C enlarges it; simulation and fitting grow with K but are paid once,
  offline (R1-2, R3-3). State the contrast with II-C: the TPM formulation replaces SAA's K copies of the operation
  with a learned model of P(Y=1|x); add this to the R1-2 and R3-3 location lines when written.

### IV. Case Studies

One setup subsection and one table for the three test systems avoid repeating the protocol per case and help the page
limit. The error analysis (B) comes before the decision results because it explains them (infeasible plans, the
difficulty at ε = 0.01) and answers the E3 group in one place. One subsection per test system then reports decision
quality against K, in increasing size: statistics in a controlled case (C), network and AC physics (D), scale (E).
Cross-case results (F, G) and the Discussion (H) close the section.

- **A. Test Systems and Setup.**
  - Table I, test systems (one column each): candidate plans and count, cost data, uncertainty data, operation model,
    τ, training and validation pools, reference size, optimal cost per ε.
  - Methods compared: TPM, TPM with reliability margin, SAA(K), conservative SAA (current text, shortened).
  - Evaluation protocol (current text): large-sample reference estimate with Wilson interval (R2-7); verdicts feasible,
    infeasible, undetermined; K ∈ {50, 100, 200, 500, 1,000}, ε ∈ {0.01, 0.05, 0.10}; trials; McNemar.
  - Budgets: TPM 10 min and 3 threads, SAA 1 h and 9 threads.
  - Table II, training policy: initialization, optimizer, updates, batch, width floors, checkpoint selection, C.
- **B. Accuracy of the Learned Reliability Constraint.** Model error: error of the learned inadequacy probability
  against the reference as a function of K, per system (R2-4, R2-8). Encoding error: exact vs max vs 3/5/9/17 curve
  points, error near ε, MILP size and solve time per encoding, MILP plan vs enumeration; evidence for III-C and III-D
  (E3, R3-4, R1-3, R4-1). Source: `notebooks/approximation_and_effort.ipynb`, `data/experiments/encoding`.
- **C. Solar–Storage Generation Expansion Planning.** 225 plans, enumerable. Figure: share feasible against K per ε
  for the four methods; table: cost premium of feasible plans and share with no plan returned. Messages: TPM more
  often feasible with scarce data at ε 0.05; returns no plan more often at ε 0.01; SAA stays solvable and catches up
  (a case where scenario-based methods are adequate; say so). Source: `notebooks/case_a_results.ipynb`.
- **D. Garver Transmission Network Expansion Planning.** DC: same figure and table; above about 200–500 scenarios
  only the TPM returns plans. AC: the window (ε 0.03–0.05) where the DC optimum is infeasible under AC; the TPM trained
  on AC labels stays feasible, the TPM on DC labels and SAA do not; the model takes its physics from the simulator's
  labels, which SAA cannot embed; caveat one small network (R2-6, R2-9, R4-2). Sources:
  `notebooks/case_b_results.ipynb`, `notebooks/case_b_ac.ipynb`, `notebooks/case_b_robustness.ipynb`.
- **E. RTS-24 Transmission Network Expansion Planning.** 1,536 plans, many near ε. From 500 scenarios the TPM is
  feasible at a median premium near 0% while SAA and conservative SAA return no plan; short ablation of the weighted
  training term (λ = 0 vs 10) (R3-3). Source: `notebooks/case_b_rts24.ipynb`.
- **F. Reliability Margin Across Test Systems.** One table: share feasible and cost premium for TPM, TPM with margin
  and conservative SAA at ε 0.05 and 0.10. Message: with the same 2K scenarios the TPM with margin is the most often
  feasible method and the only one still returning plans at large K (R4-3). Source: `notes/experiments.md` §6.
- **G. Computational Effort.** The scaling figure (moved from III); end-to-end effort table per system: simulation,
  fitting and model selection, MILP construction and solve, SAA build and solve, validation simulations of both
  validated methods; hardware stated here (R1-2, R2-5, R3-3).
- **H. Discussion.** ε = 0.01 limited by data for every method (SAA cannot resolve probabilities below 1/K; the TPM's
  error is about as large as ε); candidate plans enumerated (cuts and verification apply to a few thousand plans);
  joint likelihood spends capacity on ξ, discriminative surrogates fit the same pipeline with comparable accuracy in
  preliminary tests; no DRO guarantee; AC evidence limited to Garver; TNEP reduced to adequacy (energy not served),
  without congestion or operating cost and without N-1 security. Replaces the current Limitations section.
  Enumeration with labels: under full coverage every training scenario is simulated under every plan, so SAA would need
  no operation variables (count the scenarios in which each plan is adequate, pick the cheapest inadequate in at most floor(eps K) of them),
  essentially the grid search of R4-2. State why the comparison uses the standard SAA (it does not assume the plans can
  be enumerated and simulated; its operation variables encode the physics as MILP constraints) and what such an
  enumeration gives in our small test systems (225, 96, 1,536 plans); the consolidation probes found that, with sparse
  labels, restricting the optimizer to simulated plans was the most often feasible policy.

### V. Conclusion

Written last, from the frozen tables: exact within the fitted SPN, approximate in the MILP with measured error;
investment-only objective; one sentence per test system; "scalable" and "competitive" limited to the tested ranges and
baselines (E1, E2, E3, R4-1).

## Decisions

- One setup subsection (IV-A) with Table I for the test systems; per-system subsections keep only what is specific.
- The old Fig. 2 is dropped; replacement figures are chosen separately, not one for one.
- Figures and tables are generated imports: `experiments/paper_assets/build.py` reads the frozen outputs the
  notebooks read and writes pgfplots fragments, CSV data and booktabs tables into `paper/assets/`; the paper only has
  `\input{assets/...}` inside `figure` and `table` environments, with the caption in the paper. Generated files carry a
  "do not edit" header with the source.
- Combinatorial cuts and the a posteriori verification are introduced in the Methodology (III-D).
- Classifier probes stay out of the paper until the experiments are consolidated.
- RTS-24 under AC waits for its calibration; the rest is consolidated meanwhile.
- Renaming sections (Experimental Results → Case Studies, Methodology → Proposed Methodology) requires updating the
  section references in `paper/response_to_reviewers.tex`.

## Stages

0. Infrastructure, page baseline, and the language agreement (glossary below).
1. Problem Formulation (II): merge Preliminaries and Methodology III-A.
2. Methodology items the results depend on (III-A to III-F: encoding rewrite with M, denominator with JM, cuts and
   verification, reliability margin, RTS-24 weighted loss).
3. Test Systems and Setup (IV-A, Tables I and II).
4. Accuracy of the learned reliability constraint (IV-B).
5. Solar–storage GEP (IV-C).
6. Garver, DC and AC (IV-D).
7. RTS-24, DC (IV-E).
8. Cross-case: reliability margin (IV-F), computational effort (IV-G; check first that the timings exist in the run
   logs), Discussion (IV-H).
9. Introduction contributions and Conclusion.
10. Closing passes: language, page budget, response-letter reconciliation, removal of resolved annotations.

Dependencies: 0 first; 1 and 2 before 3; 3 to 7 in order; 8 after; 9 last. Stage 2 can run in parallel with 3 if
M and JM are available.

## Open items

| Item | Feeds | Owner |
|---|---|---|
| Encoding rewrite and size formulas | III-C | M |
| Conservative SAA for the solar–storage system | IV-C, IV-F | runs |
| End-to-end effort table | IV-G | build from run logs |
| Model error per K tabulated for all three systems | IV-B | check `approximation_and_effort.ipynb` |

## Language glossary (agreed 28 October 2026; the paper presents everything as ours, in power-systems vocabulary)

| Concept | Use | Avoid |
|---|---|---|
| Event we constrain | inadequacy: energy not served above tau times the demand over the period; a property of a plan in a scenario ("the plan is inadequate in the scenario"), never of a scenario alone (agreed 2 Nov). One word only: "inadequacy"/"inadequate", and "adequacy"/"adequate" for the complement (meeting decision, 7 Nov; replaces "shortfall") | failure, failure day (outage connotation); "shortfall" in any form; "inadequate scenario", "adequate scenario" |
| Adequate outcome | adequate, Y = 1; the plan is adequate in a scenario | reliability or feasibility for the same thing; "adequate scenario" |
| Probability of inadequacy | requirement always written P(Y=1 \| x) >= 1 - epsilon (as the paper's equations and Fig. 1; decided 29 Oct); "inadequacy probability" in words for its complement, written in full in tables | P(Y=0 \| x) <= epsilon as a second form, risk, violation probability, a new symbol |
| Chance constraints in the literature | neutral wording ("the probabilities of constrained events"), since other works constrain their own events (7 Nov) | violation probability or inadequacy probability attributed to other works |
| The requirement | chance constraint in the abstract and Introduction, where it is stated as a chance constraint on reliability; Problem Formulation II-B bridges it (the problem class "commonly posed as a chance-constrained problem", then the studied problem introduced "with ... a reliability constraint"); from there on, **reliability constraint** for our constraint P(Y=1 \| x) >= 1 - epsilon ("chance-constrained" stays only for the problem class and the literature) | switching names after the bridge; "reliability-constrained" as a title for the problem class (too generic) |
| The level epsilon | tolerated inadequacy probability (no "daily" in II/III); setup subsection states its size relative to utility criteria (pending approval of the sentence) | adequacy violation probability |
| Verdict on a plan | feasible (reference estimate <= epsilon), infeasible (above), undetermined (Wilson interval contains epsilon); reserved for the verdict against the reference | safe, unsafe, compliant, non-compliant, indistinguishable; "feasible under the model" (say "satisfies the reliability constraint under the native SPN") |
| Solver returns nothing | no plan returned, with solver status or limit | no decision |
| The choice x | investment plan, candidate plans; sizing for the solar–storage system | design, configuration |
| One simulated day | scenario; K training scenarios ("one simulated day" only in the definition) | day, realization, sample as synonyms |
| Test systems | solar–storage GEP, Garver TNEP, RTS-24 TNEP | Case A, Case B (internal names) |
| Scenario-based baseline | scenario-based formulation, SAA(K); conservative SAA | GEP10, GEP50 |
| Model class and model | TPM for the approach and Case Studies labels; SPN for the circuit and its encoding | alternating freely |
| SPN in the MILP | MILP reformulation of the constraint; encoding of the SPN structure | embedding |
| Evaluating event probabilities | probability evaluation in abstract and Introduction; "inference" only in the Methodology, glossed once | tractable inference throughout |
| "Exact" | only "within the fitted model", only for native evaluation | exact for the MILP or the learned probability |
| Reference | large-sample reference estimate, with Wilson interval | ground truth, truth |
| Cuts | combinatorial cuts, added during branch-and-cut | no-good cuts, lazy callback |
| Model size and K | formulation size set by C and the candidate plans, not by K, for a fixed architecture | independent of K, scenario independence |
| Training terms | negative log-likelihood, model selection in the text; optimizer and checkpoint only in the training-policy table | NLL, checkpoint in the body |
