# Plan: rewriting the paper's Experiments (28 October 2026)

Model for the section: `notes/experiments.md`. Constraint: 11 pages including references and bios. Work in stages; each stage is
discussed first, then edited (purple `\revised{}`), then the response letter is updated and a language check is run.
Rules: `notes/` is not cited by the paper; the companion SPN-for-SP paper is not cited and everything it contributes is introduced
here as ours, in power-systems vocabulary.

## Decisions

- A global setup subsection, plus a short setup inside each case (A, Garver, RTS-24) to keep continuity.
- The old Fig. 2 is dropped; replacement figures are chosen separately, not one for one.
- Figures and tables are generated imports: `experiments/paper_assets/build.py` reads the frozen outputs the notebooks read and writes
  pgfplots fragments, CSV data and booktabs tables into `paper/assets/`; the paper only has `\input{assets/...}` inside `figure` and `table`
  environments, with the caption in the paper. Generated files carry a "do not edit" header with the source.
- Group cuts and the a posteriori check of the chance constraint are introduced in the Methodology.
- Classifier probes stay out of the paper until the experiments are consolidated.
- RTS-24 under AC waits for its calibration; the rest is consolidated meanwhile.

## Stages

0. Infrastructure, page baseline, and the language agreement (glossary from a scan of the paper).
1. Methodology items the results depend on (cuts, a posteriori verification, RTS-24 failure-weighted loss), with M.
2. Global setup subsection (methods, evaluation protocol, solver budgets; "ground truth" becomes "large-sample reference estimate").
3. Case A (GEP): setup, safety versus K, solve time.
4. Garver (DC and AC).
5. RTS-24 (DC).
6. Cross-case: end-to-end effort table (check first that the timings exist in the run logs), epsilon = 0.01, safety margin (keep or not),
   robustness.
7. Training details: replace the legacy SPFlow text with a compact table of the training policy.
8. Closing passes: language, page budget, response-letter reconciliation (E2, R2-6, R2-9, R3-2, R3-3, R4-2, R2-4, R2-5), removal of
   resolved annotations.

Dependencies: 0 and 1 first; 2 to 5 in order; 6 and 7 after; 1 can run in parallel with 2 if M is available.

## Language glossary (agreed 28 October 2026; the paper presents everything as ours, in power-systems vocabulary)

| Concept | Use | Avoid |
|---|---|---|
| Event we constrain | shortfall: unserved energy (GEP) or shed load (TNEP) above tau times the day's demand | failure, failure day (outage connotation) |
| Adequate outcome | adequate, Y = 1 | reliability or feasibility for the same thing |
| Probability of shortfall | requirement always written P(Y=1 \| x) >= 1 - epsilon (as the paper's equations and Fig. 1; decided 29 Oct); "shortfall probability" in words for its complement, written in full in tables | P(Y=0 \| x) <= epsilon as a second form, risk, violation probability, a new symbol |
| The requirement | chance constraint in the abstract and Introduction, where it is stated as a chance constraint on reliability; the first Methodology subsection bridges it ("the chance constraint represents the prescribed reliability"); from there on, **reliability constraint** for our constraint P(Y=1 \| x) >= 1 - epsilon ("chance-constrained" stays only for the problem class and the literature) | switching names after the bridge; "reliability-constrained" as a title for the problem class (too generic) |
| The level epsilon | tolerated daily shortfall probability; setup subsection states its size relative to utility criteria (pending approval of the sentence) | adequacy violation probability |
| Verdict on a plan | feasible (reference estimate <= epsilon), infeasible (above), undetermined (Wilson interval contains epsilon) | safe, unsafe, compliant, non-compliant, indistinguishable |
| Solver returns nothing | no plan returned, with solver status or limit | no decision |
| The choice x | investment plan, candidate plans; sizing for Case A | design, configuration |
| One simulated day | scenario; K training scenarios | day, realization, sample as synonyms |
| Scenario-based baseline | scenario-based formulation, SAA(K); conservative SAA | GEP10, GEP50 |
| Model class and model | TPM for the approach and Experiments labels; SPN for the circuit and its encoding | alternating freely |
| SPN in the MILP | MILP reformulation of the constraint; encoding of the SPN structure | embedding |
| Evaluating event probabilities | probability evaluation in abstract and Introduction; "inference" only in the Methodology, glossed once | tractable inference throughout |
| "Exact" | only "within the fitted model", only for native evaluation | exact for the MILP or the learned probability |
| Reference | large-sample reference estimate, with Wilson interval | ground truth, truth |
| Cuts | combinatorial cuts, added during branch-and-cut | no-good cuts, lazy callback |
| Training terms | negative log-likelihood, model selection in the text; optimizer and checkpoint only in the training-details table | NLL, checkpoint in the body |
