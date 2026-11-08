# Case Studies draft: overnight summary (2-3 Nov 2026)

First draft of Section IV (`paper/sections/04_case_studies.tex`) and the matching response-letter entries.
Nothing is committed; review with `git diff` in the main repo and in `paper/`.

## Status

- `latexmk` builds `main.pdf` and `response_to_reviewers.pdf` (10 pages) with no errors, no undefined references or
  citations, and no overfull boxes.
- **Page count: 13 pages, the last nearly full (bios), about 12.9 pages: about 0.4 page over 11 + 1.5.** The
  committed paper was 10 pages.
- **Section IV takes about 4.4 pages** (middle of p. 6 to the middle of p. 10), meeting the ~4.5-page target. The two
  budgets conflict: the rest of the paper takes about 8.5 pages (Sections I-III still carry legacy text), so 4.5
  pages of Section IV make about 13 pages. Section IV reaches its target with substantive content (Garver
  robustness checks, the C = 512 trade-off). **Decided 3 Nov: keep Section IV at about 4.4 pages and accept about
  12.9 pages until Sections I-III are trimmed in their own stages.** If space is needed sooner, the first
  candidates to cut are the IV-D robustness paragraph and the capacity paragraph in IV-H.
- To fit, the prose is tight, Table I is in small type and the diagrams are compact. All six tables and every
  figure panel are in.
- Every figure and table was checked in the final rendered PDF: Fig. 2-7, Tables I-VI. Fig. 5 (heatmap, added 3 Nov) adds about 0.35 page; the redrawn Fig. 2 brings the paper to 14 pages. The last text additions moved no float.
- One `\actionnote` remains in Section IV: simulation rates in the effort table (see Open items).

## Judgment calls to review

0. **Solar-storage GEP shown at x1,000 (MW/MWh), 3 Nov, at the supervisor's request.** Table I, Fig. 2(a), Fig. 5 and
   IV-C now give load, PV (0.4 MW units), storage (5 MWh batteries), the import limit (3 MW) and costs (10^6 US$)
   scaled x1,000 from the single-household model. Every shortfall probability and plan choice is unchanged, since the
   scaling is uniform. Table I says "1,000 identical households": these homes are perfectly correlated copies, not a
   measured community, whose aggregate load would be smoother. No response-letter entry yet; the original submission
   presented one household, so a reviewer may notice the change.

1. **RTS-24 uses the 864-plan instance, for both DC and AC.** The skeleton still says 1,536 plans and DC only. The
   864-plan instance is the decided one (design note, 29 Oct), and its DC and AC campaigns and AC reference are final
   (stage 7, 1 Nov). The 1,536-plan list appears only in the w = 0 vs 10 ablation, labelled "an earlier list of 1,536
   plans from a DC pre-screen". That ablation was never rerun on the 864-plan instance: `rts24-864/campaign` also
   holds w = 10 fits.
2. **One three-way verdict in every system.** The solar-storage and Garver notebooks score "safe" as reference
   point estimate <= eps. The paper's protocol (and the RTS-24 notebook) uses the Wilson interval:
   feasible / infeasible / undetermined. I re-scored every decision of all three systems with the interval rule
   (`experiments/paper_assets/results.py`). The optimum is the cheapest plan whose interval lies below eps; for the
   solar-storage and Garver systems the optima are unchanged. Shares and McNemar counts therefore differ from the
   notebooks: e.g. Garver eps 0.10 paired TPM vs SAA is now 4 vs 0 on the K 50-1,000 grid, against the notebook's
   17 vs 1 over K 10-1,000.
3. **Reported grid: K 50-1,000** (protocol of 29 Oct). The Garver AC results are pooled over K 50-500, the sizes
   that campaign ran.
4. **RTS-24 DC scores were regenerated.** `data/case_b/rts24-864/campaign-w10/scores.csv` was missing: it had been
   written by a worktree that no longer exists. I reran `W=10 experiments/rts24/campaign.py score` (it reads the
   frozen solve files only), and its table matches the notebook and the log exactly.
5. **RTS-24 reliability margin included.** The margin run on the 864-plan instance (another session) finished at
   23:45 on 2 Nov, and `data/margin/rts24-864.csv` is used.
6. **The solar-storage conservative SAA is not pending.** It exists (10 trials per K, `conservative_saa.csv`), so
   the skeleton's "pending" is resolved.
7. **The C = 128 vs 512 statement** uses the 30-trial check at K = 2,000 (`case_a_results.ipynb`, cell 27):
   0.0121 vs 0.0106. It states the error floor and the MILP-size trade-off only.
8. **Kept out of the paper:** the propagated encoding-error bound (`approximation_and_effort.ipynb` §6). It comes
   from the companion paper's appendix, so it isn't mentioned.
9. **Discussion:** discriminative surrogates and the sparse-labels policy are mentioned only as "preliminary
   tests", as the skeleton says.

## What was written, subsection by subsection

- **IV-A Test Systems and Setup:**
  - Fig. 2: three TikZ single-line diagrams (IEC-style symbols in `assets/style.tex`; redrawn 3 Nov, now about a third of a page).
  - Table I: test systems.
  - Text: test systems, scenario and shortfall definition, the four methods (margin definition moved to III-F),
    evaluation protocol (three-way verdict, optimum, correct "no plan" at RTS-24 eps 0.01), budgets and trials,
    model and training objective.
  - Table II: training policy.
- **IV-B Accuracy:**
  - Fig. 3: model error vs K.
  - Capacity: C = 128 vs 512.
  - Table III: encoding error, size and solve time.
  - Verification: MILP plan equals native-SPN enumeration in 2,429 of 2,430 solves.
- **IV-C Solar-storage:**
  - Fig. 4 (top row) and Table IV.
  - Flat-boundary explanation; TPM ahead at eps 0.05; SAA catches up at 0.10.
  - eps 0.01: the TPM returns no plan but is always feasible when it returns one.
  - Conservative SAA is the strongest baseline; "scenario-based methods are adequate here".
- **IV-D Garver:** (added: robustness checks, i.e. reference without training scenarios, tau 0.5% and 2%, trial overlap, undetermined verdicts; source `notebooks/case_b_robustness.ipynb` cells 3, 6, 12, 15)
- **IV-D Garver (as before):**
  - DC: all methods feasible where they solve; SAA reaches the time limit from K = 500; SAA is ahead at eps 0.01.
  - AC: Fig. 6 and Table V; the eps 0.03-0.05 window.
- **IV-E RTS-24:**
  - DC: the TPM is the only method returning plans from K = 500; conservative SAA is ahead at K 100-200; eps 0.01
    has no feasible plan.
  - w ablation (1,536-plan record).
  - AC: TPM-AC 55% vs 7-31% at eps 0.10.
- **IV-F Reliability margin:** cross-system comparison with conservative SAA (Table IV rows).
- **IV-G Computational effort:**
  - Fig. 7: scaling, now with RTS-24.
  - Table VI: effort.
  - Hardware.
- **IV-H Discussion:** (added: C = 512 near-tie effect; source `case_a_results.ipynb` cells 26-27)
- **IV-H Discussion (as before):**
  - eps 0.01 is data-limited for every method.
  - Enumeration and grid-search SAA (R4-2).
  - Joint likelihood vs discriminative surrogates; no DRO guarantee.
  - AC scope; adequacy-only TNEP.
  - Replaces the old Limitations paragraph; the commented-out DRO paragraph is kept as a comment.

## Figures and tables added (message of each)

| Float | File | Message |
|---|---|---|
| Fig. 2 | `assets/diag_solar.tex`, `diag_garver.tex`, `diag_rts24.tex` (hand-written TikZ) | Single-line diagrams of the three systems (busbars, generator, load, transformer, PV, battery, converter and grid symbols), decisions and candidate corridors in blue |
| Table I | inline in the section | One column per system: system, decisions, plans and cost, uncertainty data, scenario blocks, operation, pools, optima per eps (DC and AC) |
| Fig. 3 | `assets/fig_error.tex` | Model error falls with K in all systems and is about as large as eps 0.01 |
| Table III | `assets/tab_encoding.tex` | 9-point PWL error 0.003-0.004; max-only overestimates; points add constraints, not binaries |
| Fig. 5 | `assets/fig_gep_grid.tex` (added 3 Nov at the supervisor's request) | Solar-storage reference shortfall probability over the 225 plans with the eps boundaries and optima: the boundary is flat, so small errors move the plan |
| Fig. 4 | `assets/fig_feasible.tex` (figure*, 3x3) | Share feasible vs K, four methods, per system and eps |
| Table IV | `assets/tab_decisions.tex` (table*) | Pooled feasible share, no-plan share, median premium |
| Fig. 6 | `assets/fig_garver_ac.tex` | AC raises every plan's shortfall probability; in the window eps 0.03-0.05 only TPM-AC stays feasible |
| Table V | `assets/tab_ac.tex` | AC verdicts for Garver and RTS-24, including undetermined |
| Fig. 7 | `assets/fig_scaling.tex` (regenerated, RTS-24 added) | TPM size and time flat; SAA grows linearly and reaches the limit |
| Table VI | `assets/tab_effort.tex` | Simulation per scenario, fit, MILP and SAA times |

Pipeline: `experiments/paper_assets/scaling.py` (RTS-24 paths now point to `rts24-864`), then the new
`experiments/paper_assets/results.py`, then `experiments/paper_assets/build.py` (new builders). Generated files carry
the do-not-edit header. Styles added to `paper/assets/style.tex`: `tpmdc` and `paperaxis short`. `main.tex` loads
the pgfplots `groupplots` library.

## Source of every number in Section IV

All aggregated CSVs are in `paper/assets/data/` and are written by `results.py` from the frozen outputs listed.

| Numbers | Source |
|---|---|
| Feasible / no-plan / premium shares, per K and pooled (IV-C to IV-F, Fig. 4, Table IV) | `decision_summary.csv`, `decision_pooled.csv` (columns `feasible`, `no_plan`, `premium_feasible`), from `data/fits/sweep-6h-k128-pool10k/evaluation.csv` and `conservative_saa.csv`, `data/case_b/campaign/evaluation.csv`, `data/case_b/conservative_saa.csv`, `data/case_b/rts24-864/campaign-w10/scores.csv`, `data/margin/{a,b,rts24-864}.csv`; references `data/studies/reference_summary.csv`, `data/case_b/reference_summary.csv`, `data/case_b/rts24-864/truth_summary.csv` |
| Paired counts and McNemar p (45 vs 2; 13 vs 9; 30 vs 11; 11 vs 2; 12 vs 2; 15 vs 4; 29 vs 6) | `paired.csv` (`only_a`, `only_b`, `p_value`) |
| Model error 0.036 / 0.044 / 0.038 -> 0.015 / 0.022 / 0.015; worst trial 0.074 / 0.154 / 0.193; 0.012 at K 2,000 | `model_error.csv` (`mean`, `max`), from `evaluation.csv` `ref_mae` (solar-storage) and `risk.csv` per fit (Garver, RTS-24) |
| C = 512: 0.0106 (rounded to 0.011), 0.0101 vs 0.0055, 1,054 vs 286 binaries, median 18 s with cuts, all at limit without | `notebooks/case_a_results.ipynb` cells 24 and 27 |
| Encoding errors, constraints, solve times, log ratios +0.84 / +0.49; relative error near eps 2.3% / 2.1% | `encoding.csv` (`abs_error`, `rel_error_near_eps` over native probabilities 0.005-0.2, `log_ratio`, `constraints`, `solve_median_s`), from `data/experiments/encoding/` |
| Max-only finds a plan at eps 0.01 in 4% of solar-storage fits | `approximation_and_effort.ipynb` cell 7 (`decided` 0.044) |
| 2,429 of 2,430 MILP = enumeration | computed from the `milp`/`enumerated` fields of every `milp-eps*.json` in the four canonical campaigns (relative tolerance 1e-6); the exception is `rts24-864/campaign-w10/days-50/trial-18/milp-eps0.05.json` (status 9) |
| Solar-storage optimum 0.0974 (0.0956-0.0993); "0.004 per five PV units" | `reference_summary.csv`; `case_a_results.ipynb` cell 17 |
| SAA = exact SAA optimum in 462 solves; at most one of 885 verdicts changed by the tie-break | `case_a_results.ipynb` cell 21; `notes/experiments.md` §1.2 |
| Garver optimum 0.026; SAA 72 s / 47 min | `reference_summary.csv` (`p` 0.0255); `effort.csv` (`saa_s`) |
| Garver AC: 0.025 / 0.058 (0.053-0.064); TPM-DC 77/45/20%, TPM-AC 94/93/71%, SAA-DC 7%; 88-95%; 59% no plan | `garver_ac_plans.csv`, `garver_ac_pooled.csv` (from `data/case_b/ac/plans/*.csv` and `ac/eps_sweep_scores.csv`); `garver_ac_optima.csv` for Table I |
| RTS-24 DC optima 120 / 170 / none; lowest 0.017 (0.014-0.020); 92 and 80 plans within 0.01 of eps | `truth_summary.csv` |
| RTS-24 AC optima 136 / 238; 0.036; TPM-AC 55% / 15%, etc. | `case_b_rts24_864.ipynb` cells 1 and 3; `rts_ac_pooled.csv` (from `rts24-864/ac/scores.csv`) |
| AC reference rules, "several seconds per plan and scenario" | `notes/case_b_rts24_design.md` (AC truth stages 1-7; 4 s per day-plan), `notes/experiments.md` §5.1 (6-8 s) |
| w ablation: 0.021, 0.019 / 0.018, 0.019 / 0.013 / 0.010, 33.89 / 33.44, 50% -> 93% | `notes/experiments.md` §4.2 and §4.4 (1,536-plan record) |
| Constraints 5,169 / 9,831 / 14,493; 1.1 M and 2.4 M; TPM 5-23 s | `scaling.csv` |
| Effort: fit 21 / 51 / 463 s, MILP 5 / 18 / 13 s, SAA 2 / 22 / 451, 72 / 2,802 / limit, 691 / limit / limit | `effort.csv` (`fit_s`, `tpm_milp_s`, `saa_s`), from `fit.json` and the solve JSONs |
| Simulation 0.17 s, 0.96 s per scenario | `approximation_and_effort.ipynb` cell 11 (0.74 ms per day-design and 0.96 s per day, on 10 cores) |
| Simulation 22 s per scenario (RTS-24) | 864 x 26 ms, `notes/case_b_rts24_design.md` (calibration outcome, "direct LP about 26 ms per day"); **to confirm** |
| Table I system data | `notes/experiments.md` §§1-5, `notes/case_a_instance.md`, `src/tpm_for_investment_planning/case_b/{garver,rts24}.py`, `case_a_results.ipynb` header (119 homes) |
| Table II | `notes/experiments.md` §0.2 |
| Hardware | `notes/experiments.md` §0.5 |

## Edits outside Section IV

- `paper/sections/03_methodology.tex`:
  - `\label{sc:tpm}` on III-C, `\label{sc:formulation_size}` on III-G.
  - III-F Reliability Margin: `\label{sc:margin}`, new text in `\revised{}` (definition moved from IV-A, as the
    skeleton says); its skeleton actionnote removed.
  - III-G: the sentence "Fig. scaling shows the consequence..." moved to IV-G. The III-G actionnote is still
    there; only its "move the sentence" part is now done.
- `paper/main.tex`: `\usepgfplotslibrary{groupplots}`.
- `paper/assets/style.tex`: `tpmdc`, `paperaxis short` styles.
- `paper/response_to_reviewers.tex`:
  - Rewrote E2, E3, R1-2, R1-3, R1-4, R2-3 to R2-9, R3-2, R3-3, R3-4, R4-2 to R4-5 and A1; added a line to A2.
  - Renamed sections: Experimental Results -> Case Studies; Computational Scaling -> Formulation Size and Number of
    Scenarios.
  - The remaining pendings belong to M/JM (encoding, bounds) and to the Conclusion.
- `data/case_b/rts24-864/campaign-w10/scores.csv` regenerated (judgment call 4).
- Not touched: `notes/paper_structure.md`, `references.bib`, Sections I, II and V.

## Open items

- **Effort table:**
  - The RTS-24 DC simulation rate (26 ms per plan-scenario) comes from the calibration probe; the pool logs record
    no timings.
  - The AC labelling time is not recorded per run.
  - The `\actionnote` in IV-G says this.
- **Page balance (decided 3 Nov):** keep Section IV at about 4.4 pages and accept about 12.9 pages (about 0.4 over 11 + 1.5) until Sections I-III are trimmed in their own stages.
- **Skeleton out of date:** `notes/paper_structure.md` still says RTS-24 is 1,536 plans and DC only. I didn't edit
  it (your uncommitted work).
- **Garver AC SAA-DC:** only eps 0.01 / 0.05 / 0.10 exist, so Fig. 5 shows three markers.
- **Undefined verdicts under the AC reference in RTS-24 are frequent** (19-59%), so the shares are lower bounds.
  The text says so.

## Missing references (not in `references.bib`; marked with `% REF:` comments in the section)

- Garver six-bus test data: R. Romero, A. Monticelli, A. Garcia, S. Haffner, "Test systems and mathematical models
  for transmission network expansion planning," IEE Proc. Gener. Transm. Distrib. 149(1), 2002.
  https://doi.org/10.1049/ip-gtd:20020026
- L. L. Garver, "Transmission network estimation using linear programming," IEEE Trans. PAS 89(7), 1970.
  https://doi.org/10.1109/TPAS.1970.292825
- IEEE RTS Task Force, "IEEE Reliability Test System," IEEE Trans. PAS 98(6), 1979.
  https://doi.org/10.1109/TPAS.1979.319398
- PVGIS: T. Huld, R. Müller, A. Gambardella, "A new solar radiation database for estimating PV performance in
  Europe and Africa," Solar Energy 86(6), 2012. https://doi.org/10.1016/j.solener.2012.03.006
- MATPOWER (PYPOWER's origin): R. D. Zimmerman et al., IEEE Trans. Power Syst. 26(1), 2011.
  https://doi.org/10.1109/TPWRS.2010.2051168
- Ipopt: A. Wächter, L. T. Biegler, Math. Program. 106, 2006. https://doi.org/10.1007/s10107-004-0559-y
- Wilson interval: E. B. Wilson, JASA 22(158), 1927. https://doi.org/10.1080/01621459.1927.10502953
- McNemar test: Q. McNemar, Psychometrika 12(2), 1947. https://doi.org/10.1007/BF02295996
- Adam: D. P. Kingma, J. Ba, arXiv:1412.6980. https://doi.org/10.48550/arXiv.1412.6980
- Disjunctive TNEP big-M: S. Binato, M. V. F. Pereira, S. Granville, IEEE Trans. Power Syst. 16(2), 2001.
  https://doi.org/10.1109/59.932287
- Pecan Street Dataport (119 homes): https://www.pecanstreet.org/dataport/

## Environment note

The server's root disk (`/`, which holds `/tmp`) was full overnight: 17 MB free of 879 GB. My scratch files were
under 1 MB. I rendered pages in `/home/nicolas.avila/claude-render` (removed at the end). Your running capacity job
and anything else writing to `/tmp` may be affected.
