# Drafts for review (10 Nov 2026): encoding paragraph and runtime accounting

Both replace the remaining red author notes in Section IV. Not yet in `paper/`: they wait for review and for two runs.

Runs these drafts wait for (detached, results land in files):
- Garver encoding sweep on the protocol hardware (cn-20, AMD EPYC 7742):
  `data/experiments/encoding/case_b-protocol-epyc/` on the cluster (copy back), log `case_b-protocol-epyc.log`.
  Replaces the srv-01 solve times below (srv-01 is an Intel Xeon Gold 5218R, about 1.6x slower on these solves).
- One-core DC simulation of solar-storage and Garver on srv-01:
  `data/experiments/dc_simulation_timing.json` (script `experiments/time_dc_simulation.py`).
  Replaces the 10-core notebook rates (0.17 s and 0.96 s per scenario), so every rate is one core.

## 1. Encoding accuracy (Section IV, replaces "..." and the red author note)

Draft:

> We study the encoding on Garver, where every plan of every fit can be compared with native inference.
> \autoref{tab:encoding} compares the max-only approximation and the piecewise-linear encoding with 3 to 17 curve
> points over all 96 plans of the 210 fits. The max-only approximation overestimates the inadequacy probability
> (mean absolute error 0.148; relative error 107\% for probabilities between 0.005 and 0.2, which contain every
> tested $\varepsilon$), so its decisions are conservative. Nine curve points reduce the error to 0.004 (2.1\% near
> $\varepsilon$) and 17 points to 0.001 (0.5\%). Additional curve points add continuous variables (from 2,210 with
> three points to 4,679 with 17) but leave the constraints (9,831) and binaries (269) unchanged, and the median solve
> time grows from [5.8] to [14.6]\,s. With nine points the mean absolute error is also 0.004 for solar--storage and
> RTS--24. Because the verification of \autoref{sc:cc_encoding} checks every incumbent against native inference, the
> encoding error affects the solve time but not the returned plan: in all 10,920 solves of the three systems, the MILP
> matched the optimal cost of enumerating the fitted model.

Numbers in [ ] are srv-01 times; replace them with the EPYC sweep. The cross-reference to the verification section
needs checking against the current label (`sc:cc_encoding` is the merged III-C).

Source: `paper/assets/data/encoding.csv` (errors: K 10-1,000, 30 fits each; sizes and times: 30 solves at K = 1,000,
trials 0-9, three eps); `data/retime/tpm_compare.csv` and the canonical solve files for the 10,920 count.

## 2. Computational effort and total runtime (replaces the red "total runtime" note)

What each method pays, per decision at K training scenarios (rates: one core unless stated):

| Stage | Solar-storage | Garver | RTS-24 | Shared across |
|---|---|---|---|---|
| DC labels, per scenario under all plans | [one-core run] | [one-core run] | 26.5 s | every fit and eps that uses the scenario |
| AC labels, per scenario under all plans | - | 1,690 s (PYPOWER) | 5,536 s (Ipopt) | as above |
| Validation pool for checkpoint selection | 1,000 scen. | 6,938 scen. | 2,000 scen. | every fit |
| Fit, K = 1,000 (one GPU) | 21 s | 51 s | 463 s | every eps |
| TPM MILP, K = 1,000, construction + solve (8 threads) | 14 s | 7 s | 27 s | - |
| SAA, construction + solve (8 threads), K = 50 / 200 / 1,000 | 6 / 19 / 276 s | 66 / 1,247 / 3,634 s | see note | - |

Notes:
- TPM per decision: K x label rate + fit + MILP; the validation pool is paid once per system.
  SAA per decision: construction + solve; it needs no labels (it optimizes the operation directly), and conservative
  SAA adds the validation of up to three candidates on K scenarios.
- RTS-24 SAA times are per trial (three eps and conservative SAA together): 1,842 s at K = 50, about 5 h at K = 200
  and 7 h at K = 1,000, most solves at the one-hour limit.
- TPM and SAA times are the re-time's wall times (`retime.wall_seconds`), which include building the solver model, the
  gap the note pointed out. Label rates are measured on srv-01 (Intel Xeon Gold 5218R), solves on AMD EPYC 7742.
- AC labelling dominates: one RTS-24 scenario under all plans costs about 1.5 core-hours, so 1,000 training scenarios
  cost about 1,540 core-hours (about 6.4 days on 10 cores), paid once and reused by every fit and eps.

Proposed paper text (Section IV, after Table VII):

> Labels dominate the TPM's cost and are paid once: a scenario costs [x], [y] and 26.5\,s of DC simulation under
> all plans in the three systems, and 1,690\,s (Garver) and 5,536\,s (RTS--24) under AC, on one core, and every fit
> and every $\varepsilon$ reuses it. Fitting takes 21--463\,s per model and the MILP 7--27\,s per decision at
> $K=1{,}000$, including model construction. SAA needs no labels, but each decision is a new optimization whose time
> grows with $K$: at $K=1{,}000$ it takes 276\,s in solar--storage and reaches the one-hour budget in both
> transmission systems. The TPM is therefore cheaper when several decisions (levels of $\varepsilon$, budgets or
> repeated planning rounds) share the same labels, and more expensive for a single decision with AC labels.

The last sentence is a claim the user should confirm.
