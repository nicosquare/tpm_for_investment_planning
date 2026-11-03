# Experiments

Every script behind a reported result, organized by case as `notes/experiments.md`. Run everything from the repository
root with `uv run --all-groups python experiments/...`; inputs and outputs live in the git-ignored `data/` (inputs:
`data/weather/` (PVGIS weather), `data/demand/`, `data/external/opsd/` (German TSO load)). Reusable logic is in `src/tpm_for_investment_planning/`; these scripts
only drive it.

**Conventions.** Paths are relative to the repository root. Resources are arguments: `--cores 70-79` pins a stage to
those cores (default: unpinned), math libraries run single-threaded, solver threads are set per solve, `--workers`
sets parallel workers or GPU shards, `--shard I/N` runs every N-th job from I. Fit stages wait for a GPU
(`tpm_for_investment_planning.resources`) and fall back to CPU on machines without one. Every stage skips work whose
output exists, so a stopped stage can be re-run.

**Notebooks** (`notebooks/`) read the outputs and are edited directly. Re-execute them all after a data refresh with
`cd notebooks && uv run --all-groups jupyter nbconvert --to notebook --execute --inplace *.ipynb`, then check the
numbers quoted in their text.

## Layout and order

| Folder | Pipeline (stages in order) | Studies |
|---|---|---|
| `case_a/` | `pipeline.py pools truth fits milps saa csaa csaa-select evaluate` (sensitivity C = 512: `--components 512 --out data/fits/sweep-6h-c512-pool10k`, with `copy-saa`) | `resolution.py` (6-hour blocks), `capacity_screen.py` (C), `ties.py` (would the tie-break change a decision) |
| `garver/` | `pipeline.py pools truth fits milps saa csaa csaa-select evaluate` | `robustness_heldout.py` (checks A, B), `robustness_tau.py` (check D) |
| `garver_ac/` | `pipeline.py labels fits link milps truth score` (needs the Garver campaign's fits) | `calibration.py` (capacitor size of the AC model) |
| `rts24/` | `pipeline.py pools truth fits milps saa score` (`--w 10` canonical; `--w 0` the joint-MLE ablation), on the 864-plan instance; AC: `ac/labels.py` (cluster: `ac/labels.sbatch`), `ac/truth.py` | `scenario/` (scenario calibration, DC pre-screen), `ac/` (AC model probes, reactive-support gates, AC pre-screen `backward_ac.py`), `native/` (the dropped native-load instance), `loss/` (why the weighted loss) |
| `margin/` | `margin.py milps CASE I N`, then `margin.py score CASE` | TPM safety margin (validated stricter level) |
| `baselines/` | response-letter evidence, not in the paper | `classifier.py`, `shift.py` (+ `shift_fix_fits.py`), `sparse.py`, `weighted_loss.py` |
| `archive/` | exploratory scripts, kept for the record | see its README |

## Studies: how to run

- **Case A resolution:** `case_a/resolution.py fit daily,6h,4h,2h,hourly`, then `resolution.py score`.
- **Case A capacity:** `case_a/capacity_screen.py "128:mae:2000:0;256:mae:2000:0;..."` (jobs as in its docstring).
- **Garver check D:** per τ in 0.005, 0.02: `garver/robustness_tau.py TAU reference`, `... fit I 3` (one per GPU
  shard), `... saa`, `uv run case-b milp-batch data/case_b/tau/tau-TAU --cuts`, `... evaluate`.
- **Garver checks A, B:** `garver/robustness_heldout.py` (after the Garver and Garver-AC scores).
- **RTS-24 scenario and candidates:** `rts24/scenario/calibrate.py`, `prescreen.py`, `greedy.py`, `backward.py`, `enumerate_short.py`
  (see each docstring; they fixed `case_b.rts24.SOUTH_RETIRED`, `NORTH_RETIRED` and `CANDIDATES_DC`).
- **RTS-24 under AC:** `rts24/ac/reactive.py bound | sites | check | extend | diagnose`, then `backward_ac.py` (the
  864-plan `case_b.rts24.CANDIDATES`); rules and outcomes in `notes/case_b_rts24_design.md`; notebook
  `notebooks/case_b_rts24_ac.ipynb`.
- **RTS-24 results (864 plans, DC and AC):** `notebooks/case_b_rts24_864.ipynb` (reads `campaign-w10/scores.csv` and
  `ac/scores.csv`).
- **RTS-24 capacity ablation (AC, 2 Nov):** `rts24/loss/capacity_ac.py run | einet | milps | score` (shallow C 8-512,
  LearnSPN, EiNet against training and held-out NLL and risk error); notebook `notebooks/case_b_rts24_capacity.ipynb`.
- **RTS-24 loss:** `rts24/loss/capacity.py`, `learned.py`, `conditional.py` (each `fit ...` then `score`),
  `conditional_nll.py`.
- **Baselines:** `baselines/classifier.py run CASE` (a, b, rts24); `baselines/shift.py prep CASE`, `run CASE SHIFT`;
  `baselines/sparse.py prep ac`, `run CASE REGIME`; `baselines/weighted_loss.py fit CASE K T`, `milps`, `score`.

## Where the scripts came from

Until 28 Oct these scripts lived in `data/` next to their outputs, with shell drivers bound to one machine. The
pipelines replace those drivers and fold in the one-off re-runs that later became defaults (tie-break, cuts with
presolve off, the exact-risk MILP check, evened-out SAA coverage, truth extensions). `notes/runs.md` keeps the
historical record of what ran where.
