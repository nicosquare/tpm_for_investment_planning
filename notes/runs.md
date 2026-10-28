# Runs: what was run, where it lives, how to resume

Operations log for the long runs behind Case A and Case B. Keep it current:
add a row when a run starts, update its status when it ends. Results and
their interpretation belong in `notes/case_a_instance.md` and
`notes/case_b_instance.md`; this note is about running things. Last update:
21 Oct 2026.

**Since 28 Oct 2026 the scripts live in the tracked `experiments/` folder** (one pipeline per case plus its studies;
`experiments/README.md`), no longer in `data/`. The script paths in the tables below are where each run was launched
from at the time; the pipelines reproduce the canonical outputs (checked byte for byte on 28 Oct: every evaluation and
score file, conservative SAA, truth summaries, robustness checks A, B and D). Exploratory scripts are in
`experiments/archive/`.

## Conventions on srv-01

- **10 cores per job.** Launch every long run as
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nohup taskset -c <10 cores> uv run case-a|case-b ...`
  (the shell sets the thread variables to 10, so unpinned workers multiply).
  Check the affinity of the Python workers, not of the wrapper shell.
  Core blocks used so far: Case A 70-79, Case A pools 60-69, Case B 50-59.
- **GPUs.** `case-a sweep` claims up to `--max-gpus` GPUs used by nobody
  else (processes of the same user are fine) with at least 8 GB free, keeps
  them until its jobs are done, and pins each worker to 3 cores.
- **Launch from the installed command**, never from loose scripts: spawned
  workers re-import code, so deleting or editing files under a running job
  can crash it (it happened once). Do not switch branches in a checkout or
  worktree while a job runs from it; develop in another worktree.
- **Chains.** Multi-step runs are small `sh` drivers in `data/` that wait for
  the previous step (`until [ -e <manifest> ]` or `grep -q "<done line>"`)
  and log timestamped lines to a `.out` file. Do not detect a step by
  process name (`pgrep -f`, `pkill -f`): the monitoring shell's own command
  line matches and the chain waits forever or kills itself.
- **Stopping.** Kill the driver shell first, then the job (`case-a sweep`
  stops its GPU workers on SIGTERM). Look for orphans with
  `ps -eo pid,ppid,cmd | grep "[t]pm_for_investment_planning"` (parent 1).
- `data/` is git-ignored. Driver scripts in `data/` are records, not code;
  the commands below are the reference.

- **Long runs from a dedicated worktree.** Every stage re-invokes `uv run`, so a job picks up whatever its checkout
  holds at that moment. Before launching from a branch other than `main`:
  - `git worktree add ../tpm_for_investment_planning-<name> <branch>`;
  - symlink `data` and `oel` from the main checkout;
  - `uv sync --group gurobi --group notebook`. Gurobi is an optional group: a plain `uv sync` drops it.

  Never switch a checkout's branch while anything runs from it (incident log below).
- **Stop jobs by process id, not by name pattern.** `pkill -f` / `pgrep -f` also match the shell running the command
  (it happened twice). List the ids with `ps`, check their affinity with `taskset -cp`, and `kill` them.

## Resuming each kind of step

| Step | Command | Resumable? |
|---|---|---|
| Case A simulation | `case-a study SAMPLES DIR --seed S [--batteries .. --panels ..]` | Only after it finished: OEL trusts shards listed in the manifest, which is written at the end. An interrupted run re-simulates and re-verifies every existing shard; for a crash before the manifest it is usually as fast to delete the folder and restart. |
| Case A reference summary | `case-a reference DIR [DIR ...] --output CSV` | Re-run (minutes); pooled folders must have distinct seeds. |
| Case A fits | `case-a sweep TRAIN VAL OUT --days .. --trials .. --components K [--uncertainty daily|hourly]` | Yes: a job with `fit.json` is done; unfinished claims are released at start. |
| Case A MILPs | `case-a milp-batch OUT --workers 3 --threads 3 [--cuts]` (`--cuts`: sp-tpm's categorical group no-good cuts, same decisions, much faster) | Yes: skips fits that already have `milp-eps<eps>.json`. |
| Case A SAA | `case-a saa-batch TRAIN OUT --days .. --trials .. [--eps ..] [--time-limit 3600] [--threads 9] [--shard I/N]`: the SAA MILP with the controller in the constraints, on the same days as the fits; one 10-core block per queue | Yes: skips existing `saa-eps<eps>.json`; an interrupted solve restarts from scratch. |
| Case A evaluation | `case-a evaluate OUT TRAIN [--reference CSV]` | Re-run (minutes); writes `OUT/evaluation.csv`. |
| Case B simulation | `case-b study DIR --load-seeds .. [--firm-mw6 MW]` | Yes: one atomic job file per (seed, chunk, plan); existing files are skipped. |
| Case B reference summary | `case-b reference DIR [DIR ...] --output CSV` | Re-run (seconds); tau and the eps grid come from `garver.py`. |
| Case B TPM fits | `case-b fit-batch TRAIN VAL OUT --days .. --trials .. [--uncertainty 6h] [--shard I/N]`, one process per GPU (`CUDA_VISIBLE_DEVICES`) | Yes: a job with `fit.json` is skipped. |
| Case B TPM MILPs | `case-b milp-batch OUT --workers 3 --threads 3` | Yes: skips fits that already have `milp-eps<eps>.json`. |
| Case B SAA | `case-b saa-batch TRAIN OUT --days .. --trials .. [--eps ..] [--time-limit 3600] [--threads 9] [--shard I/N]`, one 10-core block per queue | Yes: skips existing `saa-eps<eps>.json`; an interrupted solve restarts from scratch. |
| Case B evaluation | `case-b evaluate OUT` | Re-run (seconds); writes `OUT/evaluation.csv`. |

## Data inventory (current)

### Case A (225 designs, real residual-day variability)

| Folder | What | Produced by | Status |
|---|---|---|---|
| `data/weather/abu_dhabi_*` | PVGIS TMY cache and monthly weather artifact | `case-a weather` (PVGIS blocked on srv-01: fetch elsewhere, rsync) | done |
| `data/demand/abu_dhabi_demand_artifact.json` | demand artifact with residual-day library | `case-a demand` (needs `data/external/pecan-muller/MullerLoadData.mat`) | done |
| `data/studies/reference` | reference, 20,000 days, seed 1001 | `case-a study 20000 ... --seed 1001` | done |
| `data/studies/reference-ext-1002`, `-ext-1003` | 80,000 extra days for the 13 designs deciding the eps 0.01 / 0.10 optima | `--seed 1002 --batteries 20,22 --panels 65,70,75,80,85`; `--seed 1003 --batteries 10 --panels 65,70,75` | done |
| `data/studies/reference_summary.csv` | pooled reference (the three folders above) | `case-a reference` | done |
| `data/studies/train-s13-10k` | training pool, 10,000 days, seed 13 | `case-a study 10000 ... --seed 13` | done (current pool) |
| `data/studies/train-s13` | training pool, 2,000 days, seed 13 | superseded: 2,000-day trials were all identical | keep for the record |
| `data/studies/val-s2001` | validation pool, 1,000 days, seed 2001 | `case-a study 1000 ... --seed 2001` | done |
| `data/fits/sweep-k128-pool10k` | campaign: 30 trials x {50..2000} days, K = 128, daily columns, 540 MILPs, `evaluation.csv` | driver `data/fits/campaign-pool10k.sh` | done 17 Oct 11:33 |
| `data/fits/sweep-k128` | same campaign on the 2,000-day pool | superseded | keep for the record |
| `data/fits/ablation-hourly` | hourly uncertainty columns, 10 trials x {100, 500, 2000}, K = 128 | driver `data/fits/ablation-hourly.sh` (from the ablation worktree) | done 17 Oct 11:52 |
| `data/fits/explore-hourly` | screen of hourly-uncertainty variants (K 512 / 1024; tempered weight 2/48, 0.25, 0 at K 256), 500 and 2,000 days x 3 trials; `score.py` enumerates each fit's exact risk | `launch.sh` (3 queues, one GPU each, from the ablation worktree) | done 17 Oct |
| `data/fits/explore-structure/S2-K256-G6-J4` | two-level mixture (top: design, event; 6 correlation groups of hourly columns, 4 inner components each), {100, 500, 2,000} days x trials 0-2 | `run_s2.py "K:G:J:days:trial;..."` from the ablation worktree, 3 queues (GPUs 7257c09c / 997e881a / d32809ef, cores 70-75), logs `explore-hourly/s2a-*.log`; resumable per job (`fit.json`) | done 17 Oct |
| `data/fits/explore-structure/S3-K256-G6-S3-J4-L{4,8}` | three-level mixture (each group split into 3 sub-groups, 4 or 8 leaf components), 500 days, trial 0 | `run_s3.py "K:G:S:J:L:days:trial;..."` from the ablation worktree (GPUs d7e40ce5 / 7ae42da2, cores 76-79), logs `explore-hourly/s3-*.log`; resumable per job | done 17 Oct |
| `data/fits/explore-structure/S1b-*` | LearnSPN with size matched to the K = 256 mixture (structure on all rows, slices stop at rows/256, 4-way clustering), 6h and hourly, 500 days, trial 0 | `run_s1b.py RES DAYS TRIAL` from the ablation worktree (`UPDATES=3000` for longer training) | done 18 Oct |
| `data/fits/explore-resolution/<res>` | one-level K = 128 at daily / 6h / 4h / 2h / hourly blocks, with and without a month column, 500 and 2,000 days x 3 trials; daily / 6h / 4h / hourly also at 5,000 days x 3 and 10,000 days x 1 | `run_res.py` (500 / 2,000 days), then `days.sh` through `case-a sweep --uncertainty <res>`; scores in `explore-hourly/scores.csv` and `days_scores.csv` | done 18 Oct |
| `data/fits/explore-recipe` | training-recipe sweep: 6h / 4h / hourly x K {64, 128, 256} x learning rate {3e-3, 1e-3, 3e-4} x variance floor {x1, x3, x10}, 500 and 2,000 days x 3 trials (486 fits) | `run_recipe.py SHARD 5` (5 queues); scores in `explore-hourly/recipe_scores.csv` | done 17 Oct |
| `data/fits/sweep-6h-k256-pool10k` | 6-hour campaign at C = 256: fits and 28 MILPs only | driver `data/fits/campaign-6h.sh` | stopped 18 Oct (median MILP 269 s) |
| `data/fits/sweep-6h-k128-pool10k` | **canonical Case A campaign**: 6-hour TPM, C = 128, 30 trials x {50..2000} days, 540 TPM MILPs (`milp-eps*.json`); SAA MILP (`saa-eps*.json`: 30 trials up to 500 days, 10 at 1,000, 5 at 2,000 at eps 0.05; 395 solves); TPM re-solved with cuts (`milpcuts-eps*.json`, Presolve 0, 22 Oct; earlier tolerance runs kept as `milpcuts-tol6-*`, `milpcuts-tol9-*`); `evaluation.csv` | `campaign-6h.sh` (TPM), `campaign-saa-milp.sh` then `campaign-saa-milp-resume.sh` (SAA, cores 50-69), `data/experiments/milp_cuts/campaign_c128.py` (cuts) | done 21 Oct 04:10 (cuts re-solve 21 Oct) |
| `data/fits/explore-capacity` | capacity screen (C = 128 / 256 / 512 / 1,024, mae selection; 2,000 days x 3 trials and 10,000 days x 1) and selection screen (log, boundary at C = 128; 500 / 2,000 days x 3); `scores.csv` | `run.sh` / `run.py` (GPU watchdog), from the since-removed capacity worktree | done 20 Oct 23:08 |
| `data/fits/sweep-6h-c512-pool10k` | 6-hour campaign fits at C = 512 (180) and a few 100-day MILPs with cuts | `campaign-c512.sh` (fits), `campaign-c512-milp.sh` (MILPs, stopped: 140-600 s per MILP on small-data fits; its 11 100-day MILPs re-solved with Presolve 0 on 23 Oct in 11-47 s, old `milp-tol6-*` kept) | fits done 21 Oct 09:39; MILPs stopped |
| `data/fits/sweep-6h-c512-2000days` | link to the C = 512 2,000-day fits: 90 MILPs with cuts, evaluated with the SAA results (copied from the canonical campaign, same days); re-solved with Presolve 0 on 23 Oct (median 14.5 s, all match enumeration; old `milp-tol6-*`, `evaluation-tol6.csv` kept; the first few re-solves overlapped a stray job for about a minute) | `campaign-c512-2000.sh`, then `rerun_capacity_nopresolve.sh`, from the milp-cuts worktree | done 23 Oct 09:58 |
| `data/experiments/encoding` | encoding error study: risks of every design under exact / max / 3-17-point encodings; MILP subset per encoding | `python -m tpm_for_investment_planning.encoding table|milps` | done 20 Oct |
| `data/experiments/milp_cuts` | TPM MILP with and without group cuts at C = 128 / 256 / 512 (4 fits x 3 eps each); campaign re-solves with cuts: Case B DC campaign (`milpcuts-eps*.json` next to each fit, 630) and Case A (540), both matching enumeration 100% with Presolve 0; the C comparison's cut solves re-run with Presolve 0 on 23 Oct (old ones kept as `cuts-tol6-*`) | `run.py`, `campaign_case_b.py`, `campaign_c128.py`, `rerun_nopresolve.sh`, `rerun_capacity_nopresolve.sh` from the milp-cuts worktree | done 21-23 Oct |
| `data/experiments/pruning` | component pruning test on the C = 512 / 1,024 fits: `pruning.csv` | `prune.py` | done 21 Oct |
| `data/experiments/saa_probe` | SAA MILP timing probe, 50-1,000 days | `case-a saa-batch` | done 20 Oct |
| `data/archive-pre-residual-days/`, `data/archive-grid-150/` | earlier instances (smooth load; 150 designs) | | archive |

Notebook generators (scripts that rebuilt `notebooks/*.ipynb`) and small helpers are kept as records in
`data/notebook_generators/`.

### Case B (Garver G1, real-load model, tau = 1%)

| Folder | What | Produced by | Status |
|---|---|---|---|
| `data/weather/husum_pvgis_hourly_2005_2023.json` | real hourly weather (PVGIS blocked on srv-01: fetch elsewhere) | download | done |
| `data/external/opsd/time_series_60min_singleindex.csv` | ENTSO-E TSO-zone load (OPSD 2020-10-06) | download | done |
| `data/case_b/reference` | reference: 96 plans x 6,938 days x load seeds 0, 1, 2 | `case-b study data/case_b/reference --load-seeds 0,1,2` | done |
| `data/case_b/reference_summary.csv` | P(failure day) per plan at tau = 1% | `case-b reference` | done |
| `data/case_b/train-s10`, `val-s20` | training / validation pools: all days, load seeds 10 / 20 | driver `data/case_b/pools.sh` (ran from the since-removed `-caseb` worktree; `case-b study` from any checkout reproduces it) | done 17 Oct 09:44 |
| `data/case_b/tpm-explore/` | TPM variants (K, selection, bus-6 feature) on 2,000 days | driver `data/case_b/tpm-explore.sh` (from the Case B TPM worktree) | done 17 Oct 09:49 |
| `data/case_b/tpm-explore/K128-*-{daily,6h,6h-bus}` | TPM uncertainty resolutions, 500 and 2,000 days, trial 0, with their MILPs | `probe/tpm_explore6h.py`, then `case-b milp-batch` | done 19 Oct |
| `data/case_b/campaign` | TPM (6h system, K = 128) vs plain SAA (1 h, 9 threads) on shared days: K in {10..1000} x 30 trials x 3 eps (SAA at K >= 200: 5 trials, eps 0.05); `evaluation.csv` | drivers `data/case_b/campaign.sh` (TPM; its SAA start failed on a log name) and `campaign-saa.sh` (SAA, cores 50-69) | done 19 Oct 23:28 |
| `data/case_b/probe/` | calibration probes, firm re-tuning, SAA scaling probe | scripts in that folder | done |
| `data/case_b/ac/calibration.csv` | G1-AC calibration: AC vs DC shed ratio of 8 plans on 200 days (load seed 0) | `calibration.py`; capacitor and retry probes `alpha_scan.py`, `retry_probe.py`, `retry_agree.py` | done 20 Oct |
| `data/case_b/ac/full/`, `full-campaign/` | **canonical G1-AC campaign**: AC labels of all 96 plans on the first 1,000 training days and 100 validation days; TPM-AC fits, 31 trials x {10..500} days (plus a 1,000-day trial 0), MILPs at 3 eps; `full_campaign_scores.csv` | `label_full.py` (3 shards on cores 20-29, 30-39, 60-69; shard 2 paused 21 Oct 17:05-19:45), drivers `full_campaign.sh` (trial 0) and `full_campaign_trials.sh 30` (3 fits at a time on GPUs picked by `pick_gpu.py`, MILPs with cuts from the milp-cuts worktree, cores 70-79) | labels done 22 Oct 16:41; trials done 18:13 |
| `data/case_b/ac/eps-sweep/{ac,dc}` | TPM-AC and TPM-DC fits (symlinks) solved at eps 0.02-0.08, 2,196 MILPs with cuts | `eps-sweep/run.sh` (milp-cuts worktree, cores 70-78) | done 22-23 Oct |
| `data/case_b/ac/eps_sweep_scores.csv` | **G1-AC result**: every decision (TPM-AC, TPM-DC, SAA-DC; eps 0.01-0.10) scored under AC truth | `eps_sweep_score.py` | 23 Oct |
| `data/case_b/ac/tpm/` | TPM-AC with 8 sampled plans per day (500 days labelled by `label_train.py`), 100-400 days, vs TPM-DC on the same days | `tpm_ac.py` (CPU fits), `tpm_ac_rest.sh` | done 21 Oct 16:58 |
| `data/case_b/ac/plans/` | AC truth, one file per plan: all 96 plans on nested reference days (load seed 0); 5 at 2,000 days, 34 at 1,000, 57 at 200 | `evaluate_plans.py` (the DC campaign's 28 plans, 21 Oct), `full_campaign.py truth` via `full_campaign_truth.sh` (other 68, 22 Oct), `extend_truth.sh` (31 ambiguous plans to 1,000 days, done 23 Oct 01:36) | done |

| `data/case_b/ac/tiebreak/{ac,dc}` | **canonical TPM decisions with the tie-break** (lowest TPM risk among equal-cost plans; cuts, presolve off), TPM-AC and TPM-DC at eps 0.01-0.10, 10-500 days; scored in `eps_sweep_scores.csv` (pre-tie-break scores kept as `eps_sweep_scores-notb.csv`) | `tiebreak/run.py`, `tiebreak/score.py` (tiebreak worktree, cores 70-78) | done 23 Oct |
| `data/case_b/campaign` (TPM, tie-break) | canonical TPM-DC decisions: `milp-eps*.json` = cut + tie-break solves (10-500 days copied from `ac/tiebreak/dc`, 1,000 days solved 23 Oct); original no-cut solves kept as `milp-notb-eps*` (used for the no-cut timing line), a no-cut tie-break attempt as `milp-tbnocut-eps*` (2 hit the time limit, 1 missed a tie); all 2,304 canonical TPM decisions match enumeration with the tie-break rule | `campaign-tiebreak.sh`, then a copy and a 90-solve script | done 23 Oct |
| `data/case_b/campaign` (SAA, tie-break) | SAA decisions up to 200 days re-solved with the SAA tie-break (fewest sampled failure days, then least shed); old as `saa-notb-eps*`; 500 / 1,000 days unchanged (all at the time limit) | `campaign-saa-tiebreak.sh` (cores 60-69, 70-79) | done 24 Oct 00:07 |
| `data/case_b/campaign`, `data/fits/sweep-6h-k128-pool10k` (SAA completion) | SAA evened out where it still solves: Case A 1,000 days to 30 trials at all eps; Case A 2,000 days and Case B 200 days at eps 0.01 / 0.10 (5 trials); both evaluations rewritten | `data/campaign-saa-even.sh` (cores 60-69, 70-79) | done 24 Oct 12:27 |

| `data/case_b/robustness/` | plan checks A-B: every Case B decision re-scored without its training days, three-way verdicts (`heldout_dc.csv`, `heldout_ac.csv`) | `heldout.py` (reviewer worktree) | done 25 Oct (after the truth extension) |
| `data/case_b/ac/plans/{02100,30100}.csv` | AC truth extended to all 6,938 reference days (02100: 5.78%; 30100: 0.76%) | `ac/extend_truth_all.sh` (cores 70-79 / 60-69) | done 24 Oct 22:31 |
| `data/case_b/tau/tau-{0.005,0.02}` | plan check D: DC campaign at tau 0.5% and 2% (reference, TPM fits + MILPs with cuts, SAA up to 100 days), trials 0-9 | `tau/run.py`, `tau/run.sh` (GPU fits on 70-75, MILPs 76-79, SAA 60-69) | done 24 Oct 21:05 |
| `data/case_b/conservative-saa/`, `conservative_saa.csv` | plan check F: SAA at alpha in {eps/4, eps/2, eps}, validated on K independent days (90 new solves, the rest reused by failure-day count) | `conservative_saa.py`, `conservative_saa.sh` (60-69, 70-79) | done 25 Oct 00:45 |

| `data/case_b/g2/` | G2 probe: pools per D (5,000 days x 32 sampled plans, panel of 200 plans x 1,000 days), probe fits and MILPs at D = 5 / 8 / 11 / 15, no-cut re-solves, truth of returned plans, D = 8 optimum screen (`screen_d8.csv`) | `pools.py`, `probe.py`, `probe.sh`, `probe-d8-11.sh`, `checks.sh`, `nocut.py`, `screen_d8.py` (g2 worktree, cores 0-19, GPU fits) | done 25 Oct; G2 campaign dropped |

| `data/case_b/rts24/` | RTS-24 calibration: scenario scans (`calibrate*.csv`), single-addition pre-screen, greedy forward selection, backward elimination, enumeration of the candidate list (`enumerate_short.csv`); 50% south kept as `*-south50.csv` | `calibrate.py`, `prescreen.py`, `greedy.py`, `backward.py`, `enumerate_short.py` (rts24 worktree, cores 0-9) | done 25 Oct |
| `data/case_b/rts24/campaign` | RTS-24 campaign (w = 0): TPM C = 128, 30 trials x 10-1,000 days, MILPs (exact-risk since 27 Oct; PWL-only kept as `milp-pwl-eps*`); SAA and conservative SAA (10 trials to 100 days, 5 beyond, 1-hour limit; also scored with the w = 10 TPM); `scores.csv` (`scores-pwl.csv`: before the exact check) | `data/case_b/rts24/campaign.py {fits,milps,saa,score}`, `campaign.sh`, `saa4.sh` (4 SAA queues from 26 Oct 16:40) | TPM done 26 Oct; SAA running |
| `data/case_b/rts24/capacity/` | C = 256 / 512 on the 1,000-day trials 0-4: error 0.021 -> 0.019 / 0.018, MILPs up to 10 min; capacity is not the floor | `capacity.py`, `capacity.sh` | done 26 Oct |
| `data/case_b/rts24/learned/` | LearnSPN structures (case_b.learned; RDC threshold 0.3, 0.05, 0.01; depth 3-9): every structure ignores the plan (error 0.045, as a constant risk); dropped | `learned.py`, `learned.sh` | done 26 Oct |
| `data/case_b/rts24/conditional/` | joint NLL + w x conditional NLL (sp-tpm, OEL #62), w in {1, 10, 100}, 1,000-day trials 0-4: error 0.021 -> 0.019 / 0.013 / 0.010; validation joint NLL not worse (`nll.csv`) | `conditional.py`, `conditional.sh`, `conditional_nll.py` | done 26 Oct |
| `data/case_b/rts24/campaign-w10` | **canonical RTS-24 TPM**: w = 10 refit of all 210 fits, exact-risk MILPs, scored with the campaign's SAA (`scores.csv`) | `W=10 campaign.py`, `campaign-w10.sh` | done 27 Oct 10:54 |
| `data/probe-w/` | w = 10 probe on Case A (100/500/2,000 days) and Garver (20/100/500), trials 0-9, vs the w = 0 campaigns: error -15 to -50 %, safe-decision cost premium down, safety near eps not better (less accidental caution) | `probe.py`, `probe.sh` | done 27 Oct |
| exact-risk MILP rerun | every canonical TPM MILP (Case A, Garver, G1-AC TPM-AC/DC, RTS-24; 5,094) re-solved with the PWL at eps x e^0.25 and the exact-risk lazy cuts; old files `milp-pwl-eps*`, old scores `evaluation-pwl.csv`, `eps_sweep_scores-pwl.csv` | `data/exact_rerun.py`, `exact_rerun.sh` | done 27 Oct 09:35 |
| `data/classifier/` | classifier probe: counting, logistic (pairwise), 2 x 32 ReLU vs the TPM on P(failure \| plan), Case A / Garver / RTS-24, 3 sizes, trials 0-9; decisions by enumeration | `probe.py CASE`, `probe.sh` (classifier worktree, removed) | done 27 Oct |
| `data/shift/` | shift test: stress subsets (demand / wind / both), TPM conditioned vs classifiers (all days, S days, weather inputs); Garver trials 0-9, RTS-24 0-4; `fix/`: TPM with the failure term given plan and day (`condition_on_uncertainty`), Garver trials 0-4 | `shift.py {prep,run}`, `run.sh`, `rts24-5.sh`, `fix_fits.py`, `fix.sh` | done 27 Oct |
| `data/sparse/` | sparse-labels probe: random (m plans per day) and candidate-list regimes, RTS-24 (DC) and Garver-AC, TPM vs counting / logistic / ReLU, sparse validation, trials 0-4; per-size files merged into `*-all.csv` | `sparse.py {prep,run}`, `run.sh`, `run2000.sh`, `handoff.sh` (larger cells moved to GPU processes) | done 28 Oct 04:07 |
| robustness refresh | checks A and D re-run on the exact-risk decisions (tau MILPs re-solved, old `milp-pwl-eps*`; `evaluation-pwl.csv`, `heldout_*-pwl.csv` kept) | `data/case_b/robustness/refresh_exact.sh` | done 27 Oct 14:33 |

## Worktrees and branches

| Folder | Branch | Purpose | When to remove |
|---|---|---|---|
| `tpm_for_investment_planning` | `study/g1-ac-probe` (back to `main` after the AC run) | main checkout; the G1-AC run launches from here | never |
| `tpm_for_investment_planning-milp-cuts` | `study/milp-cuts` | group-cut callback, `milp-batch --cuts`; the C = 512 run at 2,000 days | after its PR merges and its runs end |
| `tpm_for_investment_planning-notes` | `notes/status-21oct` | this notes update | after its PR merges |

Removed on 21 Oct: `-case-a-saa-milp` (PR #28 merged) and `-case-a-capacity`; the latter's branch `study/case-a-capacity`
(selection rules) is kept and will be folded into the milp-cuts PR.

To remove a worktree whose `data` and `oel` are symlinks (as set up above): unlink both, then
`git worktree remove --force <folder>`. If `oel` was checked out as a real submodule, run
`git -C <folder> submodule deinit -f --all` first and `git submodule init oel` in the main checkout afterwards
(worktrees share the git config, so the deinit also unregisters `oel` there). Delete merged local branches with
`git branch -d`.

## Incident log

- **20 Oct, branch switched under running jobs.** The main checkout was switched to another branch while the Case A
  SAA campaign and the capacity screen ran from it.
  - The SAA stages at 1,000 / 2,000 days failed ("invalid choice: 'saa-batch'"), and the capacity screen failed
    (`fit_run` got an unknown `selection`).
  - The final evaluation ran on the wrong code (counting SAA).
  - Resumed from dedicated worktrees (`campaign-saa-milp-resume.sh`, `explore-capacity/run.sh`), about 3 hours of
    solves lost.
  - Rule since: long runs from a dedicated worktree (conventions above).
- **20-21 Oct, `pkill -f` matched the calling shell twice.** It killed the shell, leaving orphaned pool workers.
  These were cleaned up by process id. Rule since: stop by process id.
- **22 Oct, cuts let Gurobi miss the optimum.** Checked against enumeration, 5 of 630 Case B and 1 of 540 Case A cut
  solves returned a worse plan or none while reporting optimal. Every cut was valid (added as plain constraints they
  keep the optimum); a tighter FeasibilityTol only moved the failures. Fixed with Presolve 0 when cuts are on (PR #32);
  both re-solves then match enumeration in every solve. G1-AC solves were unaffected (18/18 before the fix).
- **22 Oct, G1-AC truth stage crashed at start** (`day_job` loaded via importlib could not be pickled for spawned
  workers), so the driver scored with missing truth. Fixed by importing the module by name; restarted with
  `full_campaign_truth.sh`.
- **22 Oct, `pgrep -f` with the script name matched the calling shell again**, killing it while stopping the trials
  driver; no campaign work lost. Same rule: collect process ids explicitly, never match on a name the calling command
  contains.
- **22 Oct, truth-extension shards started from different plan lists** (the list was read while the eps sweep was
  still writing). Stopped by process id within 2 minutes, nothing written; the list is now frozen to a file first.
- **23 Oct, a queued job started early.** It waited for "done" in a log that an earlier step also writes "done" to,
  so 11 small-data C = 512 re-solves ran alongside the 2,000-day re-solves for about a minute. Stopped by process id;
  the 2 results solved in that minute were deleted and re-solved alone. Rule: wait on the process id, not on a log line.
- **24 Oct, a queued job started at once.** Its wait looked up the driver's process id with a filter that matched
  nothing, so `kill -0` on an empty id ended the wait; the AC truth extension started before the tau run had freed its
  cores. Stopped within seconds by process id (and its 20 orphaned workers); nothing was written. Queued scripts now
  check the id is set before waiting.
- **25 Oct, the direct dispatch LP crashed one G2 pool.** HiGHS's presolve reported a D = 8 network as unbounded:
  free bus angles left a zero-cost direction. Fixed by one reference angle per connected part (matches PyPSA again;
  regression test); the D = 5 pool built before the fix is unaffected (the bug could only abort a solve).
