# Runs: what was run, where it lives, how to resume

Operations log for the long runs behind Case A and Case B. Keep it current:
add a row when a run starts, update its status when it ends. Results and
their interpretation belong in `notes/case_a_instance.md` and
`notes/case_b_instance.md`; this note is about running things. Last update:
20 Oct 2026.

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

## Resuming each kind of step

| Step | Command | Resumable? |
|---|---|---|
| Case A simulation | `case-a study SAMPLES DIR --seed S [--batteries .. --panels ..]` | Only after it finished: OEL trusts shards listed in the manifest, which is written at the end. An interrupted run re-simulates and re-verifies every existing shard; for a crash before the manifest it is usually as fast to delete the folder and restart. |
| Case A reference summary | `case-a reference DIR [DIR ...] --output CSV` | Re-run (minutes); pooled folders must have distinct seeds. |
| Case A fits | `case-a sweep TRAIN VAL OUT --days .. --trials .. --components K [--uncertainty daily|hourly]` | Yes: a job with `fit.json` is done; unfinished claims are released at start. |
| Case A MILPs | `case-a milp-batch OUT --workers 3 --threads 3` | Yes: skips fits that already have `milp-eps<eps>.json`. |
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
| `data/fits/sweep-6h-k256-pool10k` | campaign with 6-hour blocks (4 GHI + 4 load), K = 256: 30 trials x {50..2000} days, 540 MILPs, `evaluation.csv` | driver `data/fits/campaign-6h.sh` (from the ablation worktree; same resume rules as the first campaign) | running since 18 Oct 12:41 |
| `data/archive-pre-residual-days/`, `data/archive-grid-150/` | earlier instances (smooth load; 150 designs) | | archive |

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

## Worktrees and branches

| Folder | Branch | Purpose | When to remove |
|---|---|---|---|
| `tpm_for_investment_planning` | `main` (or a short-lived branch) | main checkout; Case A runs launch from here | never |

No other worktrees: `-ablation` and `-caseb-tpm` were removed on 20 Oct after their PRs (#21, #23) merged.

To remove a worktree: unlink its `data` symlink, `git -C <folder> submodule deinit -f --all`,
`git worktree remove --force <folder>`, then `git submodule init oel` in the main checkout (worktrees share the git
config, so the deinit also unregisters `oel` there). Delete merged local branches with `git branch -d`.
