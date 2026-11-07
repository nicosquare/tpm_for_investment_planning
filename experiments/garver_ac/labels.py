"""AC labels for the DC campaign's trial 0, all 96 plans per day: the first 1,000 days of the training pool (load seed 10;
the DC campaign's trial 0 uses the first K days, so every K <= 1,000 is covered exactly) and the first 100 days of the
validation pool (load seed 20) for checkpoint selection. Usage: labels.py SHARD N -> data/case_b/ac/full/shard-<SHARD>.csv
(resumable per day). Order: validation days first, then training days in increasing order (small K usable early).
Ran as 3 shards x 10 workers (21 Oct).
6 Nov: the training days now cover every day the DC campaign's trials 0-29 use at K 10-1,000 (model.training_days on the
6,938-day pool: trial 0 the first K, trial t a seed-t draw), so TPM-AC trial t trains on the DC trial t's days and is
paired with SAA-DC and TPM-DC, as RTS-24. Days already labelled (any shard file) are skipped.
  labels.py SHARD N [WORKERS] [TAG]: a TAG (second machine) works through the same shard list from its end and writes
  shard-<TAG><SHARD>.csv, so two machines meet in the middle; the few days both label are dropped when merging."""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

OUT = Path("data/case_b/ac/full")
POOL_DAYS, SIZES, TRIALS = 6938, (10, 20, 50, 100, 200, 500, 1000), range(30)


def trial_positions():
    """Weather-day positions of every (K, trial) of the DC campaign, in model.training_days order (the pool holds all
    6,938 days in date order, so a day's index is its position)."""
    import numpy as np
    out = set(range(max(SIZES)))  # trial 0: the first K days
    for k in SIZES:
        for t in TRIALS[1:]:
            out |= set(np.random.default_rng(t).choice(POOL_DAYS, k, replace=False).tolist())
    return sorted(out)


def validation_positions():
    """Validation-pool positions the TPM with margin and conservative SAA draw for trials 0-29 at K 10-1,000
    (experiments/margin/margin.py, experiments/garver/conservative_saa.py: seed 1000 + trial over the 6,938 days)."""
    import numpy as np
    out = set()
    for k in SIZES:
        for t in TRIALS:
            out |= set(np.random.default_rng(1000 + t).choice(POOL_DAYS, k, replace=False).tolist())
    return sorted(out - set(range(100)))  # the first 100 are labelled for checkpoint selection


JOBS = [("val", 20, p) for p in range(100)] + [("train", 10, p) for p in trial_positions()]
JOBS += [("val", 20, p) for p in validation_positions()]  # 7 Nov: the AC margin validates on the DC draws


def day_job(job):
    from tpm_for_investment_planning.case_b import acopf, garver
    pool, seed, position = job
    return [dict(pool=pool, seed=seed, position=position, config_index=i, **acopf.garver_day(plan, seed, position))
            for i, plan in enumerate(garver.configurations())]


if __name__ == "__main__":
    shard, shards = map(int, sys.argv[1:3])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"shard-{tag}{shard}.csv"
    done = set()  # every shard file: the job list changed (6 Nov), so a day may sit in another shard's file
    for f in OUT.glob("shard-*.csv"):
        done |= set(map(tuple, pd.read_csv(f, usecols=["pool", "position"]).drop_duplicates().to_numpy()))
    todo = [j for j in JOBS[shard::shards] if (j[0], j[2]) not in done][::-1 if tag else 1]
    print(f"shard {shard}: {len(todo)} days to label", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, rows in enumerate(pool.map(day_job, todo, chunksize=1), 1):
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            if n % 10 == 0:
                print(f"shard {shard}: {n}/{len(todo)} days", flush=True)
    print("done", flush=True)
