"""AC labels for the DC campaign's trial 0, all 96 plans per day: the first 1,000 days of the training pool (load seed 10;
the DC campaign's trial 0 uses the first K days, so every K <= 1,000 is covered exactly) and the first 100 days of the
validation pool (load seed 20) for checkpoint selection. Usage: labels.py SHARD N -> data/case_b/ac/full/shard-<SHARD>.csv
(resumable per day). Order: validation days first, then training days in increasing order (small K usable early).
Ran as 3 shards x 10 workers (21 Oct)."""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

OUT = Path("data/case_b/ac/full")
JOBS = [("val", 20, p) for p in range(100)] + [("train", 10, p) for p in range(1000)]


def day_job(job):
    from tpm_for_investment_planning.case_b import acopf, garver
    pool, seed, position = job
    return [dict(pool=pool, seed=seed, position=position, config_index=i, **acopf.garver_day(plan, seed, position))
            for i, plan in enumerate(garver.configurations())]


if __name__ == "__main__":
    shard, shards = map(int, sys.argv[1:3])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"shard-{shard}.csv"
    done = set(map(tuple, pd.read_csv(path)[["pool", "position"]].drop_duplicates().to_numpy())) if path.exists() else set()
    todo = [j for j in JOBS[shard::shards] if (j[0], j[2]) not in done]
    print(f"shard {shard}: {len(todo)} days to label", flush=True)
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, rows in enumerate(pool.map(day_job, todo, chunksize=1), 1):
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            if n % 10 == 0:
                print(f"shard {shard}: {n}/{len(todo)} days", flush=True)
    print("done", flush=True)
