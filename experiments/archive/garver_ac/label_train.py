"""TPM-AC training labels: AC shed ratio for 8 random plans on each of 500 random training-pool days (load seed 10, the
draw the DC TPM pool uses). Usage: label_train.py SHARD N  -> data/case_b/ac/train/shard-<SHARD>.csv (resumable per day).
Run two shards on two 10-core blocks: taskset -c 10-19 ... 0 2 and taskset -c 40-49 ... 1 2."""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path("data/case_b/ac/train")
DAYS, PLANS_PER_DAY, SEED = 500, 8, 7


def day_job(position):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, garver, model
    plans = garver.configurations()
    picks = np.random.default_rng([SEED, int(position)]).choice(len(plans), PLANS_PER_DAY, replace=False)
    dates, cf, loads = model.day_hours(10, position // 500)
    k = position % 500
    demand = sum(loads[b][k].sum() for b in loads)
    rows = []
    for i in picks:
        shed, unresolved = 0.0, 0
        for h in range(24):
            s = acopf.shed_mw(plans[i], {b: loads[b][k, h] for b in loads}, garver.WIND_MW6 * cf[k, h])
            unresolved += s is None
            shed += s or 0.0
        rows.append(dict(position=int(position), date=dates[k], config_index=int(i), ac_ratio=shed / demand, unresolved_hours=unresolved))
    return rows


if __name__ == "__main__":
    shard, shards = map(int, sys.argv[1:3])
    days = np.random.default_rng(SEED).permutation(6938)[:DAYS][shard::shards]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"shard-{shard}.csv"
    done = set(pd.read_csv(path).position) if path.exists() else set()
    todo = [int(d) for d in days if int(d) not in done]
    print(f"shard {shard}: {len(todo)} days to label", flush=True)
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, rows in enumerate(pool.map(day_job, todo, chunksize=1), 1):
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            if n % 25 == 0:
                print(f"shard {shard}: {n}/{len(todo)} days", flush=True)
    print("done", flush=True)
