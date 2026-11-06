"""AC labels of the RTS-24 instance (864 plans, rts24.CANDIDATES), as Garver-AC (experiments/garver_ac/labels.py): every
plan on the first 100 days of the validation pool (load draw 20; checkpoint selection) and the first 2,000 days of the
training pool (load draw 10; the DC campaign's 2,000-day pool, so AC trials draw from the same days as DC trials; days
1,000-1,999 added 31 Oct so K = 500 and 1,000 get distinct trials).
A day fails when the AC OPF (acopf.rts24_shed_mw, Ipopt) sheds more than 1% of its energy or an hour does not converge.
Order: validation days first, then training days in increasing order (small K usable early).
6 Nov (global protocol): validation days 100-1,999 added, so the TPM-AC margin validates on the same draws from the
2,000-day validation pool as the DC margin and conservative SAA; days already labelled in any shard file are skipped.

  labels.py SHARD N WORKERS -> data/case_b/rts24-864/ac/labels/shard-<SHARD>.csv (one row per day and plan: ac_ratio,
  unresolved_hours); resumable per day. On the cluster: experiments/rts24/ac/labels.sbatch.
"""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

OUT = Path("data/case_b/rts24-864/ac/labels")
JOBS = [("val", 20, p) for p in range(100)] + [("train", 10, p) for p in range(2000)] + [("val", 20, p) for p in range(100, 2000)]


def day_job(job):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, garver, rts24
    pool, seed, position, *subset = job  # subset: optional tuple of config indices (truth.py extensions)
    net = rts24.transition()
    dates, loads, avail = rts24.day_inputs(net, seed, position // 500)
    k = position % 500
    hours = [({b: v[k, h] for b, v in loads.items()}, {n: mw * avail[n][k, h] for n, (_, mw) in net.hubs.items()}) for h in range(24)]
    demand = sum(v[k].sum() for v in loads.values())
    rows = []
    for i, plan in enumerate(garver.configurations(rts24.CANDIDATES)):
        if subset and i not in subset[0]:
            continue
        shed = [acopf.rts24_shed_mw(plan, l, hubs) for l, hubs in hours]
        rows.append(dict(pool=pool, seed=seed, position=position, date=dates[k], config_index=i,
                         ac_ratio=sum(s or 0.0 for s in shed) / demand, unresolved_hours=sum(s is None for s in shed)))
    return rows


if __name__ == "__main__":
    shard, shards, workers = map(int, sys.argv[1:4])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"shard-{shard}.csv"
    done = set()  # every shard file, so a changed job list never relabels a day
    for f in OUT.glob("shard-*.csv"):
        done |= set(map(tuple, pd.read_csv(f, usecols=["pool", "position"]).drop_duplicates().to_numpy()))
    todo = [j for j in JOBS[shard::shards] if (j[0], j[2]) not in done]
    print(f"shard {shard}: {len(todo)} days to label", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, rows in enumerate(pool.map(day_job, todo, chunksize=1), 1):
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"shard {shard}: {n}/{len(todo)} days", flush=True)
    print("done", flush=True)
