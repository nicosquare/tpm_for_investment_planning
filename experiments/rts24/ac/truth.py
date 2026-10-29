"""AC truth of the RTS-24 instance (864 plans), as Garver-AC (experiments/garver_ac/truth.py): every plan's AC failure-day
rate on the first N days of a fixed nested order of the reference days (load draw 0, the DC truth-s0 days; numpy
default_rng(0) permutation of the 6,938 days). Stage 1 (29 Oct): N = 200 for every plan; plans whose interval still
contains an eps of the campaign get more days later, extending the same order.

  truth.py N SHARD SHARDS WORKERS -> data/case_b/rts24-864/ac/truth/shard-<SHARD>.csv (rows as labels.py, pool "truth");
  resumable per day.
"""
import multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import day_job  # noqa: E402

OUT = Path("data/case_b/rts24-864/ac/truth")
ORDER = [int(p) for p in np.random.default_rng(0).permutation(6938)]

if __name__ == "__main__":
    n, shard, shards, workers = map(int, sys.argv[1:5])
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in OUT.glob("shard-*.csv"):
        done |= set(pd.read_csv(f, usecols=["position"]).position)
    todo = [("truth", 0, p) for p in ORDER[:n][shard::shards] if p not in done]
    path = OUT / f"shard-{shard}.csv"
    print(f"shard {shard}: {len(todo)} days to label", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for k, rows in enumerate(pool.map(day_job, todo, chunksize=1), 1):
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"shard {shard}: {k}/{len(todo)} days", flush=True)
    print("done", flush=True)
