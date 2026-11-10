"""RTS-24 simulation rate (9 Nov): DC dispatch of all 864 plans on the first DAYS weather days of the training pool (load
draw 10, chunk 0), one process on one core, as rts24.run_pool computes the pools. Checks the shed ratios against the saved
train-s10 pool and writes data/case_b/rts24-864/simulation_timing.json (seconds per scenario under all plans).
  taskset -c CORE python experiments/rts24/time_simulation.py DAYS SCRATCH_DIR
"""
import json, os, socket, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import garver, rts24

days, scratch = int(sys.argv[1]), Path(sys.argv[2])
batches = -(-len(garver.configurations(rts24.CANDIDATES)) // 64)
started = time.perf_counter()
for b in range(batches):
    rts24._pool_job(str(scratch), 10, 0, b, 64, days)
seconds = time.perf_counter() - started
new = pd.concat(pd.read_parquet(f) for f in sorted((scratch / "seed-10/chunk-000").glob("batch-*.parquet")))
old = pd.concat(pd.read_parquet(f, columns=["date", "config_index", "shed_ratio"]) for f in sorted(Path("data/case_b/rts24-864/train-s10/seed-10/chunk-000").glob("batch-*.parquet")))
m = new.merge(old, on=["date", "config_index"], suffixes=("", "_saved"))
assert len(new) == days * 864 and len(m) == len(new), (len(new), len(m))
assert np.allclose(m.shed_ratio, m.shed_ratio_saved, atol=1e-6)
out = dict(days=days, plans=864, wall_seconds=seconds, seconds_per_scenario=seconds / days, seconds_per_plan_day=seconds / days / 864,
           host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), processes=1)
Path("data/case_b/rts24-864/simulation_timing.json").write_text(json.dumps(out, indent=1))
print(out)
