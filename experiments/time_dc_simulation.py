"""DC simulation rates of solar-storage and Garver on one core (10 Nov), as RTS-24's (experiments/rts24/time_simulation.py):
seconds to simulate one scenario under every candidate plan, single process.
  Garver: every plan on the 500 days of training-pool chunk 0 (load seed 10), case_b.study._simulate; checked against the
          saved train-s10 pool.
  Solar-storage: case_a.study.generate on DAYS days for all 225 plans (seed 13, as the training pool).
  taskset -c CORE python experiments/time_dc_simulation.py garver|solar_storage DAYS SCRATCH_DIR -> data/experiments/dc_simulation_timing.json
"""
import json, os, socket, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_a import study as study_a
from tpm_for_investment_planning.case_b import garver, study

def garver_rate(scratch):
    started = time.perf_counter()
    for i in range(len(garver.configurations())):
        study._simulate(str(scratch / "garver"), 10, 0, 500, i, garver.FIRM_MW6)
    seconds = time.perf_counter() - started
    for i in (0, 47, 95):
        new = pd.read_parquet(scratch / f"garver/seed-10/chunk-000/config-{i:03d}.parquet")
        old = pd.read_parquet(f"data/case_b/train-s10/seed-10/chunk-000/config-{i:03d}.parquet")
        assert len(new) == len(old) == 500 and np.allclose(new.shed_ratio, old.shed_ratio, atol=1e-9)
    return dict(days=500, plans=96, wall_seconds=seconds, seconds_per_scenario=seconds / 500)


def solar_rate(days, scratch):
    started = time.perf_counter()
    study_a.generate(days, scratch / "solar")  # oel's process pool shares the pinned core: wall time = core time
    seconds = time.perf_counter() - started
    return dict(days=days, plans=225, wall_seconds=seconds, seconds_per_scenario=seconds / days)


if __name__ == "__main__":  # oel starts its workers with spawn, which re-runs this file
    stage, days, scratch = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    path = Path("data/experiments/dc_simulation_timing.json")
    out = json.loads(path.read_text()) if path.exists() else {}
    out.update(host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)))
    out[stage] = garver_rate(scratch) if stage == "garver" else solar_rate(days, scratch)
    path.write_text(json.dumps(out, indent=1))
    print(out)
