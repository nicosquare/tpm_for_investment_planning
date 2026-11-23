"""AC label rates (9 Nov): one process on one core labels a sample of days already labelled (Garver: DAYS days x all 96
plans; RTS-24: DAYS days x PLANS evenly spaced plans of 864) with the label code of the campaigns, checks the result
against the saved labels and writes data/case_b/ac_label_timing.json (seconds per plan-day and per scenario under all plans).
  taskset -c CORE python experiments/time_ac_labels.py DAYS PLANS
"""
import importlib.util, json, os, socket, sys, time
from pathlib import Path

import numpy as np
import pandas as pd


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem + "_t", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


days, n_plans = int(sys.argv[1]), int(sys.argv[2])
out = {}
# Garver: training-pool days of the merged label file
g = module("experiments/garver_ac/labels.py")
saved = pd.read_csv("data/case_b/ac/full/shard-merged.csv")
positions = sorted(saved[saved.pool == "train"].position.unique())[:days]
started = time.perf_counter()
rows = pd.DataFrame([r for p in positions for r in g.day_job(("train", 10, p))])
seconds = time.perf_counter() - started
m = rows.merge(saved, on=["pool", "position", "config_index"], suffixes=("", "_saved"))
assert len(m) == len(rows) == 96 * days and np.allclose(m.ac_ratio, m.ac_ratio_saved, atol=1e-6)
out["garver"] = dict(days=days, plans=96, wall_seconds=seconds, seconds_per_plan_day=seconds / days / 96, seconds_per_scenario=seconds / days)
print(out, flush=True)
# RTS-24: training-pool days, a subset of plans
r = module("experiments/rts24/ac/labels.py")
saved = pd.concat(pd.read_csv(f) for f in Path("data/case_b/rts24-864/ac/labels").glob("shard-*.csv"))
saved = saved[saved.pool == "train"]
positions = sorted(saved.position.unique())[:days]
subset = tuple(np.linspace(0, 863, n_plans).round().astype(int).tolist())
started = time.perf_counter()
rows = pd.DataFrame([x for p in positions for x in r.day_job(("train", 10, p, subset))])
seconds = time.perf_counter() - started
m = rows.merge(saved, on=["pool", "position", "config_index"], suffixes=("", "_saved"))
assert len(m) == len(rows) == n_plans * days and np.allclose(m.ac_ratio, m.ac_ratio_saved, atol=1e-5)
per = seconds / days / n_plans
out["rts24"] = dict(days=days, plans_timed=n_plans, wall_seconds=seconds, seconds_per_plan_day=per, seconds_per_scenario=per * 864)
out.update(host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), processes=1)
Path("data/case_b/ac_label_timing.json").write_text(json.dumps(out, indent=1))
print(out)
