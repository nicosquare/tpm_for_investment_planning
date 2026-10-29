"""Superseded (28 Oct): run before the model fix in acopf.rts24_case (cable reactors, installed capacitors).
RTS-24 AC voltage-support calibration (28 Oct; rule in notes/case_b_rts24_design.md, "AC model"): AC failure-day
rate of the all-projects plan on the window probe's 200 truth days for bank sizes f in GRID x peak reactive demand.
The rule picks the smallest f with an AC rate within 2 points of the plan's DC rate. For information only (not used by
the rule), the same for the DC optima at eps 0.05 and 0.10.
  calibrate.py WORKERS -> data/case_b/rts24/ac-probe/calibrate.csv
"""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, TAU, GRID = Path("data/case_b/rts24"), 0.01, (1.0, 1.5, 2.0, 3.0, 4.0)
RULE_PLAN, INFO_PLANS = 1535, (242, 34)  # all projects; DC optima at eps 0.05 (cost 170) and 0.10 (cost 104)


def job(args):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, garver, rts24
    index, position, f = args
    net = rts24.transition()
    plan = garver.configurations(rts24.CANDIDATES_DC)[index]
    dates, loads, avail = rts24.day_inputs(net, 0, position // 500)
    k = position % 500
    shed, unresolved = 0.0, 0
    for h in range(24):
        hour = {b: v[k, h] for b, v in loads.items()}
        s = acopf.rts24_shed_mw(plan, hour, {n: mw * avail[n][k, h] for n, (_, mw) in net.hubs.items()}, shunt_fraction=f)
        unresolved += s is None
        shed += s or 0.0
    return dict(config_index=index, position=position, f=f, ac_ratio=shed / sum(v[k].sum() for v in loads.values()), unresolved_hours=unresolved)


if __name__ == "__main__":
    workers = int(sys.argv[1])
    days = np.random.default_rng(0).permutation(6938)[:200]  # the window probe's days
    jobs = [(i, int(d), f) for f in GRID for i in (RULE_PLAN, *INFO_PLANS) for d in days]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        out = pd.DataFrame(pool.map(job, jobs, chunksize=4))
    out.to_csv(ROOT / "ac-probe/calibrate.csv", index=False)
    out["fail"] = (out.ac_ratio > TAU) | (out.unresolved_hours > 0)
    table = out.pivot_table(index="f", columns="config_index", values="fail", aggfunc="mean").round(3)
    print(table.to_string())
    dc = 0.005  # the all-projects plan's DC rate on these 200 days (window probe)
    ok = table.index[table[RULE_PLAN] <= dc + 0.02]
    print("rule: smallest f with the all-projects plan within 2 points of DC:", ok.min() if len(ok) else "none in the grid")
