"""Native-load RTS-24, step 2 (notes/case_b_rts24_design.md, "Native-load instance"): transition scenario calibrated under
AC. For every retirement pair (south s, north n) of the grid, the AC and DC failure-day rates of the unexpanded network
and of the maximal network (one added circuit on every corridor) on 300 random weather days (load draw 0).
Chosen: among pairs whose maximal network fails on at most 0.5% of days under AC, the one whose unexpanded AC rate is
closest to 20% (ties: smaller retirements).
  calibrate.py WORKERS -> data/case_b/rts24-native/calibrate.csv
"""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

OUT, TAU = Path("data/case_b/rts24-native"), 0.01
SOUTH, NORTH = (0.2, 0.3, 0.4, 0.5, 0.6), (0.1, 0.2, 0.3)


def job(args):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, network, rts24
    s, n, which, position = args
    net = rts24.transition(scale=1.0, south=s, north=n)
    plan = {} if which == "unexpanded" else {c: 1 for c in net.corridors}
    dates, loads, avail = rts24.day_inputs(net, 0, position // 500)
    k = position % 500
    shed, unresolved = 0.0, 0
    for h in range(24):
        hour = {b: v[k, h] for b, v in loads.items()}
        r = acopf.rts24_shed_mw(plan, hour, {m: mw * avail[m][k, h] for m, (_, mw) in net.hubs.items()}, shunt_fraction=0.0,
                                scale=1.0, south=s, north=n)
        unresolved += r is None
        shed += r or 0.0
    demand = sum(v[k].sum() for v in loads.values())
    dc_net = network.Network(net.buses, net.load_mw, net.gen_max_mw, net.corridors, {c: 1 for c in net.corridors}, net.hubs, net.base_mva)
    dc = network.shed_ratio(dc_net, plan, {b: v[k:k + 1] for b, v in loads.items()}, {m: v[k:k + 1] for m, v in avail.items()})[0]
    return dict(south=s, north=n, network=which, position=position, ac_ratio=shed / demand, unresolved_hours=unresolved, dc_ratio=dc)


if __name__ == "__main__":
    workers = int(sys.argv[1])
    days = np.random.default_rng(0).permutation(6938)[:300]
    jobs = [(s, n, w, int(d)) for s, n in product(SOUTH, NORTH) for w in ("unexpanded", "maximal") for d in days]
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        out = pd.DataFrame(pool.map(job, jobs, chunksize=4))
    out.to_csv(OUT / "calibrate.csv", index=False)
    out["ac_fail"] = (out.ac_ratio > TAU) | (out.unresolved_hours > 0)
    out["dc_fail"] = out.dc_ratio > TAU
    t = out.pivot_table(index=["south", "north"], columns="network", values=["ac_fail", "dc_fail"], aggfunc="mean").round(3)
    print(t.to_string())
    ok = t[t[("ac_fail", "maximal")] <= 0.005]
    if len(ok):
        pick = (ok[("ac_fail", "unexpanded")] - 0.20).abs().sort_values(kind="stable").index[0]
        print("chosen (south, north):", pick)
    else:
        print("no pair meets the maximal-network condition")
