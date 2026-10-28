"""RTS-24 pre-screen, third pass (25 Oct): backward elimination for eps 0.01. Start from 2 circuits on every corridor of
the pool (greedy path, top single additions, Fang and Hill's 14); repeatedly remove the circuit whose removal saves the
most cost while at most 1 of the pre-screen's 300 days fails. Evaluated on the days that fail without new lines (only
they can fail with lines added... checked at the end on all 300). -> data/case_b/rts24/backward.csv"""
import multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling prescreen.py, also for spawned workers
import prescreen  # noqa: E402

from tpm_for_investment_planning.case_b import network, rts24  # noqa: E402

SINGLE = pd.read_csv("data/case_b/rts24/prescreen.csv")
GREEDY = ("11-13", "3-24", "6-10", "10-11", "14-16", "7-8")
POOL = sorted(set(GREEDY) | set(SINGLE[SINGLE.gain > 0].corridor) | set(rts24.PUBLISHED))
_cache = {}


def hard_days():
    if "hard" not in _cache:
        net = prescreen.scenario()
        loads, avail = prescreen.days(net)
        base = network.shed_ratio(net, {}, loads, avail)
        keep = np.flatnonzero(base > 0.01)
        _cache["hard"] = (net, {b: v[keep] for b, v in loads.items()}, {k: v[keep] for k, v in avail.items()})
    return _cache["hard"]


def failures(plan):
    net, loads, avail = hard_days()
    return int((network.shed_ratio(net, plan, loads, avail) > 0.01).sum())


if __name__ == "__main__":
    net = prescreen.scenario()
    plan, rows = {c: 2 for c in POOL}, []
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        current = failures(plan)
        print(f"pool {POOL}; start: {current} failing hard days, cost {net.cost(plan)}", flush=True)
        while True:
            options = [c for c in plan if plan[c] > 0]
            trials = [plan | {c: plan[c] - 1} for c in options]
            fails = list(pool.map(failures, trials))
            ok = [k for k in range(len(options)) if fails[k] <= 1]
            if not ok:
                break
            best = max(ok, key=lambda k: (net.corridors[options[k]][3], -fails[k]))
            plan, current = {c: n for c, n in trials[best].items() if n > 0}, fails[best]
            rows.append(dict(removed=options[best], failing=current, cost=net.cost(plan), plan=dict(plan)))
            print(rows[-1], flush=True)
    loads, avail = prescreen.days(net)
    full = float(np.mean(network.shed_ratio(net, plan, loads, avail) > 0.01))
    print(f"final plan {plan}, cost {net.cost(plan)}, failure share on all 300 days {full:.4f}", flush=True)
    pd.DataFrame(rows).to_csv("data/case_b/rts24/backward.csv", index=False)
