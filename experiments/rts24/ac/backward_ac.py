"""RTS-24 candidate pre-screen under AC (28 Oct; rule in notes/case_b_rts24_design.md, "AC pre-screen rule"): the DC
backward elimination (experiments/rts24/scenario/backward.py) under AC. Start from 2 added circuits on every corridor of
the DC pool; repeatedly remove the circuit whose removal saves the most cost while at most MAX_FAIL of the pre-screen's
300 days fail under AC. Evaluated on the days the unexpanded network fails under AC; final check on all 300.
  backward_ac.py WORKERS -> data/case_b/rts24/ac-probe/backward-ac.csv (one row per step, written as it goes)
"""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scenario"))  # the DC pre-screen's days and pool
import prescreen as dc_prescreen  # noqa: E402

OUT, TAU, MAX_FAIL = Path("data/case_b/rts24/ac-probe/backward-ac.csv"), 0.01, 6
_cache = {}


def inputs():
    if "days" not in _cache:
        from tpm_for_investment_planning.case_b import rts24
        net = rts24.transition()
        _cache["days"] = (net, *dc_prescreen.days(net))
    return _cache["days"]


def failed(args):
    """True when the plan sheds more than TAU of the day's energy under AC (or an hour does not converge)."""
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf
    plan, k = args
    net, loads, avail = inputs()
    shed = 0.0
    for h in range(24):
        s = acopf.rts24_shed_mw(plan, {b: v[k, h] for b, v in loads.items()}, {n: mw * avail[n][k, h] for n, (_, mw) in net.hubs.items()})
        if s is None:
            return True
        shed += s
    return shed / sum(v[k].sum() for v in loads.values()) > TAU


def failures(pool, plans, days):
    flags = list(pool.map(failed, [(p, k) for p in plans for k in days], chunksize=1))
    return [sum(flags[i * len(days):(i + 1) * len(days)]) for i in range(len(plans))]


if __name__ == "__main__":
    workers = int(sys.argv[1])
    import backward  # noqa: E402  the DC pool
    from tpm_for_investment_planning.case_b import rts24
    net = rts24.transition()
    all_days = list(range(300))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        base = list(pool.map(failed, [({}, k) for k in all_days], chunksize=1))
        hard = [k for k in all_days if base[k]]
        plan = {c: 2 for c in backward.POOL}
        current = failures(pool, [plan], hard)[0]
        rows = [dict(removed="", failing=current, cost=net.cost(plan), plan=dict(plan))]
        print(f"pool {backward.POOL}; {len(hard)} of 300 days fail unexpanded under AC; start: {current} failing, cost {net.cost(plan)}", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
        while True:
            options = [c for c in plan if plan[c] > 0]
            trials = [plan | {c: plan[c] - 1} for c in options]
            fails = failures(pool, trials, hard)
            ok = [k for k in range(len(options)) if fails[k] <= MAX_FAIL]
            if not ok:
                break
            best = max(ok, key=lambda k: (net.corridors[options[k]][3], -fails[k]))
            plan, current = {c: n for c, n in trials[best].items() if n > 0}, fails[best]
            rows.append(dict(removed=options[best], failing=current, cost=net.cost(plan), plan=dict(plan)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)
        full = failures(pool, [plan], all_days)[0]
    print(f"final plan {plan}, cost {net.cost(plan)}, failing days on all 300: {full} ({full / 300:.4f})", flush=True)
