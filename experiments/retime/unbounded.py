"""SAA beyond the one-hour budget (26 Nov, asked by Jakub for Table VI): how long the solves that reach the budget
take with a 24-hour hard stop. Same calls as retime.solve_saa (plain SAA at floor(eps K) failure days, tie-break
included), 8 threads, one thread per physical core, on the ciai CPU nodes of Table VI (AMD EPYC 7742).

Solves: trial 0 of the cells whose median reached the budget, at each eps; RTS-24 K = 200 at 5% finished within the
hour and is left out. Gurobi logs every 5 minutes, so an unfinished solve still reports its gap over time.

    unbounded.py list                 the solves and their output files
    unbounded.py run INDEX CPUS       one solve (INDEX into list), pinned to CPUS, e.g. 0-7; skips a finished one
    unbounded.py run INDEX CPUS 10    the same with a 10 s limit, as a smoke test (written to a test folder)

Outputs: data/retime-unbounded/<case>/days-K/trial-0/eps<eps>.{json,log}
"""
import json, math, os, socket, sys, time
from pathlib import Path

LIMIT, THREADS, LOG_EVERY = 86400.0, 8, 300
SOLVES = [("garver-dc", 1000, e) for e in (0.01, 0.05, 0.10)] + [("rts24-dc", 1000, e) for e in (0.01, 0.05, 0.10)] \
    + [("rts24-dc", 200, e) for e in (0.01, 0.10)]
TRIAL = 0


def target(i, test=False):
    case, k, eps = SOLVES[i]
    return Path("data/retime-unbounded" + ("-test" if test else "")) / case / f"days-{k}" / f"trial-{TRIAL}" / f"eps{eps:g}"  # a folder stem; files get .json/.log appended (with_suffix would eat ".05")


def with_log(path):
    """saa.solve switches Gurobi's output off; turn it back on, into a log file, at every optimize (solve + tie-break)."""
    import gurobipy as gp
    optimize = gp.Model.optimize

    def logged(model, *args):
        model.Params.OutputFlag, model.Params.LogToConsole = 1, 0
        model.Params.LogFile, model.Params.DisplayInterval = str(path), LOG_EVERY
        return optimize(model, *args)
    gp.Model.optimize = logged


def solve(case, k, eps, limit):
    from tpm_for_investment_planning.case_b import saa
    count = int(math.floor(eps * k + 1e-9))
    alpha = (count + 0.5) / k  # any alpha with floor(alpha K) = count, as retime.solve_saa
    if case == "garver-dc":
        from tpm_for_investment_planning.case_b.model import load_pool, saa_inputs, training_days
        loads, cf = saa_inputs(training_days(load_pool("data/case_b/train-s10"), k, TRIAL))
        return saa.solve(loads, cf, alpha, time_limit=limit, threads=THREADS)
    import importlib.util
    from tpm_for_investment_planning.case_b import rts24
    spec = importlib.util.spec_from_file_location("rts24_campaign", "experiments/rts24/campaign.py")
    c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
    loads, avail = c.inputs(c.training_days(k, TRIAL), 10)
    return saa.solve(loads, None, alpha, net=rts24.transition(), availability=avail, threads=THREADS, time_limit=limit)


def run(i, cpus, limit=LIMIT):
    test = limit != LIMIT
    out = target(i, test)
    if Path(f"{out}.json").exists():
        print("done already:", out); return
    out.parent.mkdir(parents=True, exist_ok=True)
    with_log(Path(f"{out}.log"))
    started = time.perf_counter()
    r = solve(*SOLVES[i], limit)
    r = dict(r, unbounded=dict(host=socket.gethostname(), cpus=cpus, threads=THREADS, time_limit=limit,
                               wall_seconds=time.perf_counter() - started, trial=TRIAL))
    Path(f"{out}.json").write_text(json.dumps(r, indent=1, default=str))
    print(out, r.get("status"), round(r["unbounded"]["wall_seconds"]))


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for i, s in enumerate(SOLVES):
            print(i, *s, target(i))
    else:
        run(int(sys.argv[2]), sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else LIMIT)
