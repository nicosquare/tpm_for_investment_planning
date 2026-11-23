"""Approximation error of the MILP encodings of a fitted mixture's risk P(event | decisions).

Both log-probabilities in the risk ratio are a log-sum-exp over components. sp-tpm encodes each one as
max + log(sum exp(term - max)) with N-point piecewise-linear exp and log curves ("pwl<N>"); dropping the log
term gives the max approximation of the original paper ("max", SPN-Max). One compiled record yields every
encoding, so the risks of all designs of a fit can be compared with the exact model risk directly.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from tpm.categorical_gurobi import evaluate_categorical_log_ratio

POINTS = (3, 5, 9, 17)


def instance_bound(records, grid) -> np.ndarray:
    """Design-specific bound on |log pwl risk - log exact risk|: for each query root,
    |H(Q) - log Q| + sum_j |E(u_j) - exp(u_j)| at the design's own shifted scores u_j (Q = sum_j E(u_j)),
    i.e. the local sum-node bound of the error-propagation argument without its worst case over children."""
    total = 0.0
    for q in evaluate_categorical_log_ratio(records, grid, details=True)["queries"]:
        total = total + np.abs(q["logarithm"] - np.log(q["total"])) + np.abs(q["exponential"] - np.exp(q["relative"])).sum(1)
    return total


def risks(records_by_points: dict, grid) -> dict[str, np.ndarray]:
    """{"exact", "max", "pwl<N>", "bound<N>"} -> value for every decision row of ``grid`` (integer category per decision);
    bound<N> is ``instance_bound`` of the N-point encoding."""
    den, num = evaluate_categorical_log_ratio(next(iter(records_by_points.values())), grid, details=True)["queries"]
    out = {"exact": np.exp(logsumexp(num["terms"], 1) - logsumexp(den["terms"], 1)),
           "max": np.exp(num["maximum"] - den["maximum"])}
    for points, records in records_by_points.items():
        out[f"pwl{points}"] = np.exp(evaluate_categorical_log_ratio(records, grid))
        out[f"bound{points}"] = instance_bound(records, grid)
    return out


def attach_max_only(milp, decisions, selectors, records, eps: float) -> None:
    """max_k num_k(x) - max_k den_k(x) <= log eps, with a_k(x) = intercept_k + sum_i table_i[k, x_i] linear in the
    one-hot selectors. The numerator max needs no binaries (an upper bound suffices); the denominator max needs one
    binary per component to pick the maximizing one."""
    import gurobipy as gp

    tables = [np.asarray(t) for t in records["tables"]]
    den, num = np.asarray(records["denominator"]), np.asarray(records["numerator"])
    for q, z, t in zip(decisions, selectors, tables):
        milp.addConstr(gp.quicksum(z) == 1)
        milp.addConstr(q == gp.quicksum(k * v for k, v in enumerate(z)))
    evidence = [gp.quicksum(float(t[k, j]) * v for t, z in zip(tables, selectors) for j, v in enumerate(z)) for k in range(len(den))]
    low = den + sum(t.min(1) for t in tables)
    high = den + sum(t.max(1) for t in tables)
    t_num = milp.addVar(lb=-gp.GRB.INFINITY, name="max_num")
    t_den = milp.addVar(lb=-gp.GRB.INFINITY, name="max_den")
    pick = milp.addVars(len(den), vtype=gp.GRB.BINARY, name="max_pick")
    milp.addConstr(pick.sum() == 1)
    for k in range(len(den)):
        milp.addConstr(t_num >= num[k] + evidence[k])
        milp.addConstr(t_den <= den[k] + evidence[k] + (high.max() - low[k]) * (1 - pick[k]))
    milp.addConstr(t_num - t_den <= float(np.log(eps)))


def _fit(case: str, fit_dir):
    """(model, grid of decision indices, design ids, design costs) of a Case A or Case B fit folder."""
    if case == "a":
        from .case_a.milp import load_fit

        model, batteries, solars, (battery_cost, solar_cost) = load_fit(fit_dir)
        grid = np.array([(b, s) for b in range(len(batteries)) for s in range(len(solars))])
        ids = [f"{batteries[b]}|{solars[s]}" for b, s in grid]
        return model, grid, ids, np.array([battery_cost[b] + solar_cost[s] for b, s in grid])
    from .case_b import garver
    from .case_b.milp import load_fit
    from .case_b.model import CORRIDORS

    if case == "rts24":
        from .case_b import rts24

        plans, net = garver.configurations(rts24.CANDIDATES), rts24.transition()
        grid = np.array([[p[c] for c in rts24.CANDIDATES] for p in plans])
        return load_fit(fit_dir), grid, list(range(len(plans))), np.array([net.cost(p) for p in plans])

    plans = garver.configurations()
    grid = np.array([[p[c] for c in CORRIDORS] for p in plans])
    return load_fit(fit_dir), grid, list(range(len(plans))), np.array([garver.investment_cost(p) for p in plans])


def risk_table(case: str, sweep_dir, output_csv) -> None:
    """Risk of every design of every fit under each encoding; one row per (fit, design)."""
    import pandas as pd
    from pathlib import Path

    from .case_a.milp import log_ratio_records

    frames = []
    for fit in sorted(Path(sweep_dir).glob("days-*/trial-*/fit.json")):
        model, grid, ids, cost = _fit(case, fit.parent)
        frame = pd.DataFrame(risks({p: log_ratio_records(model, None, p) for p in POINTS}, grid))
        frames.append(frame.assign(days=int(fit.parent.parent.name[5:]), trial=int(fit.parent.name[6:]), design=ids, cost=cost))
    pd.concat(frames, ignore_index=True).to_csv(output_csv, index=False)


def _solve_one(case: str, fit_dir: str, out: str, eps: float, encoding: str, points: int, threads: int) -> str:
    import json
    from pathlib import Path

    from .case_a.milp import solve as solve_a
    from .case_b.milp import solve as solve_b

    result = (solve_a if case == "a" else solve_b)(fit_dir, eps, threads=threads, encoding=encoding, points=points)
    path = Path(out) / f"{encoding}{points if encoding == 'pwl' else ''}-eps{eps:g}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return f"{path} status={result['status']} {result['solve_seconds']:.0f}s"


def solve_batch(case: str, sweep_dir, out_dir, days, trials, epsilons, *, workers=3, threads=3) -> None:
    """MILPs of fits (days, trials) under every encoding (pwl at each of POINTS, and max); skips existing results."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from pathlib import Path

    encodings = [("pwl", p) for p in POINTS] + [("max", 9)]
    tasks = []
    for d in days:
        for t in trials:
            fit, out = Path(sweep_dir) / f"days-{d}" / f"trial-{t}", Path(out_dir) / f"days-{d}" / f"trial-{t}"
            for eps in epsilons:
                for encoding, points in encodings:
                    name = f"{encoding}{points if encoding == 'pwl' else ''}-eps{eps:g}.json"
                    if (fit / "fit.json").exists() and not (out / name).exists():
                        tasks.append((case, str(fit), str(out), eps, encoding, points, threads))
    print(f"{len(tasks)} MILPs to solve", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for done in as_completed([pool.submit(_solve_one, *task) for task in tasks]):
            print(done.result(), flush=True)


if __name__ == "__main__":
    import argparse

    ints = lambda t: [int(v) for v in t.split(",")]
    parser = argparse.ArgumentParser(prog="python -m tpm_for_investment_planning.encoding")
    stage = parser.add_subparsers(dest="stage", required=True)
    table = stage.add_parser("table"); table.add_argument("case", choices="ab"); table.add_argument("sweep_dir"); table.add_argument("output_csv")
    milps = stage.add_parser("milps"); milps.add_argument("case", choices="ab"); milps.add_argument("sweep_dir"); milps.add_argument("output_dir")
    milps.add_argument("--days", type=ints, required=True); milps.add_argument("--trials", type=ints, required=True)
    milps.add_argument("--eps", type=lambda t: [float(v) for v in t.split(",")], default=[0.01, 0.05, 0.10])
    milps.add_argument("--workers", type=int, default=3); milps.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "table":
        risk_table(args.case, args.sweep_dir, args.output_csv)
    else:
        solve_batch(args.case, args.sweep_dir, args.output_dir, args.days, args.trials, args.eps, workers=args.workers, threads=args.threads)


def group_cut_callback(selectors, oracle_records, eps: float):
    """Gurobi callback adding sp-tpm's categorical group no-good cuts (the follow-up ICLR paper's callback cuts).

    At each solved node relaxation the decision selectors are rounded (argmax per decision) to a candidate order; if the
    compiled PWL risk of that order exceeds eps, ``CategoricalGroupSeparator`` certifies a Cartesian group of
    categories around it that all exceed eps, and the cut  sum_i sum_{q in G_i} z_iq <= n - 1  excludes that group.
    The cuts never remove a design the encoded constraint accepts, so they only speed up search (user cuts, which need
    ``Params.PreCrush = 1``). ``oracle_records``: compiled records with the same curve points and no log limit."""
    import math

    import gurobipy as gp
    from tpm.categorical_gurobi import CategoricalGroupSeparator

    separator = CategoricalGroupSeparator(
        lambda orders: evaluate_categorical_log_ratio(oracle_records, orders), [list(range(len(z))) for z in selectors],
        lambda orders: np.ones(len(orders), dtype=bool), math.log(eps))
    stats, seen = dict(candidates=0, cuts=0, excluded_orders=0), set()

    def callback(model, where):
        if where != gp.GRB.Callback.MIPNODE or model.cbGet(gp.GRB.Callback.MIPNODE_STATUS) != gp.GRB.OPTIMAL:
            return
        origin = tuple(int(np.argmax(model.cbGetNodeRel(z))) for z in selectors)
        if origin in seen:
            return
        seen.add(origin)
        stats["candidates"] += 1
        certificate = separator.certify(origin)
        if certificate is None:
            return
        model.cbCut(gp.quicksum(z[q] for z, group in zip(selectors, certificate["groups"]) for q in group) <= len(selectors) - 1)
        stats["cuts"] += 1
        stats["excluded_orders"] += certificate["cartesian_size"]

    return callback, stats


# The PWL log-ratio errs both ways (log(pwl / exact) within about +-0.17 with 9 points, 26 Oct): attached at eps it
# accepts plans whose exact model risk exceeds eps and rejects some below it. The MILP therefore attaches it at
# eps * exp(PWL_MARGIN), above every over-estimate, and exact_cut_callback enforces the exact risk <= eps.
PWL_MARGIN = 0.25  # shortcut: fixed, checked on Case A, Garver and RTS-24 fits (largest over-estimate 0.12); on a new
# instance take the max of instance_bound over its plans for a guarantee


def exact_cut_callback(selectors, exact_risk, eps: float):
    """Gurobi callback: a lazy cut on every incumbent whose exact model risk exceeds eps, so the returned plan meets eps
    under the model itself, not only under its PWL encoding (needs ``Params.LazyConstraints = 1``). The cut excludes
    the largest Cartesian group around the incumbent whose plans all exceed eps exactly (sp-tpm's
    CategoricalGroupSeparator with the exact risk as oracle), as group_cut_callback does for the PWL risk.
    ``exact_risk(orders)``: the model's P(failure | plan) for an (n x decisions) array of category indices."""
    import math

    import gurobipy as gp
    from tpm.categorical_gurobi import CategoricalGroupSeparator

    separator = CategoricalGroupSeparator(lambda orders: np.log(exact_risk(np.asarray(orders))), [list(range(len(z))) for z in selectors],
                                          lambda orders: np.ones(len(orders), dtype=bool), math.log(eps))
    stats = dict(incumbents=0, cuts=0, excluded_orders=0)

    def callback(model, where):
        if where != gp.GRB.Callback.MIPSOL:
            return
        orders = tuple(int(np.argmax(model.cbGetSolution(z))) for z in selectors)
        stats["incumbents"] += 1
        certificate = separator.certify(orders)  # None when the incumbent meets eps exactly
        if certificate is None:
            return
        model.cbLazy(gp.quicksum(z[q] for z, group in zip(selectors, certificate["groups"]) for q in group) <= len(selectors) - 1)
        stats["cuts"] += 1
        stats["excluded_orders"] += certificate["cartesian_size"]

    return callback, stats


def callbacks(*pairs):
    """One Gurobi callback running every (callback, stats) pair given (None entries skipped), and their stats."""
    active = [p for p in pairs if p is not None]
    return (lambda model, where: [cb(model, where) for cb, _ in active]), [s for _, s in active]
