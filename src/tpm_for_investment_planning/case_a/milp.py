"""Case A chance-constrained investment MILP with the fitted mixture attached.

minimize battery cost + PV cost  s.t.  P(y = 1 | battery, solar) <= eps

The mixture enters through sp-tpm's categorical log-ratio graphs (9-point
piecewise-linear exp/log per component, Gurobi), as in tpm_for_sp's
newsvendor_tpm/compiler.py: denominator = log mixture weights with the
Gaussian and event columns marginalized, numerator = denominator + log
P(y = 1 | component), and one log table per decision.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tpm import build_categorical_mixture, categorical_mixture_parameters
from tpm.categorical_gurobi import (
    attach_categorical_log_ratio,
    compile_categorical_log_ratio,
    curves,
    evaluate_categorical_log_ratio,
)

from ..encoding import PWL_MARGIN, attach_max_only, callbacks, exact_cut_callback, group_cut_callback
from .model import conditional_risk, model_config
from .study import BATTERY_UNIT, PANEL_UNIT


def load_fit(fit_dir):
    """The fitted mixture, its design grid (option ids in category order) and option costs."""
    fit_dir = Path(fit_dir)
    risk = pd.read_csv(fit_dir / "risk.csv")
    batteries = list(dict.fromkeys(risk.battery_option_id))
    solars = list(dict.fromkeys(risk.solar_option_id))
    shape = (len(batteries), len(solars))
    meta = json.loads((fit_dir / "fit.json").read_text())
    config = model_config(meta["components"], shape, meta.get("uncertainty", "daily"), meta.get("floor_scale", 1.0))
    model = build_categorical_mixture(config, device="cpu")
    model.load_state_dict(torch.load(fit_dir / "model.pt", map_location="cpu"))
    model.eval()
    costs = (
        np.array([BATTERY_UNIT["cost"] * int(o.split("-")[1]) for o in batteries]),
        np.array([PANEL_UNIT["cost"] * int(o.split("-")[1]) for o in solars]),
    )
    return model, batteries, solars, costs


def log_ratio_records(model, eps: float | None, points: int = 9):
    """sp-tpm's compiled log-ratio graphs; ``points`` per piecewise-linear exp/log curve (sp-tpm's default is 9)."""
    with torch.no_grad():
        parameters = categorical_mixture_parameters(model)
        denominator = torch.log_softmax(parameters["mixture_logits"], 0)
        *decision_logits, event_logits = parameters["category_logits"]
        numerator = denominator + torch.log_softmax(event_logits, 1)[:, 1]
        tables = [torch.log_softmax(logits, 1).numpy() for logits in decision_logits]
    return compile_categorical_log_ratio(
        denominator.numpy(), numerator.numpy(), tables, log_limit=None if eps is None else math.log(eps),
        curve_values=curves(len(denominator), points),
    )


def solve(fit_dir, eps: float, *, time_limit: float = 600.0, threads: int = 3, encoding: str = "pwl", points: int = 9,
          cuts: bool = False, exact: bool = True, numeric_focus: int = 0) -> dict:
    """Solve the MILP and compare it with enumerating the model's exact and PWL risks. ``encoding``: "pwl" (sp-tpm,
    ``points`` per curve) or "max" (max approximation, the original paper's SPN-Max). ``cuts``: add the categorical
    group no-good cuts (``encoding.group_cut_callback``). ``exact`` (canonical since 26 Oct): the PWL is attached at
    eps * exp(PWL_MARGIN) and every incumbent's exact model risk is checked against eps (``encoding.exact_cut_callback``)."""
    import gurobipy as gp

    model, batteries, solars, (battery_cost, solar_cost) = load_fit(fit_dir)
    started = time.perf_counter()
    exact = exact and encoding == "pwl"  # the max encoding is the original paper's baseline, scored as it is
    limit = eps * math.exp(PWL_MARGIN) if exact else eps
    records = log_ratio_records(model, limit, points)
    compile_seconds = time.perf_counter() - started

    milp = gp.Model("case-a")
    milp.Params.OutputFlag = 0
    milp.Params.TimeLimit = time_limit
    milp.Params.Threads = threads
    milp.Params.NumericFocus = numeric_focus  # 3 cures the uncut misses of the exact check alone (5 Nov)
    selectors = [
        [milp.addVar(vtype=gp.GRB.BINARY, name=f"battery_{k}") for k in range(len(batteries))],
        [milp.addVar(vtype=gp.GRB.BINARY, name=f"solar_{k}") for k in range(len(solars))],
    ]
    decisions = [
        milp.addVar(vtype=gp.GRB.INTEGER, lb=0, ub=len(batteries) - 1, name="battery"),
        milp.addVar(vtype=gp.GRB.INTEGER, lb=0, ub=len(solars) - 1, name="solar"),
    ]
    if encoding == "max":
        attach_max_only(milp, decisions, selectors, records, eps)
    else:
        attach_categorical_log_ratio(milp, decisions, selectors, records)
    milp.setObjective(
        gp.quicksum(c * z for c, z in zip(battery_cost, selectors[0]))
        + gp.quicksum(c * z for c, z in zip(solar_cost, selectors[1])),
        gp.GRB.MINIMIZE,
    )
    cut_stats = exact_stats = group = exact_check = None
    risk = conditional_risk(model, (len(batteries), len(solars)))
    if cuts:
        group = group_cut_callback(selectors, log_ratio_records(model, None, points), limit)
        milp.Params.PreCrush = 1
    if cuts or exact:  # the exact check's lazy cuts need it too: without the group cuts, 1 of 540 Case A solves missed the optimum (4 Nov)
        milp.Params.Presolve = 0  # with presolve, valid callback cuts made Gurobi miss the optimum in 1-5 of ~600 solves (22 Oct)
    if exact:
        exact_check = exact_cut_callback(selectors, lambda orders: risk[orders[:, 0], orders[:, 1]], eps)
        milp.Params.LazyConstraints = 1
    if cuts or exact:
        callback, _ = callbacks(group, exact_check)
        cut_stats, exact_stats = group and group[1], exact_check and exact_check[1]
        milp.optimize(callback)
    else:
        milp.optimize()

    exact = risk
    grid = np.array([(b, s) for b in range(len(batteries)) for s in range(len(solars))])
    pwl = np.exp(evaluate_categorical_log_ratio(log_ratio_records(model, None, points), grid)).reshape(exact.shape)
    cost = battery_cost[:, None] + solar_cost[None, :]
    enumerated = np.unravel_index(np.where(exact <= eps, cost, np.inf).argmin(), cost.shape)

    result = dict(
        eps=eps,
        encoding=encoding,
        points=points,
        cuts=cut_stats,
        exact_cuts=exact_stats,
        status=milp.Status,
        solve_seconds=milp.Runtime,
        compile_seconds=compile_seconds,
        gap=milp.MIPGap if milp.SolCount else None,
        size=dict(variables=milp.NumVars, binaries=milp.NumBinVars, constraints=milp.NumConstrs, sos=milp.NumSOS),
        enumerated=dict(battery_option_id=batteries[enumerated[0]], solar_option_id=solars[enumerated[1]],
                        cost=float(cost[enumerated]), exact_p=float(exact[enumerated]))
        if exact[enumerated] <= eps else None,  # None: no design meets eps under the model
        pwl_error=dict(mean=float(np.abs(pwl - exact).mean()), max=float(np.abs(pwl - exact).max())),
    )
    if milp.SolCount:
        b, s = (int(round(v.X)) for v in decisions)
        result["milp"] = dict(battery_option_id=batteries[b], solar_option_id=solars[s], cost=milp.ObjVal,
                              exact_p=float(exact[b, s]), pwl_p=float(pwl[b, s]))
    return result


def _solve_and_save(fit_dir: str, eps: float, threads: int, solver=solve, cuts: bool = False) -> str:
    result = solver(fit_dir, eps, threads=threads, **(dict(cuts=True) if cuts else {}))
    (Path(fit_dir) / f"milp-eps{eps:g}.json").write_text(json.dumps(result, indent=1))
    return f"{fit_dir} eps={eps:g} status={result['status']} {result['solve_seconds']:.0f}s"


def solve_pending(sweep_dir, epsilons, *, workers: int = 3, threads: int = 3, solver=solve, cuts: bool = False) -> None:
    """Solve every (fit, eps) MILP of a sweep without a result yet, ``workers`` at a time (``solver``: a module-level
    solve(fit_dir, eps, threads=...) -> dict, e.g. Case B's)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    tasks = [
        (str(fit.parent), eps)
        for fit in sorted(Path(sweep_dir).glob("days-*/trial-*/fit.json"))
        for eps in epsilons
        if not (fit.parent / f"milp-eps{eps:g}.json").exists()
    ]
    print(f"{len(tasks)} MILPs to solve", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for done in as_completed([pool.submit(_solve_and_save, f, e, threads, solver, cuts) for f, e in tasks]):
            print(done.result(), flush=True)

