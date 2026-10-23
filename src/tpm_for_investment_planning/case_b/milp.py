"""Case B chance-constrained expansion MILP with the fitted mixture attached.

minimize investment cost(n)  s.t.  P(failure day | n) <= eps,  n = circuits added per candidate corridor

Same attachment as Case A (sp-tpm's categorical log-ratio graphs, Gurobi): the uncertainty columns are
marginalized exactly, so the MILP sees only the mixture weights, one log table per corridor and the
failure table. Its size does not depend on the number of training days.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from tpm import build_categorical_mixture
from tpm.categorical_gurobi import attach_categorical_log_ratio, evaluate_categorical_log_ratio

from ..case_a.milp import log_ratio_records
from ..encoding import attach_max_only, group_cut_callback
from . import garver
from .model import CORRIDORS, conditional_risk, model_config


def load_fit(fit_dir):
    """The fitted mixture of a Case B fit folder (base features only: the decisions are the corridor counts)."""
    meta = json.loads((Path(fit_dir) / "fit.json").read_text())
    assert meta.get("features", "base") == "base", "the MILP attaches the corridor counts only"
    model = build_categorical_mixture(model_config(meta["components"], "base", meta.get("uncertainty", "daily")), device="cpu")
    model.load_state_dict(torch.load(Path(fit_dir) / "model.pt", map_location="cpu"))
    model.eval()
    return model


def solve(fit_dir, eps: float, *, time_limit: float = 600.0, threads: int = 3, encoding: str = "pwl", points: int = 9,
          cuts: bool = False, tiebreak: bool = True) -> dict:
    """Solve the MILP and compare it with enumerating the model's exact and PWL risks over all plans. ``encoding``:
    "pwl" (sp-tpm, ``points`` per curve) or "max" (max approximation, SPN-Max). ``cuts``: add the categorical group
    no-good cuts (``encoding.group_cut_callback``). ``tiebreak``: collect every minimum-cost plan in Gurobi's solution
    pool and return the one with the lowest TPM risk (Garver has many equal-cost plans; the cost objective is unchanged).
    Canonical since 23 Oct; without it the solver picks among tied plans arbitrarily."""
    import gurobipy as gp

    model = load_fit(fit_dir)
    started = time.perf_counter()
    records = log_ratio_records(model, eps, points)
    compile_seconds = time.perf_counter() - started

    milp = gp.Model("case-b")
    milp.Params.OutputFlag = 0
    milp.Params.TimeLimit = time_limit
    milp.Params.Threads = threads
    levels = {c: range(garver.CANDIDATES[c] + 1) for c in CORRIDORS}
    selectors = [[milp.addVar(vtype=gp.GRB.BINARY, name=f"n_{c}_{k}") for k in levels[c]] for c in CORRIDORS]
    decisions = [milp.addVar(vtype=gp.GRB.INTEGER, lb=0, ub=garver.CANDIDATES[c], name=f"n_{c}") for c in CORRIDORS]
    if encoding == "max":
        attach_max_only(milp, decisions, selectors, records, eps)
    else:
        attach_categorical_log_ratio(milp, decisions, selectors, records)
    milp.setObjective(gp.quicksum(garver.CORRIDORS[c][3] * k * z for c, zs in zip(CORRIDORS, selectors)
                                  for k, z in zip(levels[c], zs)), gp.GRB.MINIMIZE)
    cut_stats = None
    if tiebreak:  # every solution within 0.5 of the optimum: the equal-cost plans (costs are whole numbers)
        milp.Params.PoolSearchMode, milp.Params.PoolSolutions, milp.Params.PoolGapAbs = 2, 100, 0.5
        milp.Params.Presolve = 0  # with presolve, the pool missed a tied plan in 1 of 630 DC solves (23 Oct)
    if cuts:
        callback, cut_stats = group_cut_callback(selectors, log_ratio_records(model, None, points), eps)
        milp.Params.PreCrush = 1
        milp.Params.Presolve = 0  # with presolve, valid callback cuts made Gurobi miss the optimum in 1-5 of ~600 solves (22 Oct)
        milp.optimize(callback)
    else:
        milp.optimize()

    plans = garver.configurations()
    exact = conditional_risk(model)
    grid = np.array([[p[c] for c in CORRIDORS] for p in plans])
    pwl = np.exp(evaluate_categorical_log_ratio(log_ratio_records(model, None, points), grid))
    cost = np.array([garver.investment_cost(p) for p in plans])
    best = int(np.where(exact <= eps, cost, np.inf).argmin())

    result = dict(
        eps=eps, encoding=encoding, points=points, cuts=cut_stats, status=milp.Status, solve_seconds=milp.Runtime, compile_seconds=compile_seconds,
        gap=milp.MIPGap if milp.SolCount else None,
        size=dict(variables=milp.NumVars, binaries=milp.NumBinVars, constraints=milp.NumConstrs, sos=milp.NumSOS),
        enumerated=dict(plan=plans[best], cost=float(cost[best]), exact_p=float(exact[best])) if exact[best] <= eps else None,
        pwl_error=dict(mean=float(np.abs(pwl - exact).mean()), max=float(np.abs(pwl - exact).max())),
    )
    if milp.SolCount:
        plan = {c: int(round(v.X)) for c, v in zip(CORRIDORS, decisions)}
        if tiebreak:
            tied = set()
            for i in range(milp.SolCount):
                milp.Params.SolutionNumber = i
                if milp.PoolObjVal <= milp.ObjVal + 0.5:
                    tied.add(plans.index({c: int(round(v.Xn)) for c, v in zip(CORRIDORS, decisions)}))
            plan = plans[min(tied, key=lambda t: exact[t])]
            result["tiebreak"] = dict(tied=sorted(tied), pool=milp.SolCount)
        k = plans.index(plan)
        result["milp"] = dict(plan=plan, cost=milp.ObjVal, exact_p=float(exact[k]), pwl_p=float(pwl[k]))
    return result
