"""Case B chance-constrained expansion MILP with the fitted mixture attached.

minimize investment cost(n)  s.t.  P(failure day | n) <= eps,  n = circuits added per candidate corridor

Same attachment as Case A (sp-tpm's categorical log-ratio graphs, Gurobi): the uncertainty columns are
marginalized exactly, so the MILP sees only the mixture weights, one log table per corridor and the
failure table. Its size does not depend on the number of training days.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from tpm import build_categorical_mixture
from tpm.categorical_gurobi import attach_categorical_log_ratio, evaluate_categorical_log_ratio

from ..case_a.milp import log_ratio_records
from ..encoding import PWL_MARGIN, attach_max_only, callbacks, exact_cut_callback, group_cut_callback
from . import garver
from .model import conditional_risk, model_config

ENUMERATE_MAX = 5_000  # check against every plan only when the candidate set is this small (G1: 96; G2-5: 1,024)


def network_of(fit_dir):
    """The Case B network a fit was trained on (fit.json "instance"; G1 before G2 existed)."""
    from .network import instance
    return instance(json.loads((Path(fit_dir) / "fit.json").read_text()).get("instance", "g1"))


def candidates_of(fit_dir) -> dict[str, int]:
    return network_of(fit_dir).candidates


def load_fit(fit_dir):
    """The fitted mixture of a Case B fit folder (base features only: the decisions are the corridor counts)."""
    meta = json.loads((Path(fit_dir) / "fit.json").read_text())
    assert meta.get("features", "base") == "base", "the MILP attaches the corridor counts only"
    model = build_categorical_mixture(model_config(meta["components"], "base", meta.get("uncertainty", "daily"),
                                                   candidates_of(fit_dir), meta.get("widths")), device="cpu")
    model.load_state_dict(torch.load(Path(fit_dir) / "model.pt", map_location="cpu"))
    model.eval()
    return model


def solve(fit_dir, eps: float, *, time_limit: float = 600.0, threads: int = 3, encoding: str = "pwl", points: int = 9,
          cuts: bool = False, tiebreak: bool = True, exact: bool = True, numeric_focus: int = 0) -> dict:
    """Solve the MILP and, for small candidate sets, compare it with enumerating the model's exact and PWL risks over
    all plans (G2 beyond D = 5 skips that: 4^D plans). ``encoding``:
    "pwl" (sp-tpm, ``points`` per curve) or "max" (max approximation, SPN-Max). ``cuts``: add the categorical group
    no-good cuts (``encoding.group_cut_callback``). ``tiebreak``: collect every minimum-cost plan in Gurobi's solution
    pool and return the one with the lowest TPM risk (Garver has many equal-cost plans; the cost objective is unchanged).
    Canonical since 23 Oct; without it the solver picks among tied plans arbitrarily. ``exact`` (canonical since 26 Oct):
    the PWL is attached at eps * exp(PWL_MARGIN) and every incumbent's exact model risk is checked against eps
    (``encoding.exact_cut_callback``), so the plan is the model's own decision, not its PWL encoding's."""
    import gurobipy as gp

    model, net = load_fit(fit_dir), network_of(fit_dir)
    candidates = net.candidates
    corridors = tuple(candidates)
    started = time.perf_counter()
    exact = exact and encoding == "pwl"  # the max encoding is the original paper's baseline, scored as it is
    limit = eps * math.exp(PWL_MARGIN) if exact else eps
    records = log_ratio_records(model, limit, points)
    compile_seconds = time.perf_counter() - started

    milp = gp.Model("case-b")
    milp.Params.OutputFlag = 0
    milp.Params.TimeLimit = time_limit
    milp.Params.Threads = threads
    milp.Params.NumericFocus = numeric_focus  # 3 cures the uncut misses of the exact check alone (5 Nov)
    levels = {c: range(candidates[c] + 1) for c in corridors}
    selectors = [[milp.addVar(vtype=gp.GRB.BINARY, name=f"n_{c}_{k}") for k in levels[c]] for c in corridors]
    decisions = [milp.addVar(vtype=gp.GRB.INTEGER, lb=0, ub=candidates[c], name=f"n_{c}") for c in corridors]
    if encoding == "max":
        attach_max_only(milp, decisions, selectors, records, eps)
    else:
        attach_categorical_log_ratio(milp, decisions, selectors, records)
    milp.setObjective(gp.quicksum(net.corridors[c][3] * k * z for c, zs in zip(corridors, selectors)
                                  for k, z in zip(levels[c], zs)), gp.GRB.MINIMIZE)
    cut_stats = exact_stats = None
    if tiebreak:  # every solution within 0.5 of the optimum: the equal-cost plans (costs are whole numbers)
        milp.Params.PoolSearchMode, milp.Params.PoolSolutions, milp.Params.PoolGapAbs = 2, 100, 0.5
        milp.Params.Presolve = 0  # with presolve, the pool missed a tied plan in 1 of 630 DC solves (23 Oct)
    group = exact_check = None
    if cuts:
        group = group_cut_callback(selectors, log_ratio_records(model, None, points), limit)
        milp.Params.PreCrush = 1
        milp.Params.Presolve = 0  # with presolve, valid callback cuts made Gurobi miss the optimum in 1-5 of ~600 solves (22 Oct)
    if exact:
        exact_check = exact_cut_callback(
            selectors, lambda orders: conditional_risk(model, [dict(zip(corridors, map(int, o))) for o in orders], candidates), eps)
        milp.Params.LazyConstraints = 1
    if cuts or exact:
        callback, _ = callbacks(group, exact_check)
        cut_stats, exact_stats = group and group[1], exact_check and exact_check[1]
        milp.optimize(callback)
    else:
        milp.optimize()

    oracle = log_ratio_records(model, None, points)

    def risks(plans):  # (exact, pwl) model risk of the given plans
        grid = np.array([[p[c] for c in corridors] for p in plans])
        return conditional_risk(model, plans, candidates), np.exp(evaluate_categorical_log_ratio(oracle, grid))

    result = dict(
        eps=eps, encoding=encoding, points=points, cuts=cut_stats, exact_cuts=exact_stats, status=milp.Status, solve_seconds=milp.Runtime, compile_seconds=compile_seconds,
        gap=milp.MIPGap if milp.SolCount else None,
        size=dict(variables=milp.NumVars, binaries=milp.NumBinVars, constraints=milp.NumConstrs, sos=milp.NumSOS),
        enumerated=None, pwl_error=None,
    )
    if np.prod([m + 1 for m in candidates.values()]) <= ENUMERATE_MAX:
        plans = garver.configurations(candidates)
        exact, pwl = risks(plans)
        cost = np.array([net.cost(p) for p in plans])
        best = int(np.where(exact <= eps, cost, np.inf).argmin())
        result.update(enumerated=dict(plan=plans[best], cost=float(cost[best]), exact_p=float(exact[best])) if exact[best] <= eps else None,
                      pwl_error=dict(mean=float(np.abs(pwl - exact).mean()), max=float(np.abs(pwl - exact).max())))
    if milp.SolCount:
        plan = {c: int(round(v.X)) for c, v in zip(corridors, decisions)}
        if tiebreak:
            tied = []
            for i in range(milp.SolCount):
                milp.Params.SolutionNumber = i
                candidate = {c: int(round(v.Xn)) for c, v in zip(corridors, decisions)}
                if milp.PoolObjVal <= milp.ObjVal + 0.5 and candidate not in tied:
                    tied.append(candidate)
            tied_risk = risks(tied)[0]
            if exact_check:  # pool solutions are incumbents, so each passed the exact check; keep the guard explicit
                assert (tied_risk <= eps + 1e-12).all(), "a pooled plan exceeds eps under the model"
            plan = tied[int(np.argmin(tied_risk))]
            result["tiebreak"] = dict(tied=tied, pool=milp.SolCount)
        exact_p, pwl_p = (float(v[0]) for v in risks([plan]))
        result["milp"] = dict(plan=plan, cost=milp.ObjVal, exact_p=exact_p, pwl_p=pwl_p)
    return result
