"""SAA chance-constrained TNEP on Garver G1: K sampled days embedded in one Gurobi MILP.

    min  sum_c cost_c sum_j x_cj
    s.t. x_cj binary, x_c1 >= x_c2 >= ...          (identical parallel circuits: symmetry breaking)
         z_k binary, sum_k z_k <= floor(eps K)      (at most eps K failure days)
         per day k and hour t: DC power flow with load shedding
           existing corridor:  f = (th_i - th_j) BASE / x * e,  |f| <= e F      (e existing circuits)
           candidate circuit:  |f_cj - (th_i - th_j) BASE / x_c| <= M_c (1 - x_cj),  |f_cj| <= F_c x_cj
           bus balance: generation - shed... = load;  bus 6: firm + wind cf_kt
         per day: sum_{t,b} shed_kbt <= tau D_k + D_k z_k

This is the simulator's question: a day is a failure iff its minimum shed exceeds tau D_k, and the
MILP picks each day's dispatch freely, so it reaches that minimum. Big-M per candidate is the
largest angle difference its ends can have without it (Binato et al. 2001: shortest paths over the
existing network with lengths F x / BASE; bus 6 has no existing lines, so its paths run through
any candidate corridor to bus 6, each capping its own angle difference at F x / BASE).
"""

from __future__ import annotations

import math
import time

import networkx as nx
import numpy as np

from . import garver

REFERENCE_BUS = 1


def _angle_bounds(candidates) -> dict[str, float]:
    """Largest |theta_i - theta_j| (rad) for each candidate corridor when that corridor is not built."""
    existing = nx.Graph()
    for corridor, (count, x, rating, _) in garver.CORRIDORS.items():
        if count:
            i, j = map(int, corridor.split("-"))
            existing.add_edge(i, j, length=rating * x / garver.BASE_MVA)
    distance = dict(nx.all_pairs_dijkstra_path_length(existing, weight="length"))
    to_six = [(int(c.split("-")[0]), garver.CORRIDORS[c][2] * garver.CORRIDORS[c][1] / garver.BASE_MVA)
              for c in candidates if c.endswith("-6")]
    bounds = {}
    for corridor in candidates:
        i, j = map(int, corridor.split("-"))
        if j == 6:  # through whichever corridor connects bus 6: the largest such path is always valid
            bounds[corridor] = max(cap + distance[k][i] for k, cap in to_six)
        else:
            bounds[corridor] = distance[i][j]
    return bounds


def build(loads: dict[int, np.ndarray], wind_cf: np.ndarray, eps: float, *, tau: float = garver.TAU,
          firm_mw6: float = garver.FIRM_MW6, wind_mw6: float = garver.WIND_MW6, candidates=garver.CANDIDATES):
    """Gurobi model for K days: loads bus -> (K x 24) MW, wind_cf (K x 24). Returns (model, x, z)."""
    import gurobipy as gp

    K, T = wind_cf.shape
    model = gp.Model("case-b-saa")
    x = {(c, j): model.addVar(vtype=gp.GRB.BINARY, name=f"x[{c},{j}]") for c, m in candidates.items() for j in range(m)}
    for c, m in candidates.items():
        for j in range(m - 1):
            model.addConstr(x[c, j] >= x[c, j + 1])
    z = model.addVars(K, vtype=gp.GRB.BINARY, name="z")
    model.addConstr(z.sum() <= math.floor(eps * K + 1e-9), name="failures")
    bound = _angle_bounds(candidates)

    buses = list(garver.LOAD_MW)
    S = range(K * T)
    theta = model.addVars(buses, S, lb=-gp.GRB.INFINITY, name="theta")
    for s in S:
        theta[REFERENCE_BUS, s].lb = theta[REFERENCE_BUS, s].ub = 0.0
    gen_max = {b: (firm_mw6 if b == 6 else mw) for b, mw in garver.GEN_MAX_MW.items()}
    gen = model.addVars(list(gen_max), S, lb=0.0, ub=[gen_max[b] for b in gen_max for _ in S], name="g")
    wind = model.addVars(S, lb=0.0, ub=list(wind_mw6 * wind_cf.ravel()), name="w")
    load = {b: np.asarray(loads[b], float).ravel() for b in loads}
    shed = model.addVars(list(load), S, lb=0.0, ub=[load[b][s] for b in load for s in S], name="shed")

    net = {(b, s): gp.LinExpr() for b in buses for s in S}  # injections into bus b
    for corridor, (count, x_pu, rating, _) in garver.CORRIDORS.items():
        i, j = map(int, corridor.split("-"))
        if count:  # existing circuits of the corridor act as one line
            f = model.addVars(S, lb=-count * rating, ub=count * rating, name=f"f[{corridor}]")
            model.addConstrs((f[s] == count * garver.BASE_MVA / x_pu * (theta[i, s] - theta[j, s]) for s in S))
            for s in S:
                net[i, s] -= f[s]
                net[j, s] += f[s]
        for k in range(candidates.get(corridor, 0)):
            f = model.addVars(S, lb=-rating, ub=rating, name=f"f[{corridor},{k}]")
            big_m = garver.BASE_MVA / x_pu * bound[corridor]
            for s in S:
                flow = garver.BASE_MVA / x_pu * (theta[i, s] - theta[j, s])
                model.addConstr(f[s] - flow <= big_m * (1 - x[corridor, k]))
                model.addConstr(flow - f[s] <= big_m * (1 - x[corridor, k]))
                model.addConstr(f[s] <= rating * x[corridor, k])
                model.addConstr(-f[s] <= rating * x[corridor, k])
                net[i, s] -= f[s]
                net[j, s] += f[s]
    for s in S:
        for b in buses:
            supply = (gen[b, s] if b in gen_max else 0) + (wind[s] if b == 6 else 0) + (shed[b, s] if b in load else 0)
            model.addConstr(supply + net[b, s] == (load[b][s] if b in load else 0.0))
    for k in range(K):
        hours = range(k * T, (k + 1) * T)
        demand = sum(load[b][s] for b in load for s in hours)
        model.addConstr(gp.quicksum(shed[b, s] for b in load for s in hours) <= tau * demand + demand * z[k])

    model.setObjective(gp.quicksum(garver.CORRIDORS[c][3] * v for (c, _), v in x.items()), gp.GRB.MINIMIZE)
    return model, x, z


def solve(loads, wind_cf, eps, *, time_limit: float = 3600.0, threads: int = 9, tiebreak: bool = True, **kwargs) -> dict:
    """Build and solve; report the plan, cost, status, gap, times and model size. ``tiebreak`` (canonical since 23 Oct):
    once the minimum cost is proven, a second solve keeps cost at it and minimizes failure days plus the sample's shed
    fraction, so among equal-cost plans SAA returns the one with the fewest failure days, then the least shed energy.
    The failure count alone ties too often (whole days); without a tie-break the solver picks among ties arbitrarily."""
    import gurobipy as gp

    started = time.perf_counter()
    model, x, z = build(loads, wind_cf, eps, **kwargs)
    model.update()
    build_seconds = time.perf_counter() - started
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.Threads = threads
    model.optimize()
    result = dict(eps=eps, days=wind_cf.shape[0], status=model.Status, build_seconds=build_seconds,
                  solve_seconds=model.Runtime, size=dict(variables=model.NumVars, binaries=model.NumBinVars,
                                                         constraints=model.NumConstrs))
    gap = model.MIPGap if model.SolCount else None
    if tiebreak and model.Status == gp.GRB.OPTIMAL:
        model.addConstr(model.getObjective() <= model.ObjVal + 0.5)  # costs are whole numbers: the equal-cost plans
        shed = [v for v in model.getVars() if v.VarName.startswith("shed[")]
        demand = sum(float(np.sum(load)) for load in loads.values())
        model.setObjective(gp.quicksum(z.values()) + gp.quicksum(shed) / demand, gp.GRB.MINIMIZE)
        model.Params.TimeLimit, model.Params.MIPGap = max(time_limit - model.Runtime, 1.0), 0.0
        model.optimize()
        result.update(solve_seconds=result["solve_seconds"] + model.Runtime, tiebreak_status=model.Status)
    if model.SolCount:
        plan = {c: 0 for c in kwargs.get("candidates", garver.CANDIDATES)}
        for (c, _), v in x.items():
            plan[c] += int(round(v.X))
        result.update(plan=plan, cost=garver.investment_cost(plan), gap=gap, failures=int(round(sum(v.X for v in z.values()))))
    return result


def conservative(loads, wind_cf, val_loads, val_cf, eps, *, fractions=(0.25, 0.5, 1.0), solved=None, **kwargs) -> dict:
    """Conservative SAA (Luedtke & Ahmed 2008, alpha chosen as in Pagnoncelli, Ahmed & Shapiro 2009): SAA at sample
    risk levels alpha = f * eps, each candidate plan validated on independent days (val_loads, val_cf; the same
    dispatch as the simulator), the cheapest whose validation failure rate is <= eps kept (ties: lower rate); none
    passes -> no choice. SAA depends on alpha only through floor(alpha K), so each count is solved once; pass the same
    ``solved`` dict across eps to reuse them. kwargs go to ``solve`` (candidates, time_limit, threads, ...)."""
    K, solved = wind_cf.shape[0], {} if solved is None else solved
    tau, firm, wind_mw = kwargs.get("tau", garver.TAU), kwargs.get("firm_mw6", garver.FIRM_MW6), kwargs.get("wind_mw6", garver.WIND_MW6)
    rows = []
    for f in fractions:
        count = math.floor(f * eps * K + 1e-9)
        if count not in solved:
            solved[count] = solve(loads, wind_cf, (count + 0.5) / K, **kwargs)  # any alpha with floor(alpha K) = count
        result = solved[count]
        if result.get("plan"):
            val = garver.shed_ratio(result["plan"], val_loads, val_cf, firm, wind_mw)
            rows.append(dict(alpha=f * eps, count=count, plan=result["plan"], cost=result["cost"], status=result["status"],
                             val_p=float((val > tau).mean())))
    passing = sorted((r for r in rows if r["val_p"] <= eps), key=lambda r: (r["cost"], r["val_p"]))
    return dict(eps=eps, days=K, validation_days=len(val_cf), choice=passing[0] if passing else None, candidates=rows)
