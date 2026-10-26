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


def _angle_bounds(net) -> dict[str, float]:
    """Largest |theta_i - theta_j| (rad) for each candidate corridor when that corridor is not built: the shortest path
    over existing circuits with lengths rating x / BASE (Binato et al. 2001); a bus with no existing circuit (Garver's
    bus 6) is reached through any candidate corridor to it, each capping its own angle difference at rating x / BASE."""
    existing = nx.Graph()
    for corridor, (count, x, rating, _) in net.corridors.items():
        if count:
            i, j = map(int, corridor.split("-"))
            existing.add_edge(i, j, length=rating * x / net.base_mva)
    distance = dict(nx.all_pairs_dijkstra_path_length(existing, weight="length"))
    bounds = {}
    for corridor in net.candidates:
        i, j = map(int, corridor.split("-"))
        if i in distance and j in distance[i]:
            bounds[corridor] = distance[i][j]
            continue
        lone, other = (j, i) if j not in distance else (i, j)
        into = [(int(c.split("-")[0]) if int(c.split("-")[1]) == lone else int(c.split("-")[1]),
                 net.corridors[c][2] * net.corridors[c][1] / net.base_mva)
                for c in net.candidates if lone in map(int, c.split("-"))]
        bounds[corridor] = max(cap + distance[k][other] for k, cap in into)
    return bounds


def build(loads: dict[int, np.ndarray], wind_cf: np.ndarray | None, eps: float, *, tau: float = garver.TAU,
          firm_mw6: float = garver.FIRM_MW6, wind_mw6: float = garver.WIND_MW6, candidates=garver.CANDIDATES,
          net=None, availability=None):
    """Gurobi model for K days: loads bus -> (K x 24) MW. Garver by default (wind_cf: K x 24 at bus 6, firm_mw6,
    wind_mw6, candidates); any network with ``net`` (network.Network) and ``availability`` (hub -> K x 24).
    Returns (model, x, z)."""
    import gurobipy as gp

    if net is None:
        net, availability = garver.network(firm_mw6, wind_mw6, candidates), {"wind": wind_cf}
    candidates = net.candidates
    K, T = next(iter(loads.values())).shape
    model = gp.Model("case-b-saa")
    x = {(c, j): model.addVar(vtype=gp.GRB.BINARY, name=f"x[{c},{j}]") for c, m in candidates.items() for j in range(m)}
    for c, m in candidates.items():
        for j in range(m - 1):
            model.addConstr(x[c, j] >= x[c, j + 1])
    z = model.addVars(K, vtype=gp.GRB.BINARY, name="z")
    model.addConstr(z.sum() <= math.floor(eps * K + 1e-9), name="failures")
    bound = _angle_bounds(net)

    buses = list(net.buses)
    S = range(K * T)
    theta = model.addVars(buses, S, lb=-gp.GRB.INFINITY, name="theta")
    for s in S:
        theta[REFERENCE_BUS, s].lb = theta[REFERENCE_BUS, s].ub = 0.0
    gen_max = net.gen_max_mw
    gen = model.addVars(list(gen_max), S, lb=0.0, ub=[gen_max[b] for b in gen_max for _ in S], name="g")
    hubs = {name: hub for name, hub in net.hubs.items() if name in availability}
    renewable = {name: model.addVars(S, lb=0.0, ub=list(mw * np.asarray(availability[name], float).ravel()), name=name[0])
                 for name, (_, mw) in hubs.items()}
    load = {b: np.asarray(loads[b], float).ravel() for b in loads}
    shed = model.addVars(list(load), S, lb=0.0, ub=[load[b][s] for b in load for s in S], name="shed")

    inject = {(b, s): gp.LinExpr() for b in buses for s in S}  # injections into bus b
    for corridor, (count, x_pu, rating, _) in net.corridors.items():
        i, j = map(int, corridor.split("-"))
        if count:  # existing circuits of the corridor act as one line
            f = model.addVars(S, lb=-count * rating, ub=count * rating, name=f"f[{corridor}]")
            model.addConstrs((f[s] == count * net.base_mva / x_pu * (theta[i, s] - theta[j, s]) for s in S))
            for s in S:
                inject[i, s] -= f[s]
                inject[j, s] += f[s]
        for k in range(candidates.get(corridor, 0)):
            f = model.addVars(S, lb=-rating, ub=rating, name=f"f[{corridor},{k}]")
            big_m = net.base_mva / x_pu * bound[corridor]
            for s in S:
                flow = net.base_mva / x_pu * (theta[i, s] - theta[j, s])
                model.addConstr(f[s] - flow <= big_m * (1 - x[corridor, k]))
                model.addConstr(flow - f[s] <= big_m * (1 - x[corridor, k]))
                model.addConstr(f[s] <= rating * x[corridor, k])
                model.addConstr(-f[s] <= rating * x[corridor, k])
                inject[i, s] -= f[s]
                inject[j, s] += f[s]
    at = {}
    for name, (b, _) in hubs.items():
        at.setdefault(b, []).append(renewable[name])
    for s in S:
        for b in buses:
            supply = (gen[b, s] if b in gen_max else 0) + gp.quicksum(r[s] for r in at.get(b, [])) + (shed[b, s] if b in load else 0)
            model.addConstr(supply + inject[b, s] == (load[b][s] if b in load else 0.0))
    for k in range(K):
        hours = range(k * T, (k + 1) * T)
        demand = sum(load[b][s] for b in load for s in hours)
        model.addConstr(gp.quicksum(shed[b, s] for b in load for s in hours) <= tau * demand + demand * z[k])

    model.setObjective(gp.quicksum(net.corridors[c][3] * v for (c, _), v in x.items()), gp.GRB.MINIMIZE)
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
    result = dict(eps=eps, days=next(iter(loads.values())).shape[0], status=model.Status, build_seconds=build_seconds,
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
        plan = {c: 0 for c in (kwargs["net"].candidates if kwargs.get("net") is not None else kwargs.get("candidates", garver.CANDIDATES))}
        for (c, _), v in x.items():
            plan[c] += int(round(v.X))
        result.update(plan=plan, cost=(kwargs["net"].cost(plan) if kwargs.get("net") is not None else garver.investment_cost(plan)), gap=gap, failures=int(round(sum(v.X for v in z.values()))))
    return result


def conservative(loads, wind_cf, val_loads, val_cf, eps, *, fractions=(0.25, 0.5, 1.0), solved=None, **kwargs) -> dict:
    """Conservative SAA (Luedtke & Ahmed 2008, alpha chosen as in Pagnoncelli, Ahmed & Shapiro 2009): SAA at sample
    risk levels alpha = f * eps, each candidate plan validated on independent days (val_loads, val_cf; the same
    dispatch as the simulator), the cheapest whose validation failure rate is <= eps kept (ties: lower rate); none
    passes -> no choice. SAA depends on alpha only through floor(alpha K), so each count is solved once; pass the same
    ``solved`` dict across eps to reuse them. kwargs go to ``solve`` (candidates, time_limit, threads, ...). With
    ``net`` (and ``availability``) in kwargs, val_cf is the validation days' hub availability (hub -> days x 24)."""
    K, solved = next(iter(loads.values())).shape[0], {} if solved is None else solved
    tau, firm, wind_mw = kwargs.get("tau", garver.TAU), kwargs.get("firm_mw6", garver.FIRM_MW6), kwargs.get("wind_mw6", garver.WIND_MW6)
    rows = []
    for f in fractions:
        count = math.floor(f * eps * K + 1e-9)
        if count not in solved:
            solved[count] = solve(loads, wind_cf, (count + 0.5) / K, **kwargs)  # any alpha with floor(alpha K) = count
        result = solved[count]
        if result.get("plan"):
            if kwargs.get("net") is not None:
                from . import network
                val = network.shed_ratio(kwargs["net"], result["plan"], val_loads, val_cf)
            else:
                val = garver.shed_ratio(result["plan"], val_loads, val_cf, firm, wind_mw)
            rows.append(dict(alpha=f * eps, count=count, plan=result["plan"], cost=result["cost"], status=result["status"],
                             val_p=float((val > tau).mean())))
    passing = sorted((r for r in rows if r["val_p"] <= eps), key=lambda r: (r["cost"], r["val_p"]))
    return dict(eps=eps, days=K, validation_days=next(iter(val_loads.values())).shape[0], choice=passing[0] if passing else None, candidates=rows)
