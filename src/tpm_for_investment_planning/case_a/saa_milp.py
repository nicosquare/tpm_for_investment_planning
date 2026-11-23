"""Case A SAA as a chance-constrained MILP over K sampled days, with OEL's rule-based controller in the constraints.

Decisions: one battery option and one PV option (one-hot). For every sampled day and hour the MILP computes the
operation the PV self-consumption controller would produce for the chosen design (OEL's simulator semantics,
reproduced exactly):
    r = load - pv_per_kw * S                                residual load (S: PV kW of the chosen option)
    c = min(max(-r, 0), Pc, (E - e) / eta)                  charge from PV surplus only
    d = min(max(r, 0), Pd, eta * e)                         discharge into the deficit only
    e' = e + eta * c - d / eta,   e_0 = E / 2               state of charge (initial_soc 0.5, no SOC limits)
    unmet = max(0, r - d - import cap)                      import capped at 3 kW
A day fails when its unmet energy exceeds tau of its load energy; at most floor(eps * K) days may fail.
The min/max operations are Gurobi general constraints (exact, linearized with binaries by the solver); unmet only
needs a lower bound, since the failure constraint pushes it down. Only the scenario inputs (hourly load and the
per-kW PV profile of each day) come from the study; no simulator outcome enters the model.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
from .study import option_cost

HOURS = 24


def instance(study_dir) -> dict:
    """Options, efficiency, import cap and tau of a Case A study (from its manifest)."""
    request = json.loads((Path(study_dir) / "manifest.json").read_text())["metadata"]["study_request"]
    batteries = sorted(request["battery_options"], key=lambda o: o["capacity_kwh"])
    solars = sorted(request["solar_options"], key=lambda o: o["capacity_kw"])
    eta = {o["charge_efficiency"] for o in batteries} | {o["discharge_efficiency"] for o in batteries}
    assert len(eta) == 1 and all(o["initial_soc"] == 0.5 and o["min_soc"] is None and o["max_soc"] is None for o in batteries)
    assert request["grid_availability"]["mode"] == "always_available" and request["adequacy_event"]["kind"] == "shortfall_ratio"
    for o in batteries + solars:  # the manifest's installed_cost holds the prices of the study run; use the current ones
        o["installed_cost"] = option_cost(o["option_id"])
    return dict(batteries=batteries, solars=solars, eta=eta.pop(), cap=request["grid_availability"]["import_limit_kw"],
                tau=request["adequacy_event"]["threshold"])


def scenario_inputs(study_dir, sample_ids) -> tuple[np.ndarray, np.ndarray]:
    """Hourly site load (K x 24, kW) and per-kW PV profile (K x 24) of the given days, in that order.

    Both are scenario inputs: PV output is linear in the rated power (OEL's PV model), so the per-kW profile is read
    from any one design's PV trace of that day."""
    columns = ["sample_id", "configuration_index", "solar_capacity_kw"]
    columns += [f"load_{h}" for h in range(HOURS)] + [f"pv_generation_{h}" for h in range(HOURS)]
    first = ds.field("configuration_index") == 0
    table = ds.dataset(Path(study_dir) / "shards", format="parquet").to_table(columns=columns, filter=first).to_pandas()
    table = table.set_index("sample_id").loc[list(sample_ids)]
    load = table[[f"load_{h}" for h in range(HOURS)]].to_numpy()
    pv_per_kw = table[[f"pv_generation_{h}" for h in range(HOURS)]].to_numpy() / table.solar_capacity_kw.to_numpy()[:, None]
    return load, pv_per_kw


def build(load, pv_per_kw, eps: float, inst: dict, fixed: tuple[int, int] | None = None):
    """The SAA MILP for these days. ``fixed`` = (battery index, solar index) pins the design (used by tests)."""
    import gurobipy as gp

    K = len(load)
    batteries, solars, eta, cap, tau = inst["batteries"], inst["solars"], inst["eta"], inst["cap"], inst["tau"]
    E_max = max(o["capacity_kwh"] for o in batteries)
    S_max = max(o["capacity_kw"] for o in solars)
    m = gp.Model("case-a-saa")
    x = m.addVars(len(batteries), vtype=gp.GRB.BINARY, name="battery")
    y = m.addVars(len(solars), vtype=gp.GRB.BINARY, name="solar")
    m.addConstr(x.sum() == 1)
    m.addConstr(y.sum() == 1)
    if fixed is not None:
        m.addConstr(x[fixed[0]] == 1)
        m.addConstr(y[fixed[1]] == 1)
    E = m.addVar(ub=E_max, name="E")
    Pc = m.addVar(ub=max(o["max_charge_kw"] for o in batteries), name="Pc")
    Pd = m.addVar(ub=max(o["max_discharge_kw"] for o in batteries), name="Pd")
    S = m.addVar(ub=S_max, name="S")
    m.addConstr(E == gp.quicksum(o["capacity_kwh"] * x[i] for i, o in enumerate(batteries)))
    m.addConstr(Pc == gp.quicksum(o["max_charge_kw"] * x[i] for i, o in enumerate(batteries)))
    m.addConstr(Pd == gp.quicksum(o["max_discharge_kw"] * x[i] for i, o in enumerate(batteries)))
    m.addConstr(S == gp.quicksum(o["capacity_kw"] * y[j] for j, o in enumerate(solars)))
    z = m.addVars(K, vtype=gp.GRB.BINARY, name="fail")
    for k in range(K):
        e = m.addVar(ub=E_max, name=f"e[{k},0]")
        m.addConstr(e == 0.5 * E)
        unmet = []
        for h in range(HOURS):
            L, g = float(load[k, h]), float(pv_per_kw[k, h])
            stored = m.addVar(ub=eta * E_max, name=f"de[{k},{h}]")  # energy the battery can deliver: eta * e
            m.addConstr(stored == eta * e)
            d = m.addVar(ub=L, name=f"d[{k},{h}]")
            if g > 0:
                r = m.addVar(lb=L - g * S_max, ub=L, name=f"r[{k},{h}]")
                m.addConstr(r == L - g * S)
                surplus_pos = m.addVar(ub=max(L, 0.0), name=f"rp[{k},{h}]")
                m.addGenConstrMax(surplus_pos, [r], constant=0.0)  # max(r, 0)
                deficit = surplus_pos
                rn = m.addVar(ub=g * S_max, name=f"rn[{k},{h}]")
                m.addConstr(rn == surplus_pos - r)  # max(-r, 0)
                room = m.addVar(ub=E_max / eta, name=f"room[{k},{h}]")
                m.addConstr(room == (E - e) / eta)
                c = m.addVar(ub=g * S_max, name=f"c[{k},{h}]")
                m.addGenConstrMin(c, [rn, Pc, room])
            else:  # no PV: residual = load > 0, no charging
                deficit = m.addVar(lb=L, ub=L, name=f"rp[{k},{h}]")
                c = 0.0
            m.addGenConstrMin(d, [deficit, Pd, stored])
            u = m.addVar(ub=L, name=f"u[{k},{h}]")
            m.addConstr(u >= deficit - d - cap)
            unmet.append(u)
            nxt = m.addVar(ub=E_max, name=f"e[{k},{h + 1}]")
            m.addConstr(nxt == e + eta * c - d / eta)
            e = nxt
        energy = float(load[k].sum())
        m.addConstr(gp.quicksum(unmet) <= tau * energy + energy * z[k])
    m.addConstr(z.sum() <= math.floor(eps * K + 1e-9))
    m.setObjective(gp.quicksum(o["installed_cost"] * x[i] for i, o in enumerate(batteries))
                   + gp.quicksum(o["installed_cost"] * y[j] for j, o in enumerate(solars)), gp.GRB.MINIMIZE)
    return m, x, y, z


def solve(load, pv_per_kw, eps: float, inst: dict, *, time_limit: float = 3600.0, threads: int = 9) -> dict:
    """Build and solve; report the design, cost, status, gap, failing days, times and size."""
    started = time.perf_counter()
    m, x, y, z = build(load, pv_per_kw, eps, inst)
    m.update()
    build_seconds = time.perf_counter() - started
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = time_limit
    m.Params.Threads = threads
    m.optimize()
    result = dict(eps=eps, days=len(load), status=m.Status, build_seconds=build_seconds, solve_seconds=m.Runtime,
                  size=dict(variables=m.NumVars, binaries=m.NumBinVars, constraints=m.NumConstrs, general=m.NumGenConstrs))
    if m.SolCount:
        b = max(x, key=lambda i: x[i].X)
        s = max(y, key=lambda j: y[j].X)
        result.update(battery_option_id=inst["batteries"][b]["option_id"], solar_option_id=inst["solars"][s]["option_id"],
                      cost=m.ObjVal, gap=m.MIPGap, failures=int(round(sum(v.X for v in z.values()))))
    return result


def solve_batch(train_dir, out, days, trials, epsilons, *, time_limit=3600.0, threads=9, shard=(0, 1)) -> None:
    """SAA MILPs on the same days as the TPM fits: OUT/days-d/trial-t/saa-eps<eps>.json; existing results are skipped."""
    from .model import training_days

    inst = instance(train_dir)
    jobs = [(d, t) for d in sorted(days) for t in trials][shard[0]::shard[1]]
    for d, t in jobs:
        folder = Path(out) / f"days-{d}" / f"trial-{t}"
        pending = [eps for eps in epsilons if not (folder / f"saa-eps{eps:g}.json").exists()]
        if not pending:
            continue
        load, pv = scenario_inputs(train_dir, training_days(train_dir, d, t))
        for eps in pending:
            result = solve(load, pv, eps, inst, time_limit=time_limit, threads=threads)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"saa-eps{eps:g}.json").write_text(json.dumps(result, indent=1))
            print(f"saa {folder} eps={eps:g} status={result['status']} {result['solve_seconds']:.0f}s", flush=True)
