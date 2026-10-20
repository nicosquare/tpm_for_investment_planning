"""Uncertainty on Garver6y: scenarios of demand, solar and wind; the operating problem with load shedding;
plan evaluation; and the scenario-based planning models (expected value, robust, sample-average chance constraint).

    from tep import scenarios as sc
    xi = sc.draw_scenarios(1000, seed=7)                   # synthetic scenarios [notebook choice], one row per hour
    xi = sc.hourly_scenarios()                             # the 8,735 hours of German 2019 data, scaled to Garver6y
    out = sc.simulate("011", xi)                           # shedding DC-OPF per hour -> y (adequate?), shed_mw, op_cost
    data = sc.dataset(2000, seed=7, name="train")          # (plan, hour, outcome) rows for all 8 plans, cached on disk
    sc.adequacy_table(data)                                # P(adequate | plan) for every plan
    sc.exact_optimum(p, eps)                               # cheapest plan with P >= 1 - eps
    sc.robust_plan(xi_k); sc.saa_plan(xi_k, eps)           # scenario MILPs: one DC-OPF block per scenario

A scenario is one possible operating hour: a demand multiplier applied to every load, the solar power available at
bus 3 and the wind power available at bus 6 (MW). The operating problem is the DC-OPF of Part 2 plus two things: the
renewable injections (free to use up to what is available) and load shedding at every bus at a high price (voll), so
that the hour is always feasible and the unserved load is a number we can read. A plan is "adequate" in an hour when
its shedding is at most tau MW.
"""
from __future__ import annotations

import time
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from . import paper2_mmv16 as paper
from . import solver

SOLAR_BUS, WIND_BUS = 3, 6
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "cache"
COLS = ["x26", "x36", "x46", "demand_mult", "solar_mw", "wind_mw", "y", "shed_mw", "op_cost"]


# ------------------------------------------------------------------ scenarios
def draw_scenarios(n: int, seed: int = 0) -> pd.DataFrame:
    """Synthetic scenarios [notebook choice]: demand multiplier ~ Normal(1.15, 0.15) clipped to [0.7, 1.6];
    solar at bus 3 ~ 150 MW x Beta(2.4, 2.0); wind at bus 6 ~ 250 MW x Beta(2.0, 2.2)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"demand_mult": np.clip(rng.normal(1.15, 0.15, n), 0.7, 1.6),
                         "solar_mw": 150.0 * rng.beta(2.4, 2.0, n), "wind_mw": 250.0 * rng.beta(2.0, 2.2, n)})


def hourly_scenarios(path: Path | None = None, solar_capacity_mw: float = 120.0, wind_capacity_mw: float = 180.0) -> pd.DataFrame:
    """One scenario per hour of the German 2019 data (Open Power System Data), using only its shape: the demand
    multiplier is the hour's load divided by the year's average load, solar and wind are the hour's capacity factor times
    the plant sizes at buses 3 and 6 [notebook choice]."""
    df = pd.read_csv(path or DATA_DIR / "hourly_profiles_DE_2019.csv")
    return pd.DataFrame({"timestamp": df["utc_timestamp"], "demand_mult": df["load_mw"] / df["load_mw"].mean(),
                         "solar_mw": df["solar_capacity_factor"] * solar_capacity_mw,
                         "wind_mw": df["wind_capacity_factor"] * wind_capacity_mw})


# ------------------------------------------------------------------ the operating problem of one plan, many hours
class Operator:
    """One Gurobi DC-OPF with load shedding and renewables for a fixed plan, re-solved hour after hour.
    Only the load (constraint right-hand sides) and the renewable / shedding limits (variable bounds) change per hour."""

    def __init__(self, config: str, voll: float = 1000.0):
        self.config, self.voll = config, voll
        b, cor, base = paper.BUSES, paper.CORRIDORS, paper.BASE_MVA
        built = paper.plan(config)
        self.lines = [k for k in cor.index if cor.loc[k, "n_existing"] > 0 or built.get(k, 0) > 0]
        m = solver.new_model(f"operate {config}")
        self.g = {bus: m.addVar(lb=0, ub=float(b.loc[bus, "gen_max_mw"]), obj=float(b.loc[bus, "gen_cost"])) for bus in b.index if b.loc[bus, "gen_max_mw"] > 0}
        self.th = {bus: m.addVar(lb=-np.pi, ub=np.pi) for bus in b.index}
        self.th[b.index[0]].lb = self.th[b.index[0]].ub = 0.0
        self.f = {k: m.addVar(lb=-float(cor.loc[k, "cap_mw"]), ub=float(cor.loc[k, "cap_mw"])) for k in self.lines}
        self.shed = {bus: m.addVar(lb=0, ub=0, obj=voll) for bus in b.index}
        self.ren = {bus: m.addVar(lb=0, ub=0) for bus in (SOLAR_BUS, WIND_BUS)}
        self.balance = {}
        for bus in b.index:
            expr = gp.LinExpr()
            for k in self.lines:
                if cor.loc[k, "to"] == bus: expr += self.f[k]
                if cor.loc[k, "from"] == bus: expr -= self.f[k]
            expr += self.shed[bus]
            if bus in self.g: expr += self.g[bus]
            if bus in self.ren: expr += self.ren[bus]
            self.balance[bus] = m.addConstr(expr == float(b.loc[bus, "load_mw"]))
        for k in self.lines:
            i, j = int(cor.loc[k, "from"]), int(cor.loc[k, "to"])
            circuits = int(cor.loc[k, "n_existing"]) + built.get(k, 0)
            m.addConstr(self.f[k] == circuits * base / float(cor.loc[k, "x"]) * (self.th[i] - self.th[j]))
            self.f[k].lb, self.f[k].ub = -circuits * float(cor.loc[k, "cap_mw"]), circuits * float(cor.loc[k, "cap_mw"])
        self.m = m

    def run(self, demand_mult: float = 1.0, solar_mw: float = 0.0, wind_mw: float = 0.0) -> dict:
        b = paper.BUSES
        for bus in b.index:
            load = float(b.loc[bus, "load_mw"]) * demand_mult
            self.balance[bus].RHS = load
            self.shed[bus].UB = load
        self.ren[SOLAR_BUS].UB = max(0.0, float(solar_mw))
        self.ren[WIND_BUS].UB = max(0.0, float(wind_mw))
        self.m.optimize()
        if self.m.Status != GRB.OPTIMAL:
            return {"feasible": False, "shed_mw": np.nan, "op_cost": np.nan}
        shed = sum(v.X for v in self.shed.values())
        op = sum(float(b.loc[bus, "gen_cost"]) * v.X for bus, v in self.g.items())
        return {"feasible": True, "shed_mw": shed, "op_cost": op, "total_cost": self.m.ObjVal,
                "dispatch": {bus: v.X for bus, v in self.g.items()}, "renewable_used": {bus: v.X for bus, v in self.ren.items()},
                "flows": pd.Series({k: v.X for k, v in self.f.items()}), "shed": pd.Series({bus: v.X for bus, v in self.shed.items()})}


def simulate(config: str, xi: pd.DataFrame, tau: float = 0.0, voll: float = 1000.0) -> pd.DataFrame:
    """Run the operating problem of one plan for every row of xi. Returns y (1 = adequate), shed_mw, op_cost per row."""
    op = Operator(config, voll)
    rows = [op.run(r.demand_mult, r.solar_mw, r.wind_mw) for r in xi.itertuples()]
    if not all(r["feasible"] for r in rows):                       # the shedding model is always feasible; anything else is a solver fault
        raise RuntimeError(f"operating problem of plan {config} failed in {sum(not r['feasible'] for r in rows)} hour(s)")
    out = pd.DataFrame({"shed_mw": [r["shed_mw"] for r in rows], "op_cost": [r["op_cost"] for r in rows]}, index=xi.index)
    out.insert(0, "y", (out["shed_mw"] <= tau + 1e-6).astype(float))
    return out


def dataset(n_per_config: int, seed: int, name: str, tau: float = 0.0, scenarios: pd.DataFrame | None = None) -> pd.DataFrame:
    """The labelled dataset of the paper's layer 1: for every plan, n_per_config hours (synthetic unless `scenarios` is
    given) and the outcome. Cached as a CSV in tep/data/cache; delete the file to regenerate."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = "" if tau == 0.0 else f"_tau{tau:g}"
    path = CACHE_DIR / f"{name}_{n_per_config}_{seed}{tag}.csv"      # the file name is the cache key: name, size, seed, tau
    if path.exists():
        return pd.read_csv(path)
    rng_seed = seed
    frames, t0 = [], time.time()
    for cfg in paper.CONFIGS:
        xi = draw_scenarios(n_per_config, rng_seed) if scenarios is None else scenarios.sample(n=n_per_config, random_state=rng_seed)
        rng_seed += 1
        out = simulate(cfg, xi.reset_index(drop=True), tau)
        frame = pd.DataFrame({"x26": int(cfg[0]), "x36": int(cfg[1]), "x46": int(cfg[2])}, index=out.index)
        frames.append(pd.concat([frame, xi.reset_index(drop=True)[["demand_mult", "solar_mw", "wind_mw"]], out], axis=1))
    df = pd.concat(frames, ignore_index=True)[COLS]
    df.to_csv(path, index=False)
    print(f"{name}: {len(df)} operating problems solved in {time.time() - t0:.0f} s, cached in {path.name}")
    return df


def config_of(df: pd.DataFrame) -> pd.Series:
    return df["x26"].astype(int).astype(str) + df["x36"].astype(int).astype(str) + df["x46"].astype(int).astype(str)


def adequacy_table(df: pd.DataFrame, tau: float = 0.0) -> pd.DataFrame:
    """Empirical P(adequate | plan) per plan, recomputed from the stored shedding for the given tau."""
    y = (df["shed_mw"] <= tau + 1e-6).astype(float)
    g = y.groupby(config_of(df))
    return pd.DataFrame({"investment": pd.Series({c: paper.investment(c) for c in paper.CONFIGS}),
                         "P(adequate | plan)": g.mean(), "hours": g.size(),
                         "mean shed (MW)": df["shed_mw"].groupby(config_of(df)).mean(),
                         "mean operating cost ($/h)": df["op_cost"].groupby(config_of(df)).mean()})


def exact_optimum(p: pd.Series, eps: float) -> str | None:
    """Cheapest plan whose adequacy probability is at least 1 - eps (None if there is none)."""
    ok = [c for c in paper.CONFIGS if p[c] >= 1 - eps - 1e-12]
    return min(ok, key=paper.investment) if ok else None


def expected_cost_table(df: pd.DataFrame, voll: float) -> pd.DataFrame:
    """Expected-value planning: investment + mean over hours of (operating cost + voll x shed), per plan."""
    tab = adequacy_table(df)
    tab["expected shedding cost ($/h)"] = voll * tab["mean shed (MW)"]
    tab["objective ($/h)"] = tab["investment"] + tab["mean operating cost ($/h)"] + tab["expected shedding cost ($/h)"]
    return tab


# ------------------------------------------------------------------ scenario MILPs (one DC-OPF block per scenario)
def dc_block(m, xs: list, demand_mult=1.0, solar_mw=0.0, wind_mw=0.0, allow_shed=False, shed_switch=None,
             cost_weight=0.0, voll=1000.0, theta_max=np.pi):
    """One DC-OPF block sharing the three line binaries xs (in CANDIDATES order): generation, angles, flows with the
    big-M switch on the candidates, renewables, optional shedding. If shed_switch is a binary, shedding is allowed only
    when it is 1 (the sample-average chance constraint). cost_weight scales the operating cost in the objective."""
    b, cor, base = paper.BUSES, paper.CORRIDORS, paper.BASE_MVA
    load = b["load_mw"] * demand_mult
    avail = {SOLAR_BUS: solar_mw, WIND_BUS: wind_mw}
    g = {bus: m.addVar(lb=0, ub=float(b.loc[bus, "gen_max_mw"]), obj=cost_weight * float(b.loc[bus, "gen_cost"])) for bus in b.index if b.loc[bus, "gen_max_mw"] > 0}
    th = {bus: m.addVar(lb=-theta_max, ub=theta_max) for bus in b.index}
    th[b.index[0]].lb = th[b.index[0]].ub = 0.0
    ren = {bus: m.addVar(lb=0, ub=float(avail[bus])) for bus in avail}
    sh = {bus: m.addVar(lb=0, ub=float(load[bus]) if (allow_shed or shed_switch is not None) else 0.0,
                        obj=cost_weight * voll if allow_shed else 0.0) for bus in b.index}
    f = {k: m.addVar(lb=-float(cor.loc[k, "cap_mw"]), ub=float(cor.loc[k, "cap_mw"])) for k in cor.index}
    for bus in b.index:
        expr = gp.LinExpr(sh[bus])
        if bus in g: expr += g[bus]
        if bus in ren: expr += ren[bus]
        for k in cor.index:
            if cor.loc[k, "to"] == bus: expr += f[k]
            if cor.loc[k, "from"] == bus: expr -= f[k]
        m.addConstr(expr == float(load[bus]))
    for k in cor.index:
        i, j = int(cor.loc[k, "from"]), int(cor.loc[k, "to"])
        bc = base / float(cor.loc[k, "x"])
        cap = float(cor.loc[k, "cap_mw"])
        if cor.loc[k, "n_existing"] > 0:
            m.addConstr(f[k] == bc * (th[i] - th[j]))
        else:
            y = xs[paper.CANDIDATES.index(k)]
            M = bc * 2 * theta_max
            m.addConstr(f[k] <= cap * y)
            m.addConstr(f[k] >= -cap * y)
            m.addConstr(f[k] - bc * (th[i] - th[j]) <= M * (1 - y))
            m.addConstr(f[k] - bc * (th[i] - th[j]) >= -M * (1 - y))
    if shed_switch is not None:
        for bus in b.index:
            m.addConstr(sh[bus] <= float(load[bus]) * shed_switch)
    return {"g": g, "th": th, "f": f, "shed": sh, "ren": ren}


def _scenario_milp(xi: pd.DataFrame, mode: str, eps: float, time_limit: float):
    m = solver.new_model(f"{mode} K={len(xi)}")
    xs = [m.addVar(vtype=GRB.BINARY, obj=float(paper.CORRIDORS.loc[c, "cost"]), name=f"x_{c}") for c in paper.CANDIDATES]
    zs = []
    for k, row in enumerate(xi.itertuples()):
        z = m.addVar(vtype=GRB.BINARY, name=f"z{k}") if mode == "saa" else None
        dc_block(m, xs, row.demand_mult, row.solar_mw, row.wind_mw, shed_switch=z)
        if z is not None:
            zs.append(z)
    if zs:
        m.addConstr(gp.quicksum(zs) <= float(np.floor(eps * len(xi) + 1e-9)))
    m.Params.TimeLimit = time_limit
    m.Params.DualReductions = 0
    m.update()
    return m, xs, zs


def scenario_plan(xi: pd.DataFrame, mode: str = "robust", eps: float = 0.05, time_limit: float = 60.0) -> dict:
    """Robust plan (adequate in every scenario) or sample-average chance-constrained plan (shedding allowed in at most
    floor(eps K) scenarios), as one MILP with K DC-OPF blocks. Objective: investment only."""
    m, xs, zs = _scenario_milp(xi, mode, eps, time_limit)
    out = {"method": f"{mode} K={len(xi)}", "K": len(xi), "eps": eps if mode == "saa" else 0.0,
           "variables": m.NumVars, "binaries": m.NumBinVars, "rows": m.NumConstrs}
    t0 = time.time()
    try:
        m.optimize()
    except gp.GurobiError as err:
        out.update(status=f"not solved: {err}", seconds=time.time() - t0, plan=None, investment=np.nan, in_sample_violations=np.nan)
        return out
    out["seconds"] = time.time() - t0
    out["status"] = {GRB.OPTIMAL: "optimal", GRB.INFEASIBLE: "infeasible"}.get(m.Status, f"gurobi status {m.Status}")
    if m.SolCount == 0:
        out.update(plan=None, investment=np.nan, in_sample_violations=np.nan)
        return out
    cfg = "".join(str(int(round(x.X))) for x in xs)
    out.update(plan=cfg, investment=paper.investment(cfg), in_sample_violations=(sum(z.X for z in zs) / len(xi)) if zs else 0.0)
    return out


def robust_plan(xi: pd.DataFrame, time_limit: float = 60.0) -> dict:
    return scenario_plan(xi, "robust", 0.0, time_limit)


def saa_plan(xi: pd.DataFrame, eps: float = 0.05, time_limit: float = 60.0) -> dict:
    return scenario_plan(xi, "saa", eps, time_limit)


def plan_by_enumeration(xi: pd.DataFrame, mode: str = "robust", eps: float = 0.05) -> str | None:
    """The same two problems solved by trying the 8 plans on the K scenarios (a check of the MILPs)."""
    allowed = 0 if mode == "robust" else int(np.floor(eps * len(xi) + 1e-9))
    for cfg in sorted(paper.CONFIGS, key=paper.investment):
        violations = int((simulate(cfg, xi)["y"] < 0.5).sum())
        if violations <= allowed:
            return cfg
    return None


def model_size(K: int, mode: str = "saa") -> dict:
    """Variables, binaries and rows of the scenario MILP with K scenarios (counted from a one-scenario model, so that
    no large model is built: the size grows exactly linearly in K)."""
    m, xs, zs = _scenario_milp(draw_scenarios(1, 0), mode, 0.05, 1.0)
    n_x = len(paper.CANDIDATES)
    per_block_vars, per_block_bin, per_block_rows = m.NumVars - n_x, m.NumBinVars - n_x, m.NumConstrs - (1 if mode == "saa" else 0)
    return {"K": K, "variables": n_x + K * per_block_vars, "binaries": n_x + K * per_block_bin,
            "rows": K * per_block_rows + (1 if mode == "saa" else 0)}
