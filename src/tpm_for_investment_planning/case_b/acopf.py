"""Case B with AC physics: the G1 Garver instance solved by AC optimal power flow (PYPOWER).

Same instance as the DC model (``garver``): Romero's topology, reactances, ratings and candidate circuits, bus 6 as
firm thermal + wind, per-hour loads, load shedding only as a last resort. Garver gives no AC data, so the missing
parameters follow the convention of the AC Garver variant of Marecek, Mevissen and Villumsen (PSCC 2016), whose
lines all have r = x / 10:
- line resistance r = 0.1 x per circuit, no line charging; parallel circuits are separate branches;
- reactive load Q = 0.2 P at every load bus (constant power factor, kept when load is shed);
- voltage limits 0.95-1.05 pu at every bus; bus 1 is the reference;
- thermal generators may produce up to 0.3 x their active capacity in reactive power and absorb up to 10 MVAr;
  wind produces no reactive power.
Reactive support: a switched capacitor bank at every load bus, able to inject 0 to ``SHUNT_FRACTION`` x the bus's
design-peak reactive load (a reactive-only generator, so the OPF switches it in only when needed). Fixed capacitors of
that size raise voltages above 1.05 pu at night, when load falls to 27% of the design peak (calibration, 20 Oct 2026).
Shedding is a dispatchable load per load bus (MATPOWER's constant-power-factor dispatchable loads) at
``garver.SHED_COST`` per MWh, so the OPF sheds only when no feasible dispatch serves all load.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path

from . import garver

R_OVER_X = 0.1
Q_OVER_P = 0.2
V_LIMITS = (0.95, 1.05)
Q_MAX_FRACTION = 0.3
Q_MIN_MVAR = -10.0
SHUNT_FRACTION = 1.0  # calibration probe, 20 Oct 2026: clears ordinary hours, converges down to the lightest hour


def case(config: dict[str, int], loads_mw: dict[int, float], wind_mw: float, firm_mw6: float = garver.FIRM_MW6,
         shunt_fraction: float | None = None) -> dict:
    """PYPOWER case for one plan and one hour (loads in MW per load bus, available wind MW at bus 6)."""
    buses = sorted(garver.LOAD_MW)
    lines = [(c, k) for c, (existing, *_rest) in garver.CORRIDORS.items() for k in range(existing + config.get(c, 0))]
    connected = {int(b) for c, _ in lines for b in c.split("-")}
    shunt = SHUNT_FRACTION if shunt_fraction is None else shunt_fraction
    bus = []
    for b in buses:
        kind = 3 if b == 1 else (2 if b in garver.GEN_MAX_MW else 1)
        if b not in connected:
            kind = 4  # isolated: bus 6 when no circuit reaches it
        bus.append([b, kind, 0, 0, 0, 0, 1, 1.0, 0, garver.V_NOM_KV, 1, V_LIMITS[1], V_LIMITS[0]])
    gen, cost = [], []

    def add(at, p_max, p_min, q_max, q_min, price):
        gen.append([at, 0, 0, q_max, q_min, 1.0, garver.BASE_MVA, int(at in connected), p_max, p_min] + [0] * 11)
        cost.append([2, 0, 0, 2, price, 0])

    for b, p_max in (garver.GEN_MAX_MW | {6: firm_mw6}).items():
        add(b, p_max, 0, Q_MAX_FRACTION * p_max, Q_MIN_MVAR, garver.GEN_COST)
    add(6, wind_mw, 0, 0, 0, 0.0)
    for b, p in loads_mw.items():  # switched capacitor bank: 0 <= Q <= shunt x peak reactive load, no active power
        if p > 0:
            add(b, 0.0, 0.0, shunt * Q_OVER_P * garver.LOAD_MW[b], 0.0, 0.0)
    for b, p in loads_mw.items():
        if p > 0:  # dispatchable load: -P <= Pg <= 0 with Qg = Q_OVER_P * Pg
            add(b, 0.0, -p, 0.0, -Q_OVER_P * p, garver.SHED_COST)
    branch = []
    for c, _ in lines:
        i, j = map(int, c.split("-"))
        _, x, rating, _ = garver.CORRIDORS[c]
        branch.append([i, j, R_OVER_X * x, x, 0, rating, rating, rating, 0, 0, 1, -360, 360])
    return dict(version="2", baseMVA=garver.BASE_MVA, bus=np.array(bus, float), gen=np.array(gen, float),
                branch=np.array(branch, float), gencost=np.array(cost, float))


# PIPS retries for hours that do not converge with the defaults: shedding costs 10^4 x generation, and the default
# 1e-6 tolerances then often stall (20 Oct probe: all 46 non-converged hours of the weakest plan converged with 1e-5).
RETRIES = (dict(), dict(PDIPM_MAX_IT=500, PDIPM_GRADTOL=1e-5, PDIPM_COMPTOL=1e-5, PDIPM_COSTTOL=1e-5),
           dict(OPF_ALG=565, PDIPM_MAX_IT=500, PDIPM_GRADTOL=1e-5, PDIPM_COMPTOL=1e-5, PDIPM_COSTTOL=1e-5))


def shed_mw(config, loads_mw: dict[int, float], wind_mw: float, firm_mw6: float = garver.FIRM_MW6,
            shunt_fraction: float | None = None) -> float | None:
    """MW shed by the AC OPF in one hour, or None when no attempt in ``RETRIES`` converges."""
    return _shed(case(config, loads_mw, wind_mw, firm_mw6, shunt_fraction), loads_mw)


HUB_Q_OVER_P = float(np.tan(np.arccos(0.95)))  # grid-code reactive capability of the wind and solar hubs (28 Oct)
RTS24_SHUNT_FRACTION = 1.0  # bank size / peak reactive demand; set by the calibration rule (notes/case_b_rts24_design.md)
# 28 Oct (notes/case_b_rts24_design.md, "AC candidate list"): the 6-10 cable's charging (b = 2.459 pu) is compensated
# by the 100 Mvar bus-6 reactor, so every added 6-10 circuit carries its own; capacitors installed at the buses where
# voltage limits bind in the shedding hours (Mvar, 0 to size).
CABLE_REACTOR_MVAR = 100.0
RTS24_CAPACITORS = {4: 100.0, 5: 100.0, 6: 100.0, 12: 100.0, 24: 100.0}


def rts24_case(plan: dict[str, int], loads_mw: dict[int, float], hubs_mw: dict[str, float], *, absorb: bool = False,
               v_limits: tuple[float, float] = V_LIMITS, hub_q_over_p: float = HUB_Q_OVER_P,
               shunt_fraction: float | None = None, scale: float | None = None, south: float | None = None,
               north: float | None = None, capacitors: dict[int, float] | None = None) -> dict:
    """PYPOWER case for the calibrated RTS-24 (rts24.transition()) in one hour. AC data from PYPOWER's case24_ieee_rts:
    line resistance and charging, transformer taps, generator and synchronous-condenser reactive limits, the bus-6
    reactor; active and reactive load and generator limits scaled by rts24.SCALE as the DC model (the reactor is not: it
    compensates the 6-10 cable's charging, a property of the line, which is not scaled either; scaling it made bus 6
    collapse, 28 Oct), thermal
    units retired as in rts24.transition() (``scale``, ``south``, ``north``: its arguments, default the x 3 scenario).
    Added circuits copy their corridor's existing branch; a new corridor (Fang and Hill's Table I, no AC data) takes
    its reactance with the median r/x and b/x of the existing lines at its voltage level; per-circuit ratings from Fang
    and Hill (rts24.EXISTING, rts24.NEW), as the DC model. Wind and solar hubs
    (``hubs_mw``: available MW this hour) supply or absorb reactive power up to ``hub_q_over_p`` x that MW (grid-code
    capability, power factor 0.95 at full output; 0 = active power only); a switched capacitor bank at every load bus and
    shedding through dispatchable loads at garver.SHED_COST, as in the Garver AC model. Calibration options (28 Oct):
    ``absorb`` lets each bank also absorb up to its size (a switched shunt reactor), ``v_limits`` the bus voltage band.
    Each added 6-10 circuit carries a CABLE_REACTOR_MVAR reactor at bus 6; ``capacitors`` (default RTS24_CAPACITORS;
    {} for none): installed capacitors, bus -> Mvar."""
    from . import rts24
    c = rts24.case()
    scale = rts24.SCALE if scale is None else scale
    south = rts24.SOUTH_RETIRED if south is None else south
    north = rts24.NORTH_RETIRED if north is None else north
    q_over_p = {int(b): (q / pd if pd > 0 else 0.0) for b, pd, q in zip(c["bus"][:, 0], c["bus"][:, 2], c["bus"][:, 3])}
    bus = c["bus"].copy()
    bus[:, 2:4] = 0.0  # loads enter as dispatchable loads below
    bus[:, 11], bus[:, 12] = v_limits[1], v_limits[0]
    bus[bus[:, 0] == 6, 5] -= CABLE_REACTOR_MVAR * plan.get("6-10", 0)
    gen, cost = [], []

    def add(row, at, p_max, p_min, q_max, q_min, price):
        g = row.copy() if row is not None else np.zeros(21)
        g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9] = at, 0, 0, q_max, q_min, 1.0, c["baseMVA"], 1, p_max, p_min
        gen.append(g[:21]); cost.append([2, 0, 0, 2, price, 0])

    for row in c["gen"]:
        b = int(row[0])
        keep = scale * (1 - (south if b <= 10 else north)) if row[8] > 0 else scale  # condenser: Q only
        add(row, b, row[8] * keep, 0.0, row[3] * keep, row[4] * keep, garver.GEN_COST if row[8] > 0 else 0.0)
    hub_bus = {"wind": rts24.WIND_BUS, "solar": rts24.SOLAR_BUS}
    for name, mw in hubs_mw.items():
        add(None, hub_bus[name], mw, 0.0, hub_q_over_p * mw, -hub_q_over_p * mw, 0.0)
    peak = rts24.transition(scale=scale, south=south, north=north).load_mw
    for b, p in loads_mw.items():  # switched capacitor bank, as in the Garver model: 0 <= Q <= shunt x peak reactive load
        if p > 0:
            size = (RTS24_SHUNT_FRACTION if shunt_fraction is None else shunt_fraction) * q_over_p[b] * peak[b]
            add(None, b, 0.0, 0.0, size, -size if absorb else 0.0, 0.0)
    for b, mvar in (RTS24_CAPACITORS if capacitors is None else capacitors).items():
        add(None, b, 0.0, 0.0, mvar, 0.0, 0.0)
    for b, p in loads_mw.items():
        if p > 0:  # dispatchable load: -P <= Pg <= 0 with Qg = (Q/P) Pg
            add(None, b, 0.0, -p, 0.0, -q_over_p[b] * p, garver.SHED_COST)
    rows = {}
    for r in c["branch"]:
        rows.setdefault((int(min(r[0], r[1])), int(max(r[0], r[1]))), r)
    branch = []
    for r in c["branch"]:
        g = r.copy(); key = (int(min(r[0], r[1])), int(max(r[0], r[1])))
        g[5:8] = rts24.EXISTING[key][1]
        branch.append(g)
    kv = {int(b): kv for b, kv in zip(c["bus"][:, 0], c["bus"][:, 9])}
    lines = [r for r in c["branch"] if r[8] == 0]  # lines, not transformers

    def ratio(level, col):
        return float(np.median([r[col] / r[3] for r in lines if kv[int(r[0])] == level and kv[int(r[1])] == level]))

    for corridor, n in plan.items():
        i, j = map(int, corridor.split("-"))
        if (i, j) in rows:
            template = rows[(i, j)].copy()
            template[5:8] = rts24.EXISTING[(i, j)][1]
        else:  # new corridor: Fang and Hill's reactance and rating, typical r/x and b/x of its voltage level
            x, rating, _ = rts24.NEW[(i, j)]
            template = lines[0].copy()
            template[0], template[1], template[3], template[5:8] = i, j, x, rating
            template[2], template[4] = ratio(kv[i], 2) * x, ratio(kv[i], 4) * x
        for _ in range(n):
            branch.append(template.copy())
    return dict(version="2", baseMVA=c["baseMVA"], bus=bus, gen=np.array(gen, float), branch=np.array(branch, float),
                gencost=np.array(cost, float))


def rts24_shed_mw(plan: dict[str, int], loads_mw: dict[int, float], hubs_mw: dict[str, float], solver: str = "ipopt",
                  **options) -> float | None:
    """MW shed by the AC OPF of the calibrated RTS-24 in one hour, or None when the solver does not converge.
    ``solver``: "ipopt" (canonical since 28 Oct: converges on every hour PIPS failed, and agrees with PIPS where PIPS
    converges) or "pips" (PYPOWER, with ``RETRIES``); ``options``: rts24_case's calibration options."""
    ppc = rts24_case(plan, loads_mw, hubs_mw, **options)
    return shed_ipopt(ppc, loads_mw) if solver == "ipopt" else _shed(ppc, loads_mw)


def _shed(ppc: dict, loads_mw: dict[int, float]) -> float | None:
    from pypower.api import ppoption, runopf

    for options in RETRIES:
        result = runopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0, **options))
        if result["success"]:
            served = -result["gen"][:, 1][result["gen"][:, 9] < 0].sum()  # dispatchable loads: generators with Pmin < 0
            return float(sum(p for p in loads_mw.values() if p > 0) - served)
    return None


def garver_day(plan: dict[str, int], seed: int, position: int) -> dict:
    """AC shed ratio of one plan on one Garver day (load draw ``seed``, weather day ``position``): shed energy over
    demand, the date, and the hours with no converged OPF (counted as failures by the callers). Module-level, so
    spawned worker processes can run it (G1-AC labels and truth)."""
    import logging
    import warnings
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    from . import model
    dates, cf, loads = model.day_hours(seed, position // 500)
    k = position % 500
    shed, unresolved = 0.0, 0
    for h in range(24):
        s = shed_mw(plan, {b: loads[b][k, h] for b in loads}, garver.WIND_MW6 * cf[k, h])
        unresolved += s is None
        shed += s or 0.0
    return dict(date=dates[k], ac_ratio=shed / sum(loads[b][k].sum() for b in loads), unresolved_hours=unresolved)


# Ipopt (28 Oct): PYPOWER's interior point (PIPS) leaves about 12% of RTS-24 hours unconverged, and changing the model
# moves the failures around rather than removing them (experiments/rts24/ac/diagnose.py), the signature of the solver.
# The same case dictionary, solved as a polar-form AC OPF in Pyomo with Ipopt (binary from conda-forge; path from the
# IPOPT environment variable, else `ipopt` on PATH, else the ipopt conda environment).
IPOPT_DEFAULT = Path.home() / "miniconda3/envs/ipopt/bin/ipopt"


def _ipopt_path() -> str:
    import os
    import shutil
    return os.environ.get("IPOPT") or shutil.which("ipopt") or str(IPOPT_DEFAULT)


def shed_ipopt(ppc: dict, loads_mw: dict[int, float], details: bool = False):
    """MW shed by the AC OPF of a PYPOWER case (MATPOWER conventions: per-unit on baseMVA, pi-model branches with taps
    and line charging, bus shunts, linear generator costs, dispatchable loads with constant power factor), solved by
    Ipopt from a flat start; None when Ipopt does not reach a locally optimal point. ``details``: also the buses at a
    voltage limit and the lines at their rating (dict: shed, v_low, v_high, saturated)."""
    import pyomo.environ as pyo

    base = ppc["baseMVA"]
    bus, gen, branch, gencost = ppc["bus"], ppc["gen"], ppc["branch"], ppc["gencost"]
    buses = [int(b) for b in bus[:, 0]]
    gens = [k for k in range(len(gen)) if gen[k, 7] > 0]
    lines = [k for k in range(len(branch)) if branch[k, 10] > 0]
    ref = next(int(b) for b, t in zip(bus[:, 0], bus[:, 1]) if t == 3)
    m = pyo.ConcreteModel()
    m.V = pyo.Var(buses, bounds=lambda _, b: tuple(bus[buses.index(b), [12, 11]]), initialize=1.0)
    m.A = pyo.Var(buses, bounds=(-np.pi, np.pi), initialize=0.0)
    m.A[ref].fix(0.0)
    m.P = pyo.Var(gens, bounds=lambda _, k: (gen[k, 9] / base, gen[k, 8] / base), initialize=lambda _, k: 0.5 * (gen[k, 8] + gen[k, 9]) / base)
    m.Q = pyo.Var(gens, bounds=lambda _, k: (gen[k, 4] / base, gen[k, 3] / base), initialize=0.0)
    m.pf = pyo.ConstraintList()
    for k in gens:
        if gen[k, 9] < 0:  # dispatchable load: Qg = (Qmin / Pmin) Pg
            m.pf.add(m.Q[k] == gen[k, 4] / gen[k, 9] * m.P[k])
    y = {}
    for k in lines:
        r, x, b, tau, shift = branch[k, 2], branch[k, 3], branch[k, 4], branch[k, 8] or 1.0, np.deg2rad(branch[k, 9])
        ys = 1.0 / complex(r, x)
        t = tau * np.exp(1j * shift)
        y[k] = ((ys + 0.5j * b) / tau ** 2, -ys / np.conj(t), -ys / t, ys + 0.5j * b)  # Yff, Yft, Ytf, Ytt

    def flows(k):
        f, to = int(branch[k, 0]), int(branch[k, 1])
        yff, yft, ytf, ytt = y[k]
        d = m.A[f] - m.A[to]
        pf = m.V[f] ** 2 * yff.real + m.V[f] * m.V[to] * (yft.real * pyo.cos(d) + yft.imag * pyo.sin(d))
        qf = -m.V[f] ** 2 * yff.imag + m.V[f] * m.V[to] * (yft.real * pyo.sin(d) - yft.imag * pyo.cos(d))
        pt = m.V[to] ** 2 * ytt.real + m.V[to] * m.V[f] * (ytf.real * pyo.cos(-d) + ytf.imag * pyo.sin(-d))
        qt = -m.V[to] ** 2 * ytt.imag + m.V[to] * m.V[f] * (ytf.real * pyo.sin(-d) - ytf.imag * pyo.cos(-d))
        return f, to, pf, qf, pt, qt

    out_p = {b: 0 for b in buses}
    out_q = {b: 0 for b in buses}
    m.limits = pyo.ConstraintList()
    for k in lines:
        f, to, pf, qf, pt, qt = flows(k)
        out_p[f] += pf; out_q[f] += qf; out_p[to] += pt; out_q[to] += qt
        if branch[k, 5] > 0:
            m.limits.add(pf ** 2 + qf ** 2 <= (branch[k, 5] / base) ** 2)
            m.limits.add(pt ** 2 + qt ** 2 <= (branch[k, 5] / base) ** 2)
    at = {b: [k for k in gens if int(gen[k, 0]) == b] for b in buses}
    m.balance = pyo.ConstraintList()
    for i, b in enumerate(buses):
        gs, bs = bus[i, 4] / base, bus[i, 5] / base
        m.balance.add(sum(m.P[k] for k in at[b]) - bus[i, 2] / base - gs * m.V[b] ** 2 == out_p[b])
        m.balance.add(sum(m.Q[k] for k in at[b]) - bus[i, 3] / base + bs * m.V[b] ** 2 == out_q[b])
    m.cost = pyo.Objective(expr=sum(gencost[k, 4] * m.P[k] for k in gens))
    solver = pyo.SolverFactory("ipopt", executable=_ipopt_path())
    solver.options.update({"tol": 1e-7, "max_iter": 3000, "print_level": 0})
    result = solver.solve(m, load_solutions=False)
    if result.solver.termination_condition not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.locallyOptimal):
        return None
    m.solutions.load_from(result)
    served = -sum(pyo.value(m.P[k]) for k in gens if gen[k, 9] < 0) * base
    shed = float(sum(p for p in loads_mw.values() if p > 0) - served)
    if not details:
        return shed
    v = {b: pyo.value(m.V[b]) for b in buses}
    saturated = []
    for k in lines:
        if branch[k, 5] > 0:
            f, to, pf, qf, pt, qt = flows(k)
            if max(pyo.value(pf) ** 2 + pyo.value(qf) ** 2, pyo.value(pt) ** 2 + pyo.value(qt) ** 2) ** 0.5 >= 0.999 * branch[k, 5] / base:
                saturated.append(f"{int(branch[k, 0])}-{int(branch[k, 1])}")
    lo, hi = {b: bus[i, 12] for i, b in enumerate(buses)}, {b: bus[i, 11] for i, b in enumerate(buses)}
    return dict(shed=shed, v_low=[b for b in buses if v[b] <= lo[b] + 1e-4], v_high=[b for b in buses if v[b] >= hi[b] - 1e-4],
                saturated=sorted(set(saturated)))
