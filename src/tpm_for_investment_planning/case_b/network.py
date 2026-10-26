"""A Case B network (Garver, IEEE RTS-24): buses, loads, thermal generation, corridors and candidates, renewable hubs;
and its DC dispatch with load shedding as one sparse LP per day (scipy's HiGHS).

The dispatch is the one of ``garver.simulate_days`` (PyPSA), written directly because the campaigns solve it on
hundreds of thousands of (day, plan) pairs, where PyPSA's model building (about 1.7 s per one-day solve) dominates:
DC flows on each corridor's merged circuits, thermal generation at GEN_COST, free renewables at their hubs, shedding
at SHED_COST. Returns daily shed energy / daily demand.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GEN_COST, SHED_COST = 1.0, 1e4  # per MWh; shedding is the last resort (as garver.GEN_COST / SHED_COST)


@dataclass(frozen=True)
class Network:
    buses: tuple[int, ...]
    load_mw: dict[int, float]  # design peak per load bus
    gen_max_mw: dict[int, float]  # thermal capacity per bus
    corridors: dict[str, tuple[int, float, float, float]]  # "i-j": (existing circuits, x p.u., MW per circuit, cost)
    candidates: dict[str, int]  # corridor -> maximum circuits added
    hubs: dict[str, tuple[int, float]] = field(default_factory=dict)  # "wind" / "solar" -> (bus, MW)
    base_mva: float = 100.0

    def lines(self, plan: dict[str, int]):
        """(i, j, circuits, x, rating) of every corridor with at least one circuit under the plan."""
        unknown = set(plan) - set(self.corridors)
        assert not unknown, f"unknown corridors {unknown}"
        out = []
        for c, (existing, x, rating, _) in self.corridors.items():
            n = existing + plan.get(c, 0)
            if n:
                i, j = map(int, c.split("-"))
                out.append((i, j, n, x, rating))
        return out

    def cost(self, plan: dict[str, int]) -> float:
        return sum(n * self.corridors[c][3] for c, n in plan.items())


def shed_ratio(net: Network, plan, loads: dict[int, np.ndarray], availability: dict[str, np.ndarray]) -> np.ndarray:
    """Daily shed energy / daily demand (days,). loads: bus -> (days x 24) MW; availability: hub -> (days x 24) p.u."""
    from scipy.optimize import linprog
    from scipy.sparse import block_diag, coo_matrix

    buses, load_buses, lines = list(net.buses), [b for b in loads], net.lines(plan)
    hubs = {name: hub for name, hub in net.hubs.items() if name in availability}
    # one hour's variables: thermal per generator bus, one per hub, shed per load bus, angle per bus
    col = {("g", b): k for k, b in enumerate(net.gen_max_mw)}
    col |= {("r", name): len(col) + k for k, name in enumerate(hubs)}
    col |= {("s", b): len(col) + k for k, b in enumerate(load_buses)}
    col |= {("a", b): len(col) + k for k, b in enumerate(buses)}
    width, row = len(col), {b: r for r, b in enumerate(buses)}
    rows, cols, vals = [], [], []  # one hour's balance rows (bus order), then flow-limit rows (2 per line)
    for b in net.gen_max_mw:
        rows.append(row[b]); cols.append(col["g", b]); vals.append(1.0)
    for name, (b, _) in hubs.items():
        rows.append(row[b]); cols.append(col["r", name]); vals.append(1.0)
    for b in load_buses:
        rows.append(row[b]); cols.append(col["s", b]); vals.append(1.0)
    for i, j, n, x, _ in lines:
        k = net.base_mva * n / x
        rows += [row[i], row[i], row[j], row[j]]
        cols += [col["a", i], col["a", j], col["a", j], col["a", i]]
        vals += [-k, k, -k, k]
    eq_hour = coo_matrix((vals, (rows, cols)), shape=(len(buses), width))
    rows, cols, vals, limit = [], [], [], []
    for i, j, n, x, rating in lines:
        k = net.base_mva * n / x
        for sign in (1.0, -1.0):
            rows += [len(limit)] * 2; cols += [col["a", i], col["a", j]]; vals += [sign * k, -sign * k]; limit.append(n * rating)
    ub_hour = coo_matrix((vals, (rows, cols)), shape=(len(limit), width))
    hourly_cost = np.zeros(width)
    hourly_cost[[col["g", b] for b in net.gen_max_mw]] = GEN_COST
    hourly_cost[[col["s", b] for b in load_buses]] = SHED_COST
    # one reference angle per connected part of the network: otherwise every angle shift is a zero-cost direction,
    # which HiGHS's presolve misreads as unbounded (G2, 25 Oct)
    part = {b: b for b in buses}

    def root(b):
        while part[b] != b:
            b = part[b]
        return b

    for i, j, *_ in lines:
        part[root(i)] = root(j)
    angle = [(0.0, 0.0) if root(b) == b else (None, None) for b in buses]
    thermal = [(0.0, mw) for mw in net.gen_max_mw.values()]
    days = len(next(iter(loads.values())))
    out = []
    for day in range(days):
        hours = len(next(iter(loads.values()))[day])
        bounds = []
        for h in range(hours):
            bounds += thermal + [(0.0, mw * availability[name][day][h]) for name, (_, mw) in hubs.items()] \
                + [(0.0, loads[b][day][h]) for b in load_buses] + angle
        b_eq = np.concatenate([[loads[b][day][h] if b in loads else 0.0 for b in buses] for h in range(hours)])
        res = linprog(np.tile(hourly_cost, hours), A_ub=block_diag([ub_hour] * hours, format="csr"), b_ub=np.tile(limit, hours),
                      A_eq=block_diag([eq_hour] * hours, format="csr"), b_eq=b_eq, bounds=bounds, method="highs")
        assert res.status == 0, res.message
        shed = res.x.reshape(hours, width)[:, [col["s", b] for b in load_buses]].sum()
        out.append(shed / sum(loads[b][day].sum() for b in load_buses))
    return np.array(out)


def instance(name: str) -> Network:
    """A named Case B instance: "g1", "g2-5" ... "g2-15" (Garver) or "rts24" (the calibrated RTS-24)."""
    if name == "rts24":
        from . import rts24
        return rts24.transition()
    from . import garver
    return garver.network(candidates=garver.INSTANCES[name])
