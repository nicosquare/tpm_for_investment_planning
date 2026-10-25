"""Garver's 6-bus system as a PyPSA network with load shedding.

Data: Romero, Monticelli, Garcia, Haffner, "Test systems and mathematical
models for transmission network expansion planning", IEE Proc. GTD 149(1),
2002, Tables 1-2 (from Garver, IEEE Trans. PAS 89(7), 1970). Reactances are in
p.u. on a 100 MVA base; costs in 10^3 US$ per circuit.

A configuration is a dict corridor -> circuits added, e.g. {"4-6": 3, "3-5": 1}.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pypsa

BASE_MVA = 100.0
V_NOM_KV = 230.0  # PyPSA wants line reactance in ohm; only x_pu matters for DC flows.

LOAD_MW = {1: 80.0, 2: 240.0, 3: 40.0, 4: 160.0, 5: 240.0, 6: 0.0}
GEN_MAX_MW = {1: 150.0, 3: 360.0, 6: 600.0}
GEN_FIXED_MW = {1: 50.0, 3: 165.0, 6: 545.0}  # Romero's no-redispatch levels, sum 760

# corridor: (existing circuits, reactance p.u., rating MW per circuit, cost per circuit)
CORRIDORS = {
    "1-2": (1, 0.40, 100.0, 40.0),
    "1-3": (0, 0.38, 100.0, 38.0),
    "1-4": (1, 0.60, 80.0, 60.0),
    "1-5": (1, 0.20, 100.0, 20.0),
    "1-6": (0, 0.68, 70.0, 68.0),
    "2-3": (1, 0.20, 100.0, 20.0),
    "2-4": (1, 0.40, 100.0, 40.0),
    "2-5": (0, 0.31, 100.0, 31.0),
    "2-6": (0, 0.30, 100.0, 30.0),
    "3-4": (0, 0.59, 82.0, 59.0),
    "3-5": (1, 0.20, 100.0, 20.0),
    "3-6": (0, 0.48, 100.0, 48.0),
    "4-5": (0, 0.63, 75.0, 63.0),
    "4-6": (0, 0.30, 100.0, 30.0),
    "5-6": (0, 0.61, 78.0, 61.0),
}

# G1 candidate set (plan, 16 Oct): maximum circuits added per corridor -> 4*3*2*2*2 = 96 networks.
CANDIDATES = {"4-6": 3, "2-6": 2, "3-5": 1, "2-5": 1, "5-6": 1}

# G2 (notes/case_b_g2_design.md): 0-3 circuits on each corridor of a nested set, G1's corridors first, then the rest
# of Romero's table cheapest first -> 4^D plans (D = 5: 1,024 ... D = 15: 1.1 billion).
G2_ORDER = ("4-6", "2-6", "3-5", "2-5", "5-6", "1-5", "2-3", "1-3", "1-2", "2-4", "3-6", "3-4", "1-4", "4-5", "1-6")
INSTANCES = {"g1": CANDIDATES, **{f"g2-{d}": {c: 3 for c in G2_ORDER[:d]} for d in (5, 8, 11, 15)}}

# G1 calibration (reference, 17 Oct; notes/case_b_instance.md): bus 6 = firm + wind; a day fails when its
# shed energy / demand > TAU = 1%, the same event as Case A's shortfall ratio, with Case A's eps grid
# (0.10 / 0.05 / 0.01 -> optimal costs 80 / 80 / 110).
FIRM_MW6, WIND_MW6 = 300.0, 400.0
TAU = 0.01

SHED_COST = 1e4  # per MWh; far above any generation cost, so shedding is the last resort
GEN_COST = 1.0  # shortcut: uniform thermal cost, replace with real costs if dispatch cost matters


# A config is the expansion plan n in notes/case_b_instance.md: config[corridor] = Romero's n_ij.
def configurations(candidates=CANDIDATES) -> list[dict[str, int]]:
    """Every configuration of the candidate set, as corridor -> circuits added."""
    corridors = list(candidates)
    return [dict(zip(corridors, counts)) for counts in itertools.product(*(range(m + 1) for m in candidates.values()))]


def investment_cost(config: dict[str, int]) -> float:
    return sum(n * CORRIDORS[c][3] for c, n in config.items())


def build_network(config: dict[str, int], snapshots=1, gen_max_mw=GEN_MAX_MW, wind_mw: float = 0.0) -> pypsa.Network:
    """Garver network with the configuration's added circuits, nominal loads and a shedding generator per load bus.

    Each corridor is one PyPSA line for its parallel circuits: x = x_circuit / circuits and
    s_nom = circuits x rating (PyPSA's ``num_parallel`` only applies to standard line types).
    Loads and generator availability can be overwritten per snapshot.
    """
    unknown = set(config) - set(CORRIDORS)
    assert not unknown, f"unknown corridors {unknown}"
    n = pypsa.Network()
    n.set_snapshots(pd.RangeIndex(snapshots) if isinstance(snapshots, int) else snapshots)
    n.add("Carrier", ["AC", "thermal", "wind", "shed"])
    ohm_per_pu = V_NOM_KV**2 / BASE_MVA
    for b in LOAD_MW:
        n.add("Bus", str(b), v_nom=V_NOM_KV, carrier="AC")
    for corridor, (existing, x_pu, rating, _) in CORRIDORS.items():
        circuits = existing + config.get(corridor, 0)
        if circuits == 0:
            continue
        i, j = corridor.split("-")
        n.add("Line", corridor, bus0=i, bus1=j, x=x_pu * ohm_per_pu / circuits, s_nom=circuits * rating, carrier="AC")
    for b, p_max in gen_max_mw.items():
        n.add("Generator", f"G{b}", bus=str(b), p_nom=p_max, marginal_cost=GEN_COST, carrier="thermal")
    if wind_mw > 0:
        # Bus 6 is the "north" hub (plan, 16 Oct); availability is set per snapshot by simulate_days.
        n.add("Generator", "W6", bus="6", p_nom=wind_mw, marginal_cost=0.0, carrier="wind")
    for b, mw in LOAD_MW.items():
        if mw > 0:
            n.add("Load", f"L{b}", bus=str(b), p_set=mw)
            # p_nom is a placeholder: set_loads widens it to the scenario's peak at that bus.
            n.add("Generator", f"shed{b}", bus=str(b), p_nom=mw, marginal_cost=SHED_COST, carrier="shed")
    return n


def set_loads(n: pypsa.Network, loads_mw: pd.DataFrame) -> None:
    """Per-snapshot loads (columns = load buses as ints); shedding capacity follows the load."""
    n.loads_t.p_set = loads_mw.rename(columns=lambda b: f"L{b}")
    for b in loads_mw.columns:
        n.generators.loc[f"shed{b}", "p_nom"] = float(loads_mw[b].max())


def simulate_days(config, loads: dict[int, pd.DataFrame], wind_cf: np.ndarray, firm_mw6: float, wind_mw: float) -> np.ndarray:
    """Daily shed energy / daily demand for each day, with bus 6 as firm_mw6 thermal plus wind.

    loads: bus -> (days x 24) MW; wind_cf: (days x 24) per-unit wind availability. Hours are
    independent (no storage), so all days are snapshots of one dispatch.
    """
    days = len(next(iter(loads.values())))
    n = build_network(config, snapshots=days * 24, gen_max_mw=GEN_MAX_MW | {6: firm_mw6}, wind_mw=wind_mw)
    set_loads(n, pd.DataFrame({b: frame.to_numpy().ravel() for b, frame in loads.items()}))
    if wind_mw > 0:
        n.generators_t.p_max_pu = pd.DataFrame({"W6": np.asarray(wind_cf).ravel()}, index=n.snapshots)
    shed = solve(n).to_numpy().reshape(days, 24).sum(axis=1)
    demand = sum(frame.to_numpy() for frame in loads.values()).sum(axis=1)
    return shed / demand


def network(firm_mw6: float = FIRM_MW6, wind_mw: float = WIND_MW6, candidates=CANDIDATES):
    """Garver as a ``network.Network`` (bus 6 = firm thermal + a wind hub)."""
    from .network import Network
    return Network(tuple(LOAD_MW), {b: mw for b, mw in LOAD_MW.items() if mw > 0}, GEN_MAX_MW | {6: firm_mw6},
                   CORRIDORS, candidates, {"wind": (6, wind_mw)}, BASE_MVA)


def shed_ratio(config, loads: dict[int, np.ndarray], wind_cf: np.ndarray, firm_mw6: float, wind_mw: float) -> np.ndarray:
    """The dispatch of ``simulate_days`` as one sparse LP per day (``network.shed_ratio``), without PyPSA.
    loads: bus -> (days x 24) MW; wind_cf: (days x 24). Returns daily shed energy / daily demand (days,)."""
    from . import network as net
    return net.shed_ratio(network(firm_mw6, wind_mw), config, loads, {"wind": np.asarray(wind_cf)})


def solve(n: pypsa.Network) -> pd.Series:
    """DC dispatch with load shedding; returns shed MW per snapshot."""
    status, condition = n.optimize(
        solver_name="highs", solver_options={"output_flag": False}, log_to_console=False, include_objective_constant=False
    )
    assert status == "ok", f"{status}: {condition}"
    shed = [g for g in n.generators.index if g.startswith("shed")]
    return n.generators_t.p[shed].sum(axis=1)
