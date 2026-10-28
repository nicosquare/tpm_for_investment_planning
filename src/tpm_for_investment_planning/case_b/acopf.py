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
    from pypower.api import ppoption, runopf

    ppc = case(config, loads_mw, wind_mw, firm_mw6, shunt_fraction)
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
