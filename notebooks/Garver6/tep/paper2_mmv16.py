"""Garver6y: the modified six-bus instance of paper 2.

[MMV16] J. Marecek, M. Mevissen, J. C. Villumsen, "MINLP in Transmission Expansion Planning",
        arXiv:1603.04375, 2016. Page numbers below are those of the 8-page arXiv PDF.  File: papers/1603.04375v1.pdf

Every table here is copied from the paper. The few values that are NOT in the paper are marked "notebook choice".
The file has two sections: INPUT DATA, which the models are built from, and PUBLISHED RESULTS, which are never used
as inputs and only serve the ✅/❌ checks of our own results.
"""
import itertools

import pandas as pd

CITATION = "[MMV16] Marecek, Mevissen, Villumsen, arXiv:1603.04375, 2016"
NAME = "Garver6y"

# =====================================================================================================================
# 1. INPUT DATA
# =====================================================================================================================

BASE_MVA = 100.0          # p. 6, Table II: MATPOWER format, per-unit values on a 100 MVA base (see paper1 for MVA vs MW)
V_NOM_KV = 230.0          # p. 6, Table II: baseKV = 230

# p. 6, Table II, "Buses" and "Generators" rows, given in the MATPOWER case format. Column meanings:
#   type       MATPOWER bus type, the same three kinds as in Garver's Table VI (see paper1):
#              1 = PQ load bus (P and Q given), 2 = PV generator bus (P and |V| given), 3 = reference / slack bus
#              (|V| and angle given). Bus 1 is the reference here, buses 3 and 6 are PV, buses 2, 4, 5 are PQ.
#              It matters only for the AC load flow; the optimisation models use it just to fix the reference angle.
#   load_mw    = Pd, active demand in MW;  load_mvar = Qd, reactive demand in MVAr (Qd = 0.2 Pd at every bus).
#   gen_max_mw = Pmax of the generator at the bus (Pmin = 0).
#   q_max, q_min = Qmax, Qmin of that generator, in MVAr: the reactive-power range it can produce or absorb. Used only by
#              the AC models (an AC load flow solves for the generator's Q; an AC-OPF must keep it inside this range).
#   v_min, v_max = Vmin, Vmax, the voltage limits used by the AC models.
#   Not copied: Gs, Bs (shunts, all zero), Vm, Va (starting values for a power flow), Vg (generator set point, 1.00),
#   area and zone (bookkeeping). The paper says columns not listed are at MATPOWER defaults.
# Column names are the same as in the earlier tutorial notebook in archive/'s GARVER6Y table.
#
# gen_cost ($/MWh) is a NOTEBOOK CHOICE. The paper uses generator marginal costs (p. 1: "c denotes the vector of generator
# marginal costs, which are assumed to be known ans [sic] constant") but never prints them. Its published DC results pin down:
#   - 160 c1 + 600 c6 = 1360   (p. 5: operating cost of configuration 011, bus 1 at 160 MW and bus 6 at 600 MW),
#   - c3 - c6 = 2               (p. 5: operating cost 1840 of 001/100, where bus 3 runs 240 MW and bus 6 360 MW),
#   - the order c1 < c6 < c3    (otherwise those dispatches would not be the cheapest).
# Every triple obeying these reproduces all of Table III (DC); (1, 4, 2) is the simplest integer one. The check is in
# the earlier tutorial notebook in archive/ and is repeated in the DC-OPF part of the unified notebook.
BUSES = pd.DataFrame({
    "type":       [3, 1, 2, 1, 1, 2],
    "load_mw":    [80, 240, 40, 160, 240, 0],
    "load_mvar":  [16, 48, 8, 32, 48, 0],
    "gen_max_mw": [160, 0, 370, 0, 0, 610],
    "gen_cost":   [1, 0, 4, 0, 0, 2],              # $/MWh, notebook choice (see above)
    "q_max":      [48.25, 0, 101.25, 0, 0, 183.0], # MVAr
    "q_min":      [-10, 0, -10, 0, 0, -10],        # MVAr
    "v_min":      [0.95] * 6,
    "v_max":      [1.05] * 6,
}, index=pd.Index([1, 2, 3, 4, 5, 6], name="bus"))

# p. 6, Table II (branch rows): r, x per unit on 100 MVA; cap_mw = rateA (an MVA rating). The existing 1-5 and
# 3-5 are the paper's double circuits already merged into one line each.
# p. 5: investment costs 100, 80 and 50 $/h for the candidates 2-6, 3-6 and 4-6, amortised at "an interest rate of 3 %".
CORRIDORS = pd.DataFrame([
    (1, 2, 0.040, 0.40, 180, 1, 0), (1, 4, 0.060, 0.60, 150, 1, 0), (1, 5, 0.010, 0.10, 360, 1, 0),
    (2, 3, 0.020, 0.20, 180, 1, 0), (2, 4, 0.040, 0.40, 180, 1, 0), (3, 5, 0.010, 0.10, 360, 1, 0),
    (2, 6, 0.015, 0.15, 360, 0, 100), (3, 6, 0.024, 0.24, 360, 0, 80), (4, 6, 0.008, 0.08, 360, 0, 50),
], columns=["from", "to", "r", "x", "cap_mw", "n_existing", "cost"])
CORRIDORS.index = pd.Index([f"{a}-{b}" for a, b in zip(CORRIDORS["from"], CORRIDORS["to"])], name="corridor")
CORRIDORS["max_new"] = (CORRIDORS["n_existing"] == 0).astype(int)   # each candidate is built once or not at all

CANDIDATES = ["2-6", "3-6", "4-6"]                                   # digit order of the configuration labels
CONFIGS = ["".join(bits) for bits in itertools.product("01", repeat=3)]   # "000" ... "111"


def plan(config: str) -> dict:
    """'101' -> {'2-6': 1, '3-6': 0, '4-6': 1} (new lines per candidate corridor)."""
    return {corridor: int(bit) for corridor, bit in zip(CANDIDATES, config)}


def investment(config: str) -> float:
    """Investment cost of a configuration in $/h."""
    return float(sum(CORRIDORS.loc[k, "cost"] * n for k, n in plan(config).items()))


# =====================================================================================================================
# 2. PUBLISHED RESULTS (only for checking our own results against the paper)
# =====================================================================================================================

# p. 6, Table III: total cost in $/h (operating + investment) of every configuration under each model;
# None = infeasible. DC = linear model, PWL1/PWL2 = piecewise-linear AC, IPM = interior point, SDP = semidefinite relaxation.
TABLE_III = pd.DataFrame({
    "DC":   [None, 1890, None, 1490, 1940, 1510, 1592, 1590],
    "PWL1": [None, None, None, None, None, 1936, None, 1949],
    "PWL2": [None, None, None, None, None, 1868, None, 1770],
    "IPM":  [None, None, None, None, None, 1887, None, 1818],
    "SDP":  [None, None, None, None, None, 1887, None, 1818],
}, index=pd.Index(CONFIGS, name="config"), dtype="float")

# p. 5, Section VI.B: DC operating costs quoted in the text, without the investment:
# "001 feasible with cost 1840, 100 feasible with cost 1840, 110 feasible with cost 1412, and 011 feasible with cost 1360".
TEXT_DC_OPERATING = {"001": 1840, "100": 1840, "110": 1412, "011": 1360}

# p. 7, Table IV: the two AC-feasible configurations. VM = voltage magnitude (pu), VA = angle (degrees);
# the SDP columns are the certified global optimum of the AC problem, the DC columns the DC solution.
TABLE_IV = {
    "101": {"ops": 1736.84, "VM": [0.98, 0.95, 1.01, 0.98, 0.95, 1.05], 
            "VA": [0.00, 1.21, 0.80, 9.76, -6.74, 19.51],
            "DC_VA": [0.00, 6.75, -5.79, 21.00, -9.77, 33.98]},
    "111": {"ops": 1587.86, "VM": [0.98, 0.96, 1.01, 0.99, 0.95, 1.05], 
            "VA": [0.00, 0.07, 2.24, 7.23, -6.00, 16.39],
            "DC_VA": [0.00, 1.72, 0.26, 10.38, -6.74, 20.83]},
}
