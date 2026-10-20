"""Garver6: the six-bus example of paper 1.

[G70] L. L. Garver, "Transmission Network Estimation Using Linear Programming",
      IEEE Transactions on Power Apparatus and Systems, vol. PAS-89, no. 7, pp. 1688-1697, 1970.
      Page numbers below are journal pages (PDF page 1 = p. 1688).  File: papers/Transmission_Network_Estimation_Using_Linear_Programming.pdf

Every table here is copied from the paper. The few values that are NOT in the paper are marked "notebook choice".
The file has two sections: INPUT DATA, which the models are built from, and PUBLISHED RESULTS, which are never used
as inputs and only serve the ✅/❌ checks of our own results.
"""
import numpy as np
import pandas as pd

CITATION = "[G70] Garver, IEEE Trans. PAS 89(7), pp. 1688-1697, 1970"
NAME = "Garver6"

# =====================================================================================================================
# 1. INPUT DATA
# =====================================================================================================================

# p. 1689: the per-unit r and x are on a 100 MVA base. A power base is stated in MVA (apparent power) because the same
# base serves MW, MVAr and ratings; in the DC parts only MW appear, and the base enters only through
# flow [MW] = (BASE_MVA / x) * (angle_i - angle_j).
BASE_MVA = 100.0

# p. 1689, Table II: load and the generation schedule used in the example; p. 1689, Fig. 2: unit sizes per bus
# (bus 1: 150 MW; bus 3: 360 MW; bus 6: three units of 120, 240 and 240 MW = 600 MW).
BUSES = pd.DataFrame({
    "load_mw":      [80, 240, 40, 160, 240, 0],
    "gen_fixed_mw": [50, 0, 165, 0, 0, 545],      # Table II schedule
    "gen_max_mw":   [150, 0, 360, 0, 0, 600],     # Fig. 2 unit sizes
    "gen_cost":     [0, 0, 0, 0, 0, 0],           # Garver counts investment only (circuit-miles)
}, index=pd.Index([1, 2, 3, 4, 5, 6], name="bus"))

# p. 1690, Table III (existing circuits) merged with p. 1691, Table IV (data for a new circuit on all 15 corridors).
# miles = length of the corridor = cost ("guide number") of one new circuit. cap_mw = rating of one circuit.
# r and x are per unit on 100 MVA for ONE circuit; n parallel circuits act as one line with r/n, x/n, n * cap_mw.
# Origin of r and x: p. 1689, "The per-unit R and X values are from [3, p. 220]" (Stevenson's textbook). They are plain
# line constants times length: x = 0.01 pu per mile, r = 0.0025 pu per mile (R/X = 0.25); Table IV rounds r to 2 decimals.
CORRIDORS = pd.DataFrame([
    (1, 2, 40, 0.10, 0.40, 100, 1), (1, 3, 38, 0.09, 0.38, 100, 0), (1, 4, 60, 0.15, 0.60, 80, 1),
    (1, 5, 20, 0.05, 0.20, 100, 1), (1, 6, 68, 0.17, 0.68, 70, 0), (2, 3, 20, 0.05, 0.20, 100, 1),
    (2, 4, 40, 0.10, 0.40, 100, 1), (2, 5, 31, 0.08, 0.31, 100, 0), (2, 6, 30, 0.08, 0.30, 100, 0),
    (3, 4, 59, 0.15, 0.59, 82, 0), (3, 5, 20, 0.05, 0.20, 100, 1), (3, 6, 48, 0.12, 0.48, 100, 0),
    (4, 5, 63, 0.16, 0.63, 75, 0), (4, 6, 30, 0.08, 0.30, 100, 0), (5, 6, 61, 0.15, 0.61, 78, 0),
], columns=["from", "to", "miles", "r", "x", "cap_mw", "n_existing"])
CORRIDORS.index = pd.Index([f"{a}-{b}" for a, b in zip(CORRIDORS["from"], CORRIDORS["to"])], name="corridor")
CORRIDORS["cost"] = CORRIDORS["miles"]        # investment cost of one new circuit, in circuit-miles

# Upper bound on new circuits per corridor: a NOTEBOOK CHOICE, because the paper sets none (p. 1690: "any number of
# these new circuits may be added") but a MILP needs a fixed number of build decisions. Data-driven: no corridor ever
# has to carry more than the whole system load, so ceil(total load / rating of one circuit) circuits are always enough,
# minus the circuits that already exist. The bound is never reached by an optimal plan, so it does not change the answer.
TOTAL_LOAD_MW = int(BUSES["load_mw"].sum())   # 760 MW
CORRIDORS["max_new"] = np.ceil(TOTAL_LOAD_MW / CORRIDORS["cap_mw"]).astype(int) - CORRIDORS["n_existing"]

# Inputs of Garver's own AC load-flow check of his final plan (used by the AC power-flow part).
# p. 1692: for the test Garver raised the generation at buses 1 and 3 "in anticipation of the power losses in the network":
# "At bus 1 the generation became 51 MW resulting in a net real power schedule of P = 51 - 80 = -29 MW"; bus 3 likewise.
AC_TEST_GENERATION_MW = {1: 51.0, 3: 168.3}   # bus 6 is the swing bus and supplies the rest, losses included

# p. 1694, Table VI: bus specification (p_net = generation - load; bus 6 is the swing bus, buses 1 and 3 hold their
# voltage, the others are load buses with Q = 0 at buses 2 and 5 ("load vars supplied locally") and 40 MVAr at bus 4).
# A load flow specifies two of P, Q, |V|, angle at each bus and solves for the other two; None marks the solved ones.
AC_TEST_BUSES = pd.DataFrame({
    "type":        ["PV", "PQ", "PV", "PQ", "PQ", "slack"],
    "p_net_mw":    [-29.0, -240.0, 128.3, -160.0, -240.0, None],   # None: supplied by the slack bus
    "q_net_mvar":  [None, 0.0, None, -40.0, 0.0, None],            # None: free at PV and slack buses
    "v_pu":        [1.02, None, 1.04, None, None, 1.04],           # None: solved for
}, index=pd.Index([1, 2, 3, 4, 5, 6], name="bus"))

# p. 1694, Table VII: the lines of the final network for that test (parallel circuits merged: 2-6 has 4,
# 4-6 has 2, 3-5 has 2, so their r and x are one quarter / one half of a single circuit).
AC_TEST_LINES = pd.DataFrame([
    ("1-2", 1, 2, 0.10, 0.40), 
    ("1-4", 1, 4, 0.15, 0.60), 
    ("1-5", 1, 5, 0.05, 0.20), 
    ("2-3", 2, 3, 0.05, 0.20),
    ("2-4", 2, 4, 0.10, 0.40), 
    ("2-6", 2, 6, 0.01875, 0.075), 
    ("3-5", 3, 5, 0.025, 0.10), 
    ("4-6", 4, 6, 0.0375, 0.15),
], columns=["line", "from", "to", "r", "x"]).set_index("line")

# =====================================================================================================================
# 2. PUBLISHED RESULTS (only for checking our own results against the paper)
# =====================================================================================================================

# pp. 1692-1693, Figs. 5-9 ("Circuit Selection"): the plan Garver's method arrives at, 200 circuit-miles in total.
GARVER_PLAN = {"2-6": 4, "4-6": 2, "3-5": 1}  # new circuits per corridor
GARVER_PLAN_COST = 200                        # circuit-miles

# p. 1694, Fig. 10: what Garver's AC load flow found at the weakest bus of that plan.
FIG_10_BUS_4 = {"v_pu": 0.90, "angle_deg": -17.3}
