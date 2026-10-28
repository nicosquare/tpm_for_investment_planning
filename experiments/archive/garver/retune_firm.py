"""Probe: P(failure day) of the decisive plans on all weather days (load seed 0) for several bus-6 firm capacities."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from tpm_for_investment_planning.case_b import demand, garver, inputs, wind

CHUNK = 500

def run(args):
    firm, k, chunk = args
    w = inputs.weather_days(); days = slice(chunk * CHUNK, (chunk + 1) * CHUNK)
    loads = demand.bus_loads(w["temperature"].iloc[days], seed=chunk)  # load seed 0 layout of the reference
    ratio = garver.simulate_days(garver.configurations()[k], loads, wind.capacity_factor(w["wind"].iloc[days].to_numpy()), firm, garver.WIND_MW6)
    return firm, k, int((ratio > garver.TAU).sum()), len(ratio)

if __name__ == "__main__":
    plans = [int(x) for x in sys.argv[1].split(",")]; firms = [float(x) for x in sys.argv[2].split(",")]
    chunks = -(-len(inputs.weather_days()["wind"]) // CHUNK)
    with ProcessPoolExecutor(10) as pool:
        rows = pd.DataFrame(list(pool.map(run, [(f, k, c) for f in firms for k in plans for c in range(chunks)])), columns=["firm", "k", "fail", "n"])
    t = rows.groupby(["firm", "k"]).sum().reset_index(); t["p"] = t.fail / t.n
    cfg = garver.configurations(); t["cost"] = [garver.investment_cost(cfg[k]) for k in t.k]; t["plan"] = [ "".join(str(v) for v in cfg[k].values()) for k in t.k]
    t.to_csv("data/case_b/probe/retune_firm.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.pivot_table(index=["cost", "plan"], columns="firm", values="p").round(4).to_string())
    for f in firms:
        s = t[t.firm == f]; print(f, {e: s[s.p <= e].cost.min() for e in (0.05, 0.01, 0.005)})
