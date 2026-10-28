"""Probe: P(failure day) for all 96 configurations on 500 random weather days with the real-load model."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from tpm_for_investment_planning.case_b import demand, garver, inputs, wind

FIRM, WIND, DAYS = 300.0, 400.0, 500

def run(config):
    w = inputs.weather_days(); idx = np.sort(np.random.default_rng(1).choice(len(w["wind"]), DAYS, replace=False))
    t = w["temperature"].iloc[idx]; loads = demand.bus_loads(t, seed=1)
    ratio = garver.simulate_days(config, loads, wind.capacity_factor(w["wind"].iloc[idx].to_numpy()), FIRM, WIND)
    return dict(config, cost=garver.investment_cost(config), p=float((ratio > garver.TAU).mean()), p_any=float((ratio > 0).mean()))

if __name__ == "__main__":
    with ProcessPoolExecutor(10) as pool:
        table = pd.DataFrame(list(pool.map(run, garver.configurations())))
    table.to_csv("data/case_b/probe/calibration_real_load.csv", index=False)
    print(table.sort_values(["cost", "p"]).groupby("cost").head(2).head(14).to_string(index=False))
    for eps in (0.05, 0.01, 0.005):
        f = table[table.p <= eps]; print(eps, "feasible", len(f), "cheapest", f.sort_values("cost").head(1)[["cost", "p"]].to_dict("records"))
    print("unavoidable floor (min p over plans):", table.p.min())
