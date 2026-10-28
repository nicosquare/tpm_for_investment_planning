"""Probe: SAA size and solve time vs K (random days and load draw, eps = 0.05, 600 s limit, 9 threads)."""
import json, sys
import numpy as np
from tpm_for_investment_planning.case_b import demand, garver, inputs, saa, wind

weather = inputs.weather_days()
for K in [int(k) for k in sys.argv[1].split(",")]:
    pick = np.sort(np.random.default_rng(K).choice(len(weather["wind"]), K, replace=False))
    loads = demand.bus_loads(weather["temperature"].iloc[pick], seed=K)
    r = saa.solve({b: f.to_numpy() for b, f in loads.items()}, wind.capacity_factor(weather["wind"].iloc[pick].to_numpy()), 0.05, time_limit=600, threads=9)
    print(json.dumps({k: r.get(k) for k in ("days", "status", "cost", "gap", "failures", "build_seconds", "solve_seconds", "size", "plan")}), flush=True)
