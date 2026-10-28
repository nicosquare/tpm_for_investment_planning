"""Probe step 3: P(shed ratio > tau | y) on all 96 configurations for a few bus-6 firm/wind splits."""

import logging
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

OUT = sys.argv[1]
DAYS = 500
SPLITS = [(300, 400), (200, 600), (400, 300)]  # (firm MW, wind MW) at bus 6
TAUS = [0.0, 0.001, 0.01]


def init():
    global LOADS, CF
    warnings.filterwarnings("ignore")
    for name in ("pypsa", "linopy"):
        logging.getLogger(name).setLevel(logging.ERROR)
    from tpm_for_investment_planning.case_b import demand, inputs, wind

    days = inputs.weather_days()
    pick = np.sort(np.random.default_rng(0).choice(len(days["wind"]), DAYS, replace=False))
    LOADS = {b: frame.iloc[pick] for b, frame in demand.bus_loads(days["temperature"]).items()}
    CF = wind.capacity_factor(days["wind"].to_numpy()[pick])


def run(job):
    from tpm_for_investment_planning.case_b import garver

    (firm, wind_mw), config = job
    ratio = garver.simulate_days(config, LOADS, CF, firm_mw6=firm, wind_mw=wind_mw)
    row = {"firm": firm, "wind": wind_mw, **config, "cost": garver.investment_cost(config)}
    row |= {f"p_tau_{tau}": float(np.mean(ratio > tau + 1e-9)) for tau in TAUS}
    return row


if __name__ == "__main__":
    from tpm_for_investment_planning.case_b import garver

    jobs = [(split, config) for split in SPLITS for config in garver.configurations()]
    t0 = time.time()
    with Pool(10, initializer=init) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(run, jobs), 1):
            rows.append(row)
            if i % 48 == 0:
                print(f"{i}/{len(jobs)} done, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).sort_values(["firm", "cost"]).to_csv(OUT, index=False)
    print("written", OUT, flush=True)
