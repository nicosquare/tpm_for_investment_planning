"""G1-AC calibration check: AC vs DC failure-day rate of 8 plans on 200 random reference days (load seed 0).
Writes data/case_b/ac/calibration.csv (one row per plan and day). Design choice: the capacitor size of the AC model."""
import logging, warnings
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np, pandas as pd

PLANS = ["02100", "11100", "20100", "12100", "21100", "30100", "32111", "01100"]  # digits: 4-6, 2-6, 3-5, 2-5, 5-6


def day_job(args):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, garver, model
    code, position = args
    plan = dict(zip(garver.CANDIDATES, map(int, code)))
    dates, cf, loads = model.day_hours(0, position // 500)
    k = position % 500
    shed, failed = 0.0, 0
    for h in range(24):
        s = acopf.shed_mw(plan, {b: loads[b][k, h] for b in loads}, garver.WIND_MW6 * cf[k, h])
        failed += s is None
        shed += s or 0.0
    demand = sum(loads[b][k].sum() for b in loads)
    return dict(plan=code, date=dates[k], ac_ratio=shed / demand, nonconverged_hours=failed)


if __name__ == "__main__":
    from tpm_for_investment_planning.case_b import garver
    positions = np.sort(np.random.default_rng(0).choice(6938, 200, replace=False))
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(day_job, [(p, d) for p in PLANS for d in positions], chunksize=4))
    ac = pd.DataFrame(rows)
    configs = garver.configurations()
    dc = []
    for code in PLANS:
        k = configs.index(dict(zip(garver.CANDIDATES, map(int, code))))
        frames = [pd.read_parquet(f) for f in sorted(__import__("glob").glob(f"data/case_b/reference/seed-0/chunk-*/config-{k:03d}.parquet"))]
        dc.append(pd.concat(frames)[["date", "shed_ratio"]].assign(plan=code))
    ac.merge(pd.concat(dc).rename(columns={"shed_ratio": "dc_ratio"}), on=["plan", "date"]).to_csv("data/case_b/ac/calibration.csv", index=False)
    print("done")
