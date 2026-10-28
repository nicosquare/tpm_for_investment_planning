"""G1-AC truth: each plan's AC failure-day rate on the first N days of a fixed nested order of the reference days
(load draw 0; numpy default_rng(0) permutation of the 6,938 days), N per plan from truth_days.csv. The table freezes
how the truth was built (22-24 Oct): 200 days for every plan; 1,000-2,000 for the plans some decision returned whose
interval still contained an eps of the sweep; all 6,938 days for 02100 and 30100, whose verdicts at eps 0.06 / 0.07 /
0.01 sat within the truth's noise. Nested, so a plan with more days extends the same order.

  truth.py SHARD N   evaluate the days each plan lacks -> data/case_b/ac/plans/<plan>.csv (AC and DC shed ratio per
                     day, unresolved hours); resumable per plan, written to a temporary file and renamed.
"""
import glob, multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, TABLE = Path("data/case_b/ac/plans"), Path(__file__).with_name("truth_days.csv")


def day(job):
    from tpm_for_investment_planning.case_b import acopf, garver
    code, position = job
    return acopf.garver_day(dict(zip(garver.CANDIDATES, map(int, code))), 0, position)


if __name__ == "__main__":
    from tpm_for_investment_planning.case_b import garver
    shard, shards = map(int, sys.argv[1:3])
    workers = int(os.environ.get("WORKERS", 10))
    table = pd.read_csv(TABLE, dtype={"plan": str})
    order = np.random.default_rng(0).permutation(6938)
    configs = garver.configurations()
    ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for code, days in table.itertuples(index=False):
            if table.plan.tolist().index(code) % shards != shard:
                continue
            path = ROOT / f"{code}.csv"
            old = pd.read_csv(path, dtype={"plan": str}) if path.exists() else None
            have = 0 if old is None else len(old)
            if have >= days:
                continue
            new = pd.DataFrame(pool.map(day, [(code, int(p)) for p in order[have:days]], chunksize=4))
            k = configs.index(dict(zip(garver.CANDIDATES, map(int, code))))
            dc = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"data/case_b/reference/seed-0/chunk-*/config-{k:03d}.parquet")))
            new = new.merge(dc[["date", "shed_ratio"]].rename(columns={"shed_ratio": "dc_ratio"}), on="date").assign(plan=code)
            both = new if old is None else pd.concat([old, new[old.columns]], ignore_index=True)
            assert len(both) == days and both.date.is_unique, code
            both.to_csv(path.with_suffix(".tmp"), index=False)
            os.replace(path.with_suffix(".tmp"), path)
            print(f"{code}: {days} days, AC fail {np.mean(both.ac_ratio > 0.01):.4f}", flush=True)
    print("done", flush=True)
