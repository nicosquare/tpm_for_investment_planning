"""Case B simulation campaigns: every configuration on every (weather day, load draw).

A job is one (load seed, chunk of weather days, configuration) and writes
OUTPUT/seed-S/chunk-CCC/config-KKK.parquet with each day's shed-energy ratio.
Loads depend only on (seed, chunk), so all configurations see the same days and
loads (common random days). Existing job files are skipped, so a campaign can be
stopped and relaunched.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..case_a.evaluate import wilson
from . import demand, garver, inputs, wind


@lru_cache(maxsize=1)
def _weather():
    return inputs.weather_days()


def job_path(output_dir, seed: int, chunk: int, config_index: int) -> Path:
    return Path(output_dir) / f"seed-{seed}" / f"chunk-{chunk:03d}" / f"config-{config_index:03d}.parquet"


def _simulate(output_dir: str, seed: int, chunk: int, chunk_days: int, config_index: int, firm_mw6: float) -> str:
    weather = _weather()
    days = slice(chunk * chunk_days, (chunk + 1) * chunk_days)
    temperature = weather["temperature"].iloc[days]
    loads = demand.bus_loads(temperature, seed=seed * 10_000 + chunk)
    config = garver.configurations()[config_index]
    ratio = garver.simulate_days(
        config, loads, wind.capacity_factor(weather["wind"].iloc[days].to_numpy()), firm_mw6, garver.WIND_MW6
    )
    path = job_path(output_dir, seed, chunk, config_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"date": temperature.index, "shed_ratio": ratio, "seed": seed, "config_index": config_index,
                          "firm_mw6": firm_mw6, **config})
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.rename(path)  # atomic: a job file exists only when complete
    return str(path)


def run_study(output_dir, load_seeds, *, chunk_days: int = 500, workers: int = 10, firm_mw6: float = garver.FIRM_MW6) -> None:
    chunks = -(-len(_weather()["wind"]) // chunk_days)
    jobs = [
        (str(output_dir), seed, chunk, chunk_days, k, firm_mw6)
        for seed in load_seeds
        for chunk in range(chunks)
        for k in range(len(garver.configurations()))
        if not job_path(output_dir, seed, chunk, k).exists()
    ]
    print(f"{len(jobs)} jobs to run", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for count, done in enumerate(as_completed([pool.submit(_simulate, *job) for job in jobs]), 1):
            done.result()
            if count % 96 == 0 or count == len(jobs):
                print(f"{count}/{len(jobs)} jobs done", flush=True)


def summarize(output_dirs, output_csv, epsilons=(0.05, 0.01, 0.005)) -> pd.DataFrame:
    """Per configuration: days, P(failure day) with a Wilson 95% interval, cost; prints the eps optima."""
    rows = pd.concat(pd.read_parquet(path) for d in output_dirs for path in Path(d).glob("seed-*/chunk-*/config-*.parquet"))
    if "firm_mw6" in rows:  # never pool campaigns run with different bus-6 firm capacity
        assert rows.firm_mw6.nunique() == 1, f"mixed firm_mw6 values: {sorted(rows.firm_mw6.unique())}"
    rows["failure"] = rows.shed_ratio > garver.TAU
    corridors = list(garver.CANDIDATES)
    g = rows.groupby(["config_index", *corridors]).failure.agg(n="size", k="sum").reset_index()
    g["p"] = g.k / g.n
    g[["lo", "hi"]] = [wilson(int(k), int(n)) for k, n in zip(g.k, g.n)]
    g["cost"] = [garver.investment_cost(dict(zip(corridors, r))) for r in g[corridors].to_numpy()]
    g.sort_values("cost").to_csv(output_csv, index=False)
    for eps in epsilons:
        ambiguous = g[(g.lo <= eps) & (g.hi >= eps)]
        best = g[g.p <= eps].sort_values("cost").head(1)
        print(f"eps={eps}: ambiguous={len(ambiguous)}, cheapest={best[[*corridors, 'cost', 'p', 'lo', 'hi']].to_dict('records')}")
    return g
