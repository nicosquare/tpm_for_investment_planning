"""Case B G2: Garver with a non-enumerable candidate set (notes/case_b_g2_design.md).

Plans can no longer all be simulated, so a training day is simulated on M plans drawn from a known sparse design q
(independent per corridor: 0 new circuits with probability 0.75, 1 / 2 / 3 with 0.25 / 3 each), and checkpoints are
chosen on a fixed panel of plans simulated on a validation pool. Pools are written per (load seed, chunk of weather
days) as POOL/seed-S/chunk-CCC.parquet, one row per (day, plan), with the plan's circuits and the day's shed ratio;
existing chunks are skipped. Weather days and load draws are G1's (model.day_hours); the dispatch is garver.shed_ratio.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import garver
from .model import _day_summaries, conditional_risk, day_hours, fit

Q_ZERO = 0.75  # P(no new circuit) per corridor; 1-3 new circuits share the rest equally


def sample_plans(candidates: dict[str, int], m: int, rng: np.random.Generator) -> list[dict[str, int]]:
    """M plans from the design q, independent per corridor."""
    corridors = list(candidates)
    levels = np.array([np.arange(candidates[c] + 1) for c in corridors])
    p = np.r_[Q_ZERO, np.full(levels.shape[1] - 1, (1 - Q_ZERO) / (levels.shape[1] - 1))]
    draws = rng.choice(levels.shape[1], size=(m, len(corridors)), p=p)
    return [dict(zip(corridors, map(int, row))) for row in draws]


def panel(candidates: dict[str, int], size: int = 200, seed: int = 0) -> list[dict[str, int]]:
    """The fixed validation panel: SIZE distinct plans from q."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < size:
        for plan in sample_plans(candidates, size, rng):
            if plan not in out and len(out) < size:
                out.append(plan)
    return out


def _chunk(pool: str, instance: str, seed: int, chunk: int, days: int, plans_per_day: int, fixed) -> str:
    path = Path(pool) / f"seed-{seed}" / f"chunk-{chunk:03d}.parquet"
    if path.exists():
        return str(path)
    candidates = garver.INSTANCES[instance]
    dates, cf, loads = day_hours(seed, chunk)
    rng = np.random.default_rng([seed, chunk])  # reproducible per chunk, whatever the worker order
    rows = []
    for k in range(min(days, len(dates))):
        plans = fixed if fixed is not None else sample_plans(candidates, plans_per_day, rng)
        day = {b: loads[b][k:k + 1] for b in loads}
        for plan in plans:
            ratio = garver.shed_ratio(plan, day, cf[k:k + 1], garver.FIRM_MW6, garver.WIND_MW6)[0]
            rows.append(dict(date=dates[k], seed=seed, chunk=chunk, shed_ratio=ratio, **plan))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(temporary, index=False)
    temporary.rename(path)  # a chunk file exists only when complete
    return str(path)


def run_pool(pool, instance: str, seed: int, days: int, *, plans_per_day: int = 32, fixed=None, workers: int = 10,
             chunk_days: int = 500) -> None:
    """Simulate the first DAYS weather days with load draw SEED: M sampled plans per day, or the FIXED plans on every day."""
    chunks = [(str(pool), instance, seed, c, min(chunk_days, days - c * chunk_days), plans_per_day, fixed)
              for c in range(-(-days // chunk_days))]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        for done in executor.map(_chunk, *zip(*chunks)):
            print(done, flush=True)
    (Path(pool) / "pool.json").write_text(json.dumps(dict(instance=instance, seed=seed, days=days, plans_per_day=plans_per_day,
                                                          q_zero=Q_ZERO, panel=fixed is not None), indent=1))


def load_pool(pool, uncertainty: str = "6h", chunk_days: int = 500) -> pd.DataFrame:
    """All (day, plan) rows of a pool with the failure label and the day's uncertainty columns u0, u1, ..."""
    frames = []
    for path in sorted(Path(pool).glob("seed-*/chunk-*.parquet")):
        frame = pd.read_parquet(path)
        seed, chunk = int(frame.seed.iloc[0]), int(frame.chunk.iloc[0])
        summaries = _day_summaries(seed, chunk, chunk_days, uncertainty).loc[frame.date]
        frames.append(frame.assign(day=list(zip(frame.seed, frame.date)), **{c: summaries[c].to_numpy() for c in summaries.columns}))
    rows = pd.concat(frames, ignore_index=True)
    rows["failure"] = (rows.shed_ratio > garver.TAU).astype(float)
    return rows


def training_days(rows: pd.DataFrame, days: int, trial: int) -> list:
    """As G1 (model.training_days): trial 0 the first days of the pool, trial t a seed-t draw."""
    unique = sorted(set(rows.day))
    assert days <= len(unique), f"pool has {len(unique)} days"
    if trial == 0:
        return unique[:days]
    return [unique[i] for i in sorted(np.random.default_rng(trial).choice(len(unique), days, replace=False))]


def fit_run(instance: str, train_pool, panel_pool, days: int, out, trial: int = 0, components: int = 128,
            uncertainty: str = "6h") -> dict:
    """Fit on DAYS days of a sampled training pool; checkpoint by risk error on the validation panel."""
    from .model import rows_tensor
    out, candidates = Path(out), garver.INSTANCES[instance]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = load_pool(train_pool, uncertainty)
    rows = rows_tensor(train, training_days(train, days, trial), candidates=candidates).to(device)
    val = load_pool(panel_pool, uncertainty)
    corridors = list(candidates)
    panel_risk = val.groupby(corridors).failure.mean()
    plans = [dict(zip(corridors, map(int, key))) for key in panel_risk.index]
    started = time.perf_counter()
    model, best, history = fit(rows, panel_risk.to_numpy(), components=components, uncertainty=uncertainty,
                               candidates=candidates, panel=plans)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**p, "panel_p": v, "tpm_p": r} for p, v, r in zip(plans, panel_risk, conditional_risk(model, plans, candidates))]
                 ).to_csv(out / "panel_risk.csv", index=False)
    torch.save(model.state_dict(), out / "model.pt")
    meta = dict(instance=instance, train_pool=str(train_pool), panel_pool=str(panel_pool), days=days, rows=len(rows),
                trial=trial, components=components, features="base", uncertainty=uncertainty, device=device,
                fit_seconds=time.perf_counter() - started, selected=best, history=history)
    (out / "fit.json").write_text(json.dumps(meta, indent=1))
    return meta


def code(plan: dict[str, int]) -> str:
    """Circuits added per corridor, in the instance's corridor order (e.g. "02100" at D = 5)."""
    return "".join(str(n) for n in plan.values())


def _truth_one(cache: str, plan: dict[str, int], seed: int, chunk_days: int = 500) -> str:
    path = Path(cache) / f"{code(plan)}-s{seed}.parquet"
    if not path.exists():
        frames, chunk = [], 0
        while True:
            dates, cf, loads = day_hours(seed, chunk, chunk_days)
            if len(dates) == 0:
                break
            frames.append(pd.DataFrame(dict(date=dates, seed=seed, shed_ratio=garver.shed_ratio(plan, loads, cf, garver.FIRM_MW6, garver.WIND_MW6))))
            if len(dates) < chunk_days:
                break
            chunk += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        pd.concat(frames, ignore_index=True).to_parquet(temporary, index=False)
        temporary.rename(path)
    return str(path)


def truth(cache, plans: list[dict[str, int]], epsilons=(0.01, 0.05, 0.10), *, workers: int = 10, seeds=(0, 1, 2)) -> pd.DataFrame:
    """True P(failure day) of the given plans on the reference: every weather day with load draw seeds[0] (the
    screen), plus the other draws for plans whose Wilson 95% interval still contains an eps. Cached per plan and draw."""
    from ..case_a.evaluate import wilson
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        list(executor.map(_truth_one, [str(cache)] * len(plans), plans, [seeds[0]] * len(plans)))

        def summary():
            rows = []
            for plan in plans:
                days = pd.concat(pd.read_parquet(f) for f in sorted(Path(cache).glob(f"{code(plan)}-s*.parquet")))
                k, n = int((days.shed_ratio > garver.TAU).sum()), len(days)
                lo, hi = wilson(k, n)
                rows.append(dict(plan=code(plan), cost=garver.investment_cost(plan), n=n, k=k, p=k / n, lo=lo, hi=hi))
            return pd.DataFrame(rows)

        first = summary()
        near = [p for p, r in zip(plans, first.itertuples()) if any(r.lo <= e <= r.hi for e in epsilons)]
        jobs = [(str(cache), p, s) for p in near for s in seeds[1:]]
        if jobs:
            list(executor.map(_truth_one, *zip(*jobs)))
    return summary() if jobs else first
