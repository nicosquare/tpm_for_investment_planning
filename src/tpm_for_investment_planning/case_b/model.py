"""Case B TPM: a categorical/Gaussian mixture over (circuit counts, failure day, daily wind, daily demand).

Same recipe as Case A (tpm_for_sp's fixed shallow mixture, joint MLE, checkpoint with the
lowest validation risk error); the loop is Case B's own (training loops stay project-side).
Rows: one per (pool day, plan) from `case-b study` job files. The two daily summaries are
recomputed exactly from the weather and the job's load draw (seed * 10,000 + chunk).
"""

from __future__ import annotations

import json
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tpm import CategoricalMixtureConfig, build_categorical_mixture, categorical_mixture_step, initialize_categorical_mixture

from ..case_a.model import TRAINING, cosine_learning_rate
from . import demand, garver, inputs, wind

CORRIDORS = tuple(garver.CANDIDATES)  # decision columns 0..4: circuits added per corridor
FAILURE = len(CORRIDORS)  # column 5
CARDINALITIES = tuple(m + 1 for m in garver.CANDIDATES.values()) + (2,)
FLOORS = (0.01, 100.0)  # about 1% of the daily mean wind CF (0-1) and daily system demand (MWh) ranges
# Optional derived decision column: circuits out of bus 6 (n_46 + n_26 + n_56), the main physical driver.
BUS6 = tuple(c for c in CORRIDORS if c.endswith("-6"))
BUS6_LEVELS = sum(garver.CANDIDATES[c] for c in BUS6) + 1
LOG_FLOOR = 1e-3  # risks below this count as equal in the log-scale selection metric
BOUNDARY = (0.005, 0.15)  # validation risk range kept by the boundary selection metric


@lru_cache(maxsize=1)
def _weather():
    return inputs.weather_days()


@lru_cache(maxsize=None)
def _day_summaries(seed: int, chunk: int, chunk_days: int) -> pd.DataFrame:
    """Daily mean wind CF and daily system demand (MWh) for one (load seed, chunk), as the study drew them."""
    weather = _weather()
    days = slice(chunk * chunk_days, (chunk + 1) * chunk_days)
    temperature = weather["temperature"].iloc[days]
    loads = demand.bus_loads(temperature, seed=seed * 10_000 + chunk)
    return pd.DataFrame({
        "wind_cf": wind.capacity_factor(weather["wind"].iloc[days].to_numpy()).mean(axis=1),
        "demand_mwh": sum(frame.to_numpy() for frame in loads.values()).sum(axis=1),
    }, index=temperature.index)


def load_pool(study_dir, chunk_days: int = 500) -> pd.DataFrame:
    """All (day, plan) rows of a pool with failure label and the day's summaries."""
    frames = []
    for path in sorted(Path(study_dir).glob("seed-*/chunk-*/config-*.parquet")):
        seed, chunk = int(path.parent.parent.name[5:]), int(path.parent.name[6:])
        frame = pd.read_parquet(path)
        summaries = _day_summaries(seed, chunk, chunk_days)
        frames.append(frame.assign(day=list(zip([seed] * len(frame), frame.date)),
                                   wind_cf=summaries.wind_cf.loc[frame.date].to_numpy(),
                                   demand_mwh=summaries.demand_mwh.loc[frame.date].to_numpy()))
    pool = pd.concat(frames, ignore_index=True)
    pool["failure"] = (pool.shed_ratio > garver.TAU).astype(float)
    return pool


def training_days(pool: pd.DataFrame, days: int, trial: int) -> list:
    """Days a (days, trial) run uses: trial 0 the first days, trial t a seed-t draw. Shared with SAA."""
    unique = sorted(set(pool.day))
    assert days <= len(unique), f"pool has {len(unique)} days"
    if trial == 0:
        return unique[:days]
    pick = np.random.default_rng(trial).choice(len(unique), days, replace=False)
    return [unique[i] for i in sorted(pick)]


def rows_tensor(pool: pd.DataFrame, days=None, features: str = "base") -> torch.Tensor:
    """[corridor counts, failure, (circuits out of bus 6,) wind CF, demand]."""
    if days is not None:
        pool = pool[pool.day.isin(set(days))]
    derived = [pool[list(BUS6)].sum(axis=1).rename("bus6")] if features == "bus6" else []
    frame = pd.concat([pool[[*CORRIDORS, "failure"]], *derived, pool[["wind_cf", "demand_mwh"]]], axis=1)
    return torch.tensor(frame.to_numpy(dtype=np.float64))


def empirical_risk(pool: pd.DataFrame) -> np.ndarray:
    """Failure frequency per plan, in garver.configurations() order."""
    by_plan = pool.groupby("config_index").failure.mean()
    return by_plan.reindex(range(len(garver.configurations()))).to_numpy()


def model_config(components: int, features: str = "base") -> CategoricalMixtureConfig:
    categorical = CARDINALITIES + ((BUS6_LEVELS,) if features == "bus6" else ())
    first_gaussian = len(categorical)
    return CategoricalMixtureConfig(components, tuple(range(first_gaussian)), categorical,
                                    (first_gaussian, first_gaussian + 1), FLOORS)


def conditional_risk(model) -> np.ndarray:
    """P(failure | plan) for every plan, with the fitted denominator."""
    device = next(model.parameters()).device
    plans = torch.tensor([[c[k] for k in CORRIDORS] for c in garver.configurations()], dtype=torch.float64, device=device)
    panel = torch.zeros((len(plans), model.config.feature_count), dtype=torch.float64, device=device)
    panel[:, :FAILURE] = plans
    decisions = tuple(range(FAILURE))
    if len(model.config.categorical_indices) > FAILURE + 1:  # derived bus-6 column, set consistently
        panel[:, FAILURE + 1] = plans[:, [CORRIDORS.index(c) for c in BUS6]].sum(dim=1)
        decisions = (*decisions, FAILURE + 1)
    with torch.no_grad():
        denominator = model.log_prob(panel, observed=decisions)
        panel[:, FAILURE] = 1.0
        risk = (model.log_prob(panel, observed=(*decisions, FAILURE)) - denominator).exp()
    return risk.cpu().numpy()


def selection_error(risk: np.ndarray, validation_risk: np.ndarray, metric: str) -> float:
    """mae: mean |error| over all plans; log: mean |log error| with LOG_FLOOR; boundary: mae over plans near eps."""
    if metric == "log":
        return float(np.abs(np.log(np.maximum(risk, LOG_FLOOR)) - np.log(np.maximum(validation_risk, LOG_FLOOR))).mean())
    keep = (validation_risk >= BOUNDARY[0]) & (validation_risk <= BOUNDARY[1]) if metric == "boundary" else slice(None)
    return float(np.abs(risk - validation_risk)[keep].mean())


def fit(rows: torch.Tensor, validation_risk: np.ndarray, *, components: int, policy=TRAINING,
        features: str = "base", selection: str = "mae"):
    """Joint-MLE fit; keeps the checkpoint with the lowest validation selection error (earliest on ties)."""
    torch.manual_seed(policy["seed"])
    model = build_categorical_mixture(model_config(components, features), device=rows.device)
    initialize_categorical_mixture(model, rows, seed=policy["seed"], iterations=policy["lloyd_iterations"],
                                   pseudocount=policy["pseudocount"])
    optimizer = torch.optim.Adam(model.parameters(), lr=policy["learning_rate"], betas=policy["betas"],
                                 eps=policy["adam_epsilon"])
    generator = torch.Generator(device=rows.device).manual_seed(policy["seed"])
    history, best, best_state = [], None, None

    def validate(update):
        nonlocal best, best_state
        error = selection_error(conditional_risk(model), validation_risk, selection)
        history.append(dict(update=update, validation_error=error))
        if best is None or error < best["validation_error"]:
            best = history[-1]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    validate(0)
    permutation, position = torch.randperm(len(rows), generator=generator, device=rows.device), 0
    for update in range(1, policy["updates"] + 1):
        if position >= len(rows):
            permutation, position = torch.randperm(len(rows), generator=generator, device=rows.device), 0
        batch = rows.index_select(0, permutation[position : position + policy["batch_size"]])
        position += policy["batch_size"]
        optimizer.param_groups[0]["lr"] = cosine_learning_rate(update, policy)
        model.train()
        categorical_mixture_step(model, optimizer, batch, microbatch=policy["microbatch"],
                                 gradient_clip_norm=policy["gradient_clip_norm"])
        if update % policy["validation_interval"] == 0 or update == policy["updates"]:
            model.eval()
            validate(update)
    model.load_state_dict(best_state)
    return model, best, history


def fit_run(train_dir, val_dir, days: int, out, trial: int = 0, components: int = 128,
            features: str = "base", selection: str = "mae") -> dict:
    """Fit on DAYS days of a training pool; writes risk.csv, fit.json and model.pt into OUT."""
    out = Path(out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = load_pool(train_dir)
    rows = rows_tensor(train, training_days(train, days, trial), features).to(device)
    started = time.perf_counter()
    model, best, history = fit(rows, empirical_risk(load_pool(val_dir)), components=components,
                               features=features, selection=selection)
    seconds = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    configs = garver.configurations()
    pd.DataFrame([{**c, "config_index": k, "tpm_p": p} for k, (c, p) in enumerate(zip(configs, conditional_risk(model)))]
                 ).to_csv(out / "risk.csv", index=False)
    torch.save(model.state_dict(), out / "model.pt")
    meta = dict(train_dir=str(train_dir), val_dir=str(val_dir), days=days, rows=len(rows), trial=trial,
                components=components, features=features, selection=selection, device=device,
                fit_seconds=seconds, selected=best, history=history)
    (out / "fit.json").write_text(json.dumps(meta, indent=1))
    return meta
