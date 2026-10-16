"""Bus-level demand from real weather days: buildings (residential/commercial + heating) plus industry.

Each bus aggregates many consumers, so per-consumer hourly noise averages out; buses differ
through their residential/commercial mix and an independent daily level factor. Heating is
proportional to heating degree-hours below 15 C and is HEATING_SHARE of building energy;
industry is a flat INDUSTRY_SHARE of each bus's total energy. Each bus is scaled so the
DESIGN_PERCENTILE of its daily peaks equals Romero's nominal load, so the coldest days exceed it.
"""

import numpy as np
import pandas as pd

from ..case_a.inputs import AVERAGE_HOME
from . import garver

HEATING_BASE_C = 15.0
HEATING_SHARE = 0.35  # of building energy; stylised high-electrification future (plan, 16 Oct)
INDUSTRY_SHARE = 0.40  # of total energy, flat; roughly Germany's industrial share
DESIGN_PERCENTILE = 99.0  # calibration knob
DAILY_FACTOR_SD = 0.03
COMMERCIAL_SHARE = {1: 0.5, 2: 0.7, 3: 0.0, 4: 0.5, 5: 0.3}
SEED = 0
HOURS = np.arange(24)


def residential_shape() -> np.ndarray:
    """Case A's average-home daily shape without its cooling and noise terms, mean 1."""
    h, p = HOURS, AVERAGE_HOME
    shape = p["base"] + p["morning"] * np.exp(-0.5 * ((h - 8) / 2) ** 2) + p["evening"] * np.exp(-0.5 * ((h - 19) / 3) ** 2)
    night = (h < 5) | (h > 22)
    shape = np.where(night, shape * 0.6 + p["night"], shape)
    return shape / shape.mean()


def commercial_shape(weekday: np.ndarray) -> np.ndarray:
    """(days x 24) daytime plateau 08-18 on weekdays, half-height at weekends; weekday mean 1."""
    open_hours = ((HOURS >= 8) & (HOURS < 18)).astype(float)
    weekday_shape = 0.4 + 0.6 * open_hours
    weekday_shape /= weekday_shape.mean()
    return np.where(weekday[:, None], weekday_shape, 0.5 * weekday_shape)


def bus_loads(temperature: pd.DataFrame, seed: int = SEED) -> dict[int, pd.DataFrame]:
    """Bus -> (days x 24) load in MW for the given (days x 24) temperature frame."""
    rng = np.random.default_rng(seed)
    weekday = np.asarray(temperature.index.dayofweek < 5)
    degree_hours = np.clip(HEATING_BASE_C - temperature.to_numpy(), 0.0, None)
    residential, commercial = residential_shape()[None, :], commercial_shape(weekday)
    loads = {}
    for bus, share in COMMERCIAL_SHARE.items():
        base = (1 - share) * residential + share * commercial
        base = np.broadcast_to(base, degree_hours.shape)
        heating = degree_hours * HEATING_SHARE / (1 - HEATING_SHARE) * base.sum() / degree_hours.sum()
        buildings = base + heating
        industry = INDUSTRY_SHARE / (1 - INDUSTRY_SHARE) * buildings.mean()
        load = (buildings + industry) * rng.normal(1.0, DAILY_FACTOR_SD, size=(len(temperature), 1))
        design_peak = np.percentile(load.max(axis=1), DESIGN_PERCENTILE)
        loads[bus] = pd.DataFrame(load * garver.LOAD_MW[bus] / design_peak, index=temperature.index)
    return loads
