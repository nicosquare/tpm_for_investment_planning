"""Bus-level demand from a load model fitted on real German TSO-zone load, sampled on any weather day.

Each load bus follows one German TSO zone (ENTSO-E actual load via Open Power System Data,
Jan 2015 - Sep 2020, in the same fixed-CET days as the weather). Per zone and hour, the
expected load is a least-squares response to the calendar (Saturday, Sunday or public holiday,
month) and to Husum heating and cooling degree-hours. Residual days (actual / expected, all
zones of one historical date together) are drawn from the same month, which keeps the real
cross-zone correlation and day-to-day variability, so loads can be generated for every weather
day 2005-2023. Future electric heating (degree-hours below 15 C) adds FUTURE_HEATING_SHARE of the
energy (high-electrification scenario). Each bus gets an independent DAILY_FACTOR_SD factor and
is scaled so its DESIGN_PERCENTILE daily peak equals Romero's nominal load.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from dateutil.easter import easter

from ..case_a import DATA_DIR
from . import garver, inputs

OPSD = DATA_DIR / "external" / "opsd" / "time_series_60min_singleindex.csv"  # OPSD time series 2020-10-06
ZONES = ("50hertz", "amprion", "tennet", "transnetbw")
BUS_ZONE = {1: "transnetbw", 2: "amprion", 3: "50hertz", 4: "tennet", 5: "amprion"}
HEATING_BASE_C = 15.0
COOLING_BASE_C = 22.0
FUTURE_HEATING_SHARE = 0.21  # of energy: the earlier 35% of building energy with buildings at 60%
DESIGN_PERCENTILE = 99.0  # calibration knob
DAILY_FACTOR_SD = 0.03
GLITCH_FLOOR = 0.4
GLITCH_FLOOR_DAY = 0.6
SEED = 0


def zone_history() -> dict[str, pd.DataFrame]:
    """Zone -> (date x 24 hours) actual load in MW, fixed-CET days with all 24 hours present."""
    columns = {f"DE_{zone}_load_actual_entsoe_transparency": zone for zone in ZONES}
    frame = pd.read_csv(OPSD, usecols=["utc_timestamp", *columns], parse_dates=["utc_timestamp"])
    time = frame.utc_timestamp.dt.tz_localize(None) + inputs.DAY_OFFSET
    frame = frame.rename(columns=columns).set_index(time)
    history = {zone: frame[zone].groupby([frame.index.normalize(), frame.index.hour]).first().unstack() for zone in ZONES}
    complete = np.logical_and.reduce([h.notna().all(axis=1) for h in history.values()])
    # Reporting glitches are dropped: hours collapsing below GLITCH_FLOOR of the day's median
    # (e.g. 50Hertz 21 Sep 2015) or whole days below GLITCH_FLOOR_DAY of the zone's median day of
    # that month (e.g. 50Hertz 18 Sep 2016). Real holidays stay above both (lowest about 0.65).
    def plausible(h):
        daily = h.mean(axis=1)
        monthly_median = daily.groupby(daily.index.month).transform("median")
        return (h.div(h.median(axis=1), axis=0).min(axis=1) >= GLITCH_FLOOR) & (daily >= GLITCH_FLOOR_DAY * monthly_median)

    keep = complete & np.logical_and.reduce([plausible(h) for h in history.values()])
    return {zone: h[keep] for zone, h in history.items()}


def _holidays(years) -> set[pd.Timestamp]:
    """German national public holidays."""
    days = set()
    for year in years:
        e = pd.Timestamp(easter(year))
        days |= {pd.Timestamp(year, 1, 1), pd.Timestamp(year, 5, 1), pd.Timestamp(year, 10, 3),
                 pd.Timestamp(year, 12, 25), pd.Timestamp(year, 12, 26)}
        days |= {e + pd.Timedelta(days=k) for k in (-2, 1, 39, 50)}  # Good Friday, Easter Monday, Ascension, Whit Monday
    return days


def _design(temperature: pd.DataFrame) -> np.ndarray:
    """(days x 24 x features): intercept, Saturday, Sunday/holiday, 11 month dummies, HDH, CDH."""
    dates = pd.DatetimeIndex(temperature.index)
    holiday = dates.isin(list(_holidays(range(dates.year.min(), dates.year.max() + 1))))
    calendar = np.column_stack([
        np.ones(len(dates)),
        (dates.dayofweek == 5) & ~holiday,
        (dates.dayofweek == 6) | holiday,
        *[(dates.month == m) for m in range(2, 13)],
    ]).astype(float)
    t = temperature.to_numpy()
    heat, cool = np.clip(HEATING_BASE_C - t, 0, None), np.clip(t - COOLING_BASE_C, 0, None)
    return np.concatenate([np.repeat(calendar[:, None, :], 24, axis=1), heat[..., None], cool[..., None]], axis=2)


@lru_cache(maxsize=1)
def zone_model():
    """Per-zone, per-hour coefficients and the joint residual-day library with its months."""
    history = zone_history()
    temperature = inputs.weather_days()["temperature"]
    dates = history[ZONES[0]].index.intersection(temperature.index)
    X = _design(temperature.loc[dates])
    coefficients, residuals = {}, []
    for zone in ZONES:
        y = history[zone].loc[dates].to_numpy()
        coefficients[zone] = np.stack([np.linalg.lstsq(X[:, h], y[:, h], rcond=None)[0] for h in range(24)])
        residuals.append(y / np.einsum("dhf,hf->dh", X, coefficients[zone]))
    return coefficients, np.stack(residuals, axis=1), np.asarray(dates.month)


def bus_loads(temperature: pd.DataFrame, seed: int = SEED, peaks: dict[int, float] | None = None,
              zones: dict[int, str] | None = None) -> dict[int, pd.DataFrame]:
    """Bus -> (days x 24) load in MW for the given (days x 24) temperature frame: each bus follows its TSO zone's
    profile, scaled to its design peak (default: Garver's buses, zones and loads)."""
    rng = np.random.default_rng(seed)
    coefficients, library, library_month = zone_model()
    X = _design(temperature)
    months = pd.DatetimeIndex(temperature.index).month
    # One historical date per target day, from the same month, shared by every zone.
    pick = np.array([rng.choice(np.flatnonzero(library_month == m)) for m in months])
    heating = np.clip(HEATING_BASE_C - temperature.to_numpy(), 0.0, None)
    loads = {}
    peaks = {b: garver.LOAD_MW[b] for b in BUS_ZONE} if peaks is None else peaks
    zones = BUS_ZONE if zones is None else zones
    for bus, zone in zones.items():
        base = np.einsum("dhf,hf->dh", X, coefficients[zone]) * library[pick, ZONES.index(zone)]
        load = base + heating * FUTURE_HEATING_SHARE / (1 - FUTURE_HEATING_SHARE) * base.sum() / heating.sum()
        load = load * rng.normal(1.0, DAILY_FACTOR_SD, size=(len(temperature), 1))
        design_peak = np.percentile(load.max(axis=1), DESIGN_PERCENTILE)
        loads[bus] = pd.DataFrame(load * peaks[bus] / design_peak, index=temperature.index)
    return loads
