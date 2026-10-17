"""The SAA MILP returns the same cost as counting simulator labels on the same days."""

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from tpm_for_investment_planning.case_b import demand, garver, inputs, saa, wind

pytest.importorskip("gurobipy")
pytestmark = pytest.mark.skipif(
    not (demand.OPSD.exists() and inputs.HOURLY.exists()), reason="needs the OPSD load and Husum weather files in data/"
)
DAYS, EPS = 40, 0.05


def _winter_days():
    weather = inputs.weather_days()
    winter = np.flatnonzero(weather["temperature"].index.month.isin([12, 1, 2]))
    pick = np.sort(np.random.default_rng(3).choice(winter, DAYS, replace=False))
    loads = demand.bus_loads(weather["temperature"].iloc[pick], seed=3)
    return loads, wind.capacity_factor(weather["wind"].iloc[pick].to_numpy())


def _failures(config):
    loads, cf = _winter_days()
    return int((garver.simulate_days(config, loads, cf, garver.FIRM_MW6, garver.WIND_MW6) > garver.TAU).sum())


def test_saa_milp_matches_counting_on_simulator_labels():
    configs = garver.configurations()
    with ProcessPoolExecutor(8) as pool:
        failures = np.array(list(pool.map(_failures, configs)))
    cost = np.array([garver.investment_cost(c) for c in configs])
    allowed = math.floor(EPS * DAYS + 1e-9)
    counting_cost = cost[failures <= allowed].min()

    loads, cf = _winter_days()
    result = saa.solve({b: frame.to_numpy() for b, frame in loads.items()}, cf, EPS, threads=4)

    assert result["status"] == 2
    assert result["cost"] == counting_cost
    assert failures[configs.index(result["plan"])] <= allowed  # the MILP's plan is feasible on the simulator too
