import numpy as np
import pandas as pd
import pytest

from tpm_for_investment_planning.case_b import demand, garver, inputs

pytestmark = pytest.mark.skipif(
    not (demand.OPSD.exists() and inputs.HOURLY.exists()), reason="needs the OPSD load and Husum weather files in data/"
)


def test_bus_loads_hit_nominal_at_the_design_percentile_and_follow_heating():
    days = pd.date_range("2005-01-03", periods=28, freq="D")  # starts on a Monday
    temperature = pd.DataFrame(np.linspace(-5, 20, 28)[:, None] + np.zeros((1, 24)), index=days)
    loads = demand.bus_loads(temperature)
    assert set(loads) == set(demand.BUS_ZONE)
    for bus, load in loads.items():
        assert load.shape == (28, 24)
        daily_peaks = load.to_numpy().max(axis=1)
        assert np.isclose(np.percentile(daily_peaks, demand.DESIGN_PERCENTILE), garver.LOAD_MW[bus])
        assert load.to_numpy().min() > 0.2 * garver.LOAD_MW[bus]
    # Cold days (start of the range) carry heating, so they are heavier than mild ones.
    total = sum(loads.values()).sum(axis=1)
    assert total.iloc[:7].mean() > total.iloc[-7:].mean()


def test_zone_model_fits_history_and_residual_days_average_one():
    coefficients, library, months = demand.zone_model()
    assert library.shape[1:] == (len(demand.ZONES), 24) and len(months) == len(library)
    assert np.allclose(library.mean(axis=(0, 2)), 1.0, atol=0.02)
    assert library.mean(axis=2).min() > 0.6  # glitch days removed; holidays stay
