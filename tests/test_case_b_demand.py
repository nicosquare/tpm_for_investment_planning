import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import demand, garver


def test_bus_loads_peak_at_nominal_with_the_heating_share():
    days = pd.date_range("2005-01-03", periods=28, freq="D")  # starts on a Monday
    temperature = pd.DataFrame(np.linspace(-5, 20, 28)[:, None] + np.zeros((1, 24)), index=days)
    loads = demand.bus_loads(temperature)
    assert set(loads) == set(demand.COMMERCIAL_SHARE)
    for bus, load in loads.items():
        assert load.shape == (28, 24)
        assert np.isclose(load.to_numpy().max(), garver.LOAD_MW[bus])
        assert (load.to_numpy() > 0).all()
    # Cold days (start of the range) carry heating, so they are heavier than mild ones.
    total = sum(loads.values()).sum(axis=1)
    assert total.iloc[:7].mean() > total.iloc[-7:].mean()
