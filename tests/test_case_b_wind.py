import numpy as np

from tpm_for_investment_planning.case_b import wind


def test_capacity_factor_follows_the_turbine_curve_at_hub_height():
    to_10m = lambda v: v / wind.hub_speed(1.0)  # 10 m speed that gives hub speed v
    cf = wind.capacity_factor(to_10m(np.array([0.0, 2.9, 3.0, 7.5, 12.0, 20.0, 24.9, 25.0, 30.0])))
    assert np.allclose(cf[[0, 1, 2, 7, 8]], 0.0)
    assert np.allclose(cf[[4, 5, 6]], 1.0)
    assert 0 < cf[3] < 1
    assert np.all(np.diff(cf[:7]) >= 0)
