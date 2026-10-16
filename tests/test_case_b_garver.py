import numpy as np
import pandas as pd
import pytest

from tpm_for_investment_planning.case_b import garver


def test_candidate_set_has_96_distinct_configurations():
    configs = garver.configurations()
    assert len(configs) == 96
    assert len({tuple(c.values()) for c in configs}) == 96


def test_romero_redispatch_optimum_costs_110_and_sheds_nothing():
    plan = {"4-6": 3, "3-5": 1}
    assert garver.investment_cost(plan) == 110
    assert garver.solve(garver.build_network(plan)).iloc[0] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("plan", [{"4-6": 3}, {"4-6": 2, "3-5": 1}, {"2-6": 3, "3-5": 1}])
def test_cheaper_or_neighbouring_plans_shed(plan):
    assert garver.solve(garver.build_network(plan)).iloc[0] > 1


def test_isolated_bus_6_sheds_what_buses_1_and_3_cannot_deliver():
    # Bus 3 exports at most 200 MW (2-3 and 3-5, 100 MW each) + its 40 MW load: 760 - 150 - 240 = 370
    assert garver.solve(garver.build_network({})).iloc[0] == pytest.approx(370, abs=1e-6)


def test_simulate_days_treats_full_wind_like_firm_power_and_calm_wind_as_missing():
    nominal = {b: pd.DataFrame(np.full((2, 24), mw)) for b, mw in garver.LOAD_MW.items() if mw > 0}
    plan = {"4-6": 3, "3-5": 1}
    firm = garver.simulate_days(plan, nominal, np.zeros((2, 24)), firm_mw6=600, wind_mw=0)
    windy = garver.simulate_days(plan, nominal, np.ones((2, 24)), firm_mw6=0, wind_mw=600)
    calm = garver.simulate_days(plan, nominal, np.zeros((2, 24)), firm_mw6=0, wind_mw=600)
    assert np.allclose(firm, 0, atol=1e-9) and np.allclose(windy, 0, atol=1e-9)
    # nothing from bus 6: the south delivers 150 + 340 (bus 3 exports 300 over 2-3 and the doubled 3-5) of 760 MW
    assert np.allclose(calm, 270 / 760)


@pytest.mark.parametrize(
    "plan, feasible",
    [
        ({"2-6": 4, "4-6": 2, "3-5": 1}, True),
        ({"2-6": 3, "4-6": 3, "3-5": 1}, False),
        ({"2-6": 5, "4-6": 1, "3-5": 1}, False),
        ({"1-5": 1, "2-6": 4, "4-6": 2}, False),
        ({"1-5": 1, "2-6": 3, "4-6": 3}, False),
    ],
)
def test_without_redispatch_only_romero_plan_1_is_dc_feasible(plan, feasible):
    n = garver.build_network(plan)
    for b, mw in garver.GEN_FIXED_MW.items():
        n.generators.loc[f"G{b}", "p_set"] = mw
    n.lpf()
    loading = n.lines_t.p0.iloc[0].abs() / n.lines.s_nom
    assert (loading <= 1 + 1e-9).all() == feasible
