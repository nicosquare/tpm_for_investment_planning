import numpy as np
import pytest

from tpm_for_investment_planning.case_b import demand, inputs, network, rts24

needs_inputs = pytest.mark.skipif(not (demand.OPSD.exists() and inputs.HOURLY.exists()),
                                  reason="needs the OPSD load and Husum weather files in data/")


def test_fang_hill_tables_match_the_pypower_case():
    case, count = rts24.case(), rts24.existing_circuits()
    assert set(count) == set(rts24.EXISTING) and sum(count.values()) == 38  # 34 corridors, 38 circuits (parallel lines)
    assert not set(rts24.EXISTING) & set(rts24.NEW) and len(rts24.EXISTING) + len(rts24.NEW) == 41
    for f, t, x, rating in zip(case["branch"][:, 0], case["branch"][:, 1], case["branch"][:, 3], case["branch"][:, 5]):
        x_table, rating_table, _ = rts24.EXISTING[int(min(f, t)), int(max(f, t))]
        assert abs(x - x_table) < 2e-3 and abs(rating - rating_table) < 1
    net = rts24.network()
    assert round(sum(net.load_mw.values())) == 8550 and round(sum(net.gen_max_mw.values())) == 10215  # x 3 scenario
    assert all(name in net.corridors for name in rts24.PUBLISHED)


@needs_inputs
def test_reinforcing_the_published_corridors_reduces_shedding():
    net, weather = rts24.network(), inputs.weather_days()
    days = np.argsort(weather["temperature"].mean(axis=1).to_numpy())[:5]  # the coldest days: highest load
    loads = demand.bus_loads(weather["temperature"].iloc[days], seed=0, peaks=net.load_mw, zones=rts24.bus_zones(net))
    loads = {b: f.to_numpy() for b, f in loads.items()}
    plan = {"1-5": 1, "3-24": 1, "6-10": 1, "7-8": 2, "10-12": 1, "14-16": 1, "16-17": 2, "17-18": 1}
    base, reinforced = network.shed_ratio(net, {}, loads, {}), network.shed_ratio(net, plan, loads, {})
    assert base.max() > 0.01 and (reinforced <= base + 1e-9).all() and reinforced.max() < base.max()


def test_transition_scenario_and_candidates():
    net = rts24.transition()
    assert round(net.hubs["solar"][1]) == 1642 and round(net.hubs["wind"][1]) == 1633
    assert round(sum(net.gen_max_mw.values())) == round(0.6 * 2052 + 0.9 * 8163)
    assert set(net.candidates) <= set(net.corridors)
    assert np.prod([m + 1 for m in net.candidates.values()]) == 864  # the AC-pre-screened list (29 Oct)
    assert np.prod([m + 1 for m in rts24.CANDIDATES_DC.values()]) == 1536


@needs_inputs
def test_pool_covers_every_plan_and_matches_the_dispatch(tmp_path):
    import pandas as pd
    from tpm_for_investment_planning.case_b import garver
    rts24._pool_job(str(tmp_path), 10, 0, 0, 3, days=4)  # the first 3 plans on 4 days
    frame = pd.read_parquet(tmp_path / "seed-10/chunk-000/batch-000.parquet")
    assert len(frame) == 12 and sorted(frame.config_index.unique()) == [0, 1, 2]
    net = rts24.transition()
    dates, loads, avail = rts24.day_inputs(net, 10, 0)
    plan = garver.configurations(net.candidates)[2]
    expected = network.shed_ratio(net, plan, {b: v[:4] for b, v in loads.items()}, {k: v[:4] for k, v in avail.items()})
    assert np.allclose(frame[frame.config_index == 2].shed_ratio.to_numpy(), expected)


@needs_inputs
def test_rts24_saa_milp_matches_brute_force():
    import pytest
    pytest.importorskip("gurobipy")
    from tpm_for_investment_planning.case_b import garver, saa
    net = rts24.transition()
    dates, loads, avail = rts24.day_inputs(net, 10, 0)
    none = network.shed_ratio(net, {}, loads, avail)  # days the plan matters on: fail unexpanded, not when all is built
    full = network.shed_ratio(net, net.candidates, loads, avail)
    pick = np.flatnonzero((none > 0.01) & (full <= 0.01))[:2]
    loads, avail = {b: v[pick] for b, v in loads.items()}, {k: v[pick] for k, v in avail.items()}
    result = saa.solve(loads, None, 0.5, threads=4, net=net, availability=avail)  # at most one failure day of two
    fails = {i: int((network.shed_ratio(net, p, loads, avail) > 0.01).sum()) for i, p in enumerate(garver.configurations(net.candidates))}
    plans = garver.configurations(net.candidates)
    assert result["status"] == 2 and np.isclose(result["cost"], min(net.cost(plans[i]) for i, f in fails.items() if f <= 1))
    assert fails[plans.index(result["plan"])] == result["failures"] <= 1  # the tie-break makes failures the true count
