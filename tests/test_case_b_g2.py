import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import g2, garver
from tpm_for_investment_planning.case_b.model import day_hours


def test_direct_lp_matches_the_pypsa_dispatch():
    dates, cf, loads = day_hours(10, 0)
    rng = np.random.default_rng(3)
    plans = [garver.configurations()[17], *g2.sample_plans(garver.INSTANCES["g2-15"], 5, rng)]
    for plan, day in zip(plans, rng.choice(len(dates), len(plans), replace=False)):
        frame = {b: pd.DataFrame(loads[b][day:day + 1]) for b in loads}
        pypsa_ratio = garver.simulate_days(plan, frame, cf[day:day + 1], garver.FIRM_MW6, garver.WIND_MW6)
        lp_ratio = garver.shed_ratio(plan, {b: loads[b][day:day + 1] for b in loads}, cf[day:day + 1], garver.FIRM_MW6, garver.WIND_MW6)
        assert np.allclose(pypsa_ratio, lp_ratio, atol=1e-9)


def test_sampled_pool_is_reproducible_and_follows_the_design(tmp_path):
    candidates = garver.INSTANCES["g2-8"]
    draws = g2.sample_plans(candidates, 4000, np.random.default_rng(0))
    zero = np.mean([n == 0 for p in draws for n in p.values()])
    assert abs(zero - g2.Q_ZERO) < 0.01 and {n for p in draws for n in p.values()} == {0, 1, 2, 3}
    g2.run_pool(tmp_path / "a", "g2-8", 10, 3, plans_per_day=4, workers=1)
    g2.run_pool(tmp_path / "b", "g2-8", 10, 3, plans_per_day=4, workers=1)
    a, b = (pd.read_parquet(p / "seed-10/chunk-000.parquet") for p in (tmp_path / "a", tmp_path / "b"))
    assert len(a) == 12 and a.equals(b)
    rows = g2.load_pool(tmp_path / "a")
    assert {"failure", "u0", *candidates} <= set(rows.columns) and rows.day.nunique() == 3


def test_panel_plans_are_distinct():
    plans = g2.panel(garver.INSTANCES["g2-5"], size=50)
    assert len(plans) == 50 and len({tuple(p.values()) for p in plans}) == 50
