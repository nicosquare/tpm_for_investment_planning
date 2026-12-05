from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tpm_for_investment_planning.case_b import demand, g2, garver, inputs
from tpm_for_investment_planning.case_b.model import day_hours

needs_inputs = pytest.mark.skipif(not (demand.OPSD.exists() and inputs.HOURLY.exists()),
                                  reason="needs the OPSD load and Husum weather files in data/")


@needs_inputs
def test_direct_lp_matches_the_pypsa_dispatch():
    dates, cf, loads = day_hours(10, 0)
    rng = np.random.default_rng(3)
    plans = [garver.configurations()[17], *g2.sample_plans(garver.INSTANCES["g2-15"], 5, rng)]
    for plan, day in zip(plans, rng.choice(len(dates), len(plans), replace=False)):
        frame = {b: pd.DataFrame(loads[b][day:day + 1]) for b in loads}
        pypsa_ratio = garver.simulate_days(plan, frame, cf[day:day + 1], garver.FIRM_MW6, garver.WIND_MW6)
        lp_ratio = garver.shed_ratio(plan, {b: loads[b][day:day + 1] for b in loads}, cf[day:day + 1], garver.FIRM_MW6, garver.WIND_MW6)
        assert np.allclose(pypsa_ratio, lp_ratio, atol=1e-9)
    # a network whose free angles made HiGHS's presolve report "unbounded" before reference angles were fixed
    dates, cf, loads = day_hours(10, 1)
    plan = {"4-6": 0, "2-6": 1, "3-5": 0, "2-5": 0, "5-6": 2, "1-5": 0, "2-3": 0, "1-3": 3}
    ratio = garver.shed_ratio(plan, {b: loads[b][300:301] for b in loads}, cf[300:301], garver.FIRM_MW6, garver.WIND_MW6)
    assert np.isclose(ratio[0], 0.0124495, atol=1e-6)  # PyPSA's value


@needs_inputs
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


@needs_inputs
def test_truth_screens_then_refines_only_plans_near_eps(tmp_path, monkeypatch):
    import concurrent.futures

    calls = []

    def short(cache, plan, seed, chunk_days=500):  # 60 real days per load draw instead of the whole record
        calls.append((g2.code(plan), seed))
        path = Path(cache) / f"{g2.code(plan)}-s{seed}.parquet"
        if not path.exists():
            dates, cf, loads = g2.day_hours(seed, 0)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(dict(date=dates[:60], seed=seed, shed_ratio=garver.shed_ratio(
                plan, {b: loads[b][:60] for b in loads}, cf[:60], garver.FIRM_MW6, garver.WIND_MW6))).to_parquet(path)
        return str(path)

    monkeypatch.setattr(g2, "_truth_one", short)
    monkeypatch.setattr(g2, "ProcessPoolExecutor", lambda *a, **k: concurrent.futures.ThreadPoolExecutor(1))
    weak, strong = {c: 0 for c in garver.INSTANCES["g2-5"]}, {c: 3 for c in garver.INSTANCES["g2-5"]}
    screen = g2.truth(tmp_path, [weak, strong], epsilons=(), workers=1).set_index("plan")
    assert (screen.n == 60).all() and screen.loc[g2.code(weak), "p"] > screen.loc[g2.code(strong), "hi"]
    calls.clear()
    full = g2.truth(tmp_path, [weak, strong], epsilons=((screen.loc[g2.code(weak), "lo"] + screen.loc[g2.code(weak), "hi"]) / 2,), workers=1).set_index("plan")
    assert {c for c, s in calls if s > 0} == {g2.code(weak)}  # only the plan whose interval contains eps is refined
    assert full.loc[g2.code(weak), "n"] == 180 and full.loc[g2.code(strong), "n"] == 60
