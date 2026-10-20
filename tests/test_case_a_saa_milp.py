"""Case A SAA MILP: with the design fixed it reproduces OEL's unmet energy day by day, and its decision equals the
exact SAA solution (enumeration over the 225 designs) on the same days."""

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest

from tpm_for_investment_planning.case_a import DATA_DIR

pytest.importorskip("gurobipy")
POOL = DATA_DIR / "studies" / "val-s2001"
pytestmark = pytest.mark.skipif(not (POOL / "manifest.json").exists(), reason="needs the Case A validation pool in data/")


def test_fixed_design_reproduces_the_simulator_unmet_energy():
    import gurobipy as gp
    from tpm_for_investment_planning.case_a.saa_milp import HOURS, build, instance, scenario_inputs

    inst = instance(POOL)
    days = [3, 11, 42, 190, 377, 805]
    load, pv = scenario_inputs(POOL, days)
    stored = ds.dataset(POOL / "shards", format="parquet").to_table(
        columns=["sample_id", "battery_option_id", "solar_option_id", "unmet_energy_kwh"],
        filter=ds.field("sample_id").isin(days)).to_pandas()
    for b, s in ((0, 0), (4, 9), (14, 14), (7, 2)):
        m, *_ = build(load, pv, 1.0, inst, fixed=(b, s))
        m.update()
        m.setObjective(gp.quicksum(m.getVarByName(f"u[{k},{h}]") for k in range(len(days)) for h in range(HOURS)))
        m.Params.OutputFlag = 0
        m.optimize()
        assert m.Status == 2
        milp = np.array([sum(m.getVarByName(f"u[{k},{h}]").X for h in range(HOURS)) for k in range(len(days))])
        rows = stored[(stored.battery_option_id == inst["batteries"][b]["option_id"])
                      & (stored.solar_option_id == inst["solars"][s]["option_id"])].set_index("sample_id").loc[days]
        assert np.allclose(milp, rows.unmet_energy_kwh.to_numpy(), atol=1e-5)


def test_decision_equals_exact_saa_by_enumeration():
    from tpm_for_investment_planning.case_a.saa import EventTable
    from tpm_for_investment_planning.case_a.saa_milp import instance, scenario_inputs, solve

    inst = instance(POOL)
    days = np.sort(np.random.default_rng(5).choice(1000, 40, replace=False))
    load, pv = scenario_inputs(POOL, days)
    events = EventTable(POOL)
    for eps in (0.05, 0.10):
        result = solve(load, pv, eps, inst, time_limit=600, threads=4)
        exact = events.decide(days, eps)
        assert result["status"] == 2 and np.isclose(result["cost"], exact["cost"])
