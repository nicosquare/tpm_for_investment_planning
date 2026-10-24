"""Case B TPM uncertainty columns: block resolutions aggregate to the daily summaries."""

import numpy as np
import pytest

from tpm_for_investment_planning.case_b import demand, inputs, model

pytestmark = pytest.mark.skipif(
    not (demand.OPSD.exists() and inputs.HOURLY.exists()), reason="needs the OPSD load and Husum weather files in data/"
)


def test_block_columns_aggregate_to_the_daily_summaries_and_match_the_config():
    daily, system, buses = (model._day_summaries(3, 0, 5, u).to_numpy() for u in model.UNCERTAINTY)
    assert np.allclose(system[:, :4].mean(axis=1), daily[:, 0])  # wind CF: mean of the 6-hour block means
    assert np.allclose(system[:, 4:].sum(axis=1), daily[:, 1])  # system demand: sum of the blocks
    assert np.allclose(buses[:, :4], system[:, :4]) and np.allclose(buses[:, 4:].sum(axis=1), daily[:, 1])
    for u, values in zip(model.UNCERTAINTY, (daily, system, buses)):
        assert len(model.model_config(8, uncertainty=u).gaussian_indices) == values.shape[1] == len(model.floors(u))


def test_milp_matches_enumeration_on_a_random_mixture(tmp_path):
    pytest.importorskip("gurobipy")
    import json
    import torch
    from tpm import build_categorical_mixture
    from tpm_for_investment_planning.case_b import milp

    torch.manual_seed(0)
    mixture = build_categorical_mixture(model.model_config(6, uncertainty="6h"), device="cpu")
    with torch.no_grad():
        for p in mixture.parameters():
            p.normal_(0, 1.5)
    torch.save(mixture.state_dict(), tmp_path / "model.pt")
    (tmp_path / "fit.json").write_text(json.dumps(dict(components=6, features="base", uncertainty="6h")))
    risk = model.conditional_risk(milp.load_fit(tmp_path))
    eps = float(np.quantile(risk, 0.3))  # some plans feasible, some not
    result = milp.solve(tmp_path, eps, threads=1)
    assert result["status"] == 2 and result["milp"]["cost"] == result["enumerated"]["cost"]
    assert result["milp"]["exact_p"] <= eps + 0.01  # within the piecewise-linear tolerance


def test_group_cuts_keep_the_case_b_decision(tmp_path):
    pytest.importorskip("gurobipy")
    import json
    import torch
    from tpm import build_categorical_mixture
    from tpm_for_investment_planning.case_b import milp

    torch.manual_seed(1)
    mixture = build_categorical_mixture(model.model_config(6, uncertainty="6h"), device="cpu")
    with torch.no_grad():
        for p in mixture.parameters():
            p.normal_(0, 1.5)
    torch.save(mixture.state_dict(), tmp_path / "model.pt")
    (tmp_path / "fit.json").write_text(json.dumps(dict(components=6, features="base", uncertainty="6h")))
    eps = float(np.quantile(model.conditional_risk(milp.load_fit(tmp_path)), 0.3))
    plain, cut = milp.solve(tmp_path, eps, threads=1), milp.solve(tmp_path, eps, threads=1, cuts=True)
    assert plain["status"] == cut["status"] == 2 and abs(plain["milp"]["cost"] - cut["milp"]["cost"]) < 1e-6


def test_tiebreak_returns_the_lowest_risk_minimum_cost_plan(tmp_path):
    pytest.importorskip("gurobipy")
    import json
    import torch
    from tpm import build_categorical_mixture
    from tpm_for_investment_planning.case_b import garver, milp

    torch.manual_seed(1)
    mixture = build_categorical_mixture(model.model_config(6, uncertainty="6h"), device="cpu")
    with torch.no_grad():
        for p in mixture.parameters():
            p.normal_(0, 1.5)
    torch.save(mixture.state_dict(), tmp_path / "model.pt")
    (tmp_path / "fit.json").write_text(json.dumps(dict(components=6, features="base", uncertainty="6h")))
    risk = model.conditional_risk(milp.load_fit(tmp_path))
    eps = float(np.quantile(risk, 0.3))
    plain, tie = milp.solve(tmp_path, eps, threads=1, tiebreak=False), milp.solve(tmp_path, eps, threads=1)
    assert tie["status"] == 2 and abs(plain["milp"]["cost"] - tie["milp"]["cost"]) < 1e-6
    plans, cost = garver.configurations(), tie["milp"]["cost"]
    tied = tie["tiebreak"]["tied"]
    assert plans.index(tie["milp"]["plan"]) in tied and all(abs(garver.investment_cost(plans[t]) - cost) < 1e-6 for t in tied)
    assert tie["milp"]["exact_p"] == min(risk[t] for t in tied)
