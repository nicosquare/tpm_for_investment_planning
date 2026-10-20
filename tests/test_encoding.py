"""Encoding error study: the exact encoding equals the model's risk, finer curves get closer, and the max-only MILP
returns the cheapest plan whose max-approximated risk meets eps."""

import json

import numpy as np
import pytest
import torch
from tpm import build_categorical_mixture

from tpm_for_investment_planning.case_a.milp import log_ratio_records
from tpm_for_investment_planning.case_b import garver, model
from tpm_for_investment_planning.encoding import POINTS, risks


def _random_fit(tmp_path, components=6):
    torch.manual_seed(0)
    mixture = build_categorical_mixture(model.model_config(components, uncertainty="6h"), device="cpu")
    with torch.no_grad():
        for p in mixture.parameters():
            p.normal_(0, 1.5)
    torch.save(mixture.state_dict(), tmp_path / "model.pt")
    (tmp_path / "fit.json").write_text(json.dumps(dict(components=components, features="base", uncertainty="6h")))
    return mixture


def _grid():
    return np.array([[p[c] for c in model.CORRIDORS] for p in garver.configurations()])


def test_exact_encoding_matches_the_model_and_finer_curves_are_closer(tmp_path):
    mixture = _random_fit(tmp_path)
    r = risks({p: log_ratio_records(mixture, None, p) for p in POINTS}, _grid())
    assert np.allclose(r["exact"], model.conditional_risk(mixture))
    errors = [np.abs(r[f"pwl{p}"] - r["exact"]).mean() for p in POINTS]
    assert errors[-1] < errors[0]
    for p in POINTS:  # the design-specific bound holds at every design
        assert (np.abs(np.log(r[f"pwl{p}"] / r["exact"])) <= r[f"bound{p}"] + 1e-9).all()


def test_max_only_milp_matches_enumeration_of_the_max_risk(tmp_path):
    pytest.importorskip("gurobipy")
    from tpm_for_investment_planning.case_b import milp

    mixture = _random_fit(tmp_path)
    approx = risks({9: log_ratio_records(mixture, None)}, _grid())["max"]
    eps = float(np.quantile(approx, 0.3))
    cost = np.array([garver.investment_cost(p) for p in garver.configurations()])
    result = milp.solve(tmp_path, eps, threads=1, encoding="max")
    assert result["status"] == 2 and result["milp"]["cost"] == cost[approx <= eps * (1 + 1e-9)].min()
