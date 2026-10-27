"""The MILP returns the cheapest design whose compiled risk meets eps."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("gurobipy")

from tpm_for_investment_planning.case_a.milp import solve
from tpm_for_investment_planning.case_a.model import TRAINING, conditional_risk, fit


def _small_fit(tmp_path):
    """A K = 8 mixture fitted on 3 batteries x 2 PV options with known risks, saved as a fit folder."""
    rng = np.random.default_rng(1)
    batteries, solars = ["bat-2", "bat-4", "bat-6"], ["pv-10", "pv-20"]
    truth = np.array([[0.6, 0.4], [0.2, 0.08], [0.06, 0.01]])
    n = 4000
    b, s = rng.integers(0, 3, n), rng.integers(0, 2, n)
    rows = torch.tensor(
        np.column_stack([b, s, rng.random(n) < truth[b, s], rng.normal(6, 1, n), rng.normal(80, 20, n)]),
        dtype=torch.float64,
    )
    policy = dict(TRAINING, updates=150, batch_size=n, microbatch=n)
    model, _, _ = fit(rows, truth, components=8, shape=(3, 2), policy=policy)
    torch.save(model.state_dict(), tmp_path / "model.pt")
    (tmp_path / "fit.json").write_text(json.dumps({"components": 8}))
    pd.DataFrame(
        {"battery_option_id": np.repeat(batteries, 2), "solar_option_id": solars * 3,
         "tpm_p": conditional_risk(model, (3, 2)).ravel()}
    ).to_csv(tmp_path / "risk.csv", index=False)
    return tmp_path


def test_milp_matches_enumeration_of_the_fitted_model(tmp_path):
    result = solve(_small_fit(tmp_path), 0.1, threads=1)

    assert result["status"] == 2
    assert result["milp"]["cost"] == pytest.approx(result["enumerated"]["cost"], abs=1e-3)
    assert result["milp"]["exact_p"] <= 0.1  # exact-risk check (the PWL is attached with a margin)


def test_group_cuts_keep_the_decision(tmp_path):
    """With the group no-good cuts the MILP returns the same cost as without them."""
    fit = _small_fit(tmp_path)
    for eps in (0.05, 0.10):
        plain, cut = solve(fit, eps, threads=1), solve(fit, eps, threads=1, cuts=True)
        assert plain["status"] == cut["status"] == 2 and abs(plain["milp"]["cost"] - cut["milp"]["cost"]) < 1e-6
