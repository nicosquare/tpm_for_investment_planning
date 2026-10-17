"""The Case A mixture recovers a known per-configuration risk."""

import numpy as np
import torch

from tpm_for_investment_planning.case_a.model import TRAINING, conditional_risk, empirical_risk, fit


def test_fit_recovers_known_configuration_risk():
    rng = np.random.default_rng(0)
    shape = (3, 2)
    truth = np.array([[0.6, 0.4], [0.3, 0.1], [0.05, 0.02]])
    n = 4000
    b, s = rng.integers(0, 3, n), rng.integers(0, 2, n)
    rows = torch.tensor(
        np.column_stack([b, s, rng.random(n) < truth[b, s], rng.normal(6, 1, n), rng.normal(80, 20, n)]),
        dtype=torch.float64,
    )
    policy = dict(TRAINING, updates=150, batch_size=4000, microbatch=4000)

    model, best, history = fit(rows, empirical_risk(rows, shape), components=8, shape=shape, policy=policy)
    risk = conditional_risk(model, shape)

    assert np.abs(risk - truth).max() < 0.05
    assert best["validation_mae"] == min(h["validation_mae"] for h in history)


def test_hourly_uncertainty_columns_fit_and_query():
    from tpm_for_investment_planning.case_a.model import HORIZON_STEPS, model_config

    rng = np.random.default_rng(2)
    shape, n = (2, 2), 2000
    b, s = rng.integers(0, 2, n), rng.integers(0, 2, n)
    truth = np.array([[0.5, 0.3], [0.2, 0.05]])
    hourly = rng.normal(1.0, 0.2, size=(n, 2 * HORIZON_STEPS))
    rows = torch.tensor(np.column_stack([b, s, rng.random(n) < truth[b, s], hourly]), dtype=torch.float64)
    policy = dict(TRAINING, updates=100, batch_size=n, microbatch=n)

    model, _, _ = fit(rows, truth, components=8, shape=shape, policy=policy, uncertainty="hourly")

    assert model_config(8, shape, "hourly").feature_count == 3 + 2 * HORIZON_STEPS
    assert np.abs(conditional_risk(model, shape) - truth).max() < 0.08
