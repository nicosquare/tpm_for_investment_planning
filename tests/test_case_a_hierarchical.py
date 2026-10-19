"""S2 two-level mixture: fits correlated hourly columns and recovers a known P(y | design)."""

import numpy as np
import torch

from tpm_for_investment_planning.case_a.hierarchical import conditional_risk, correlation_groups, fit
from tpm_for_investment_planning.case_a.model import HORIZON_STEPS, TRAINING


def _rows(n=3000, seed=5):
    rng = np.random.default_rng(seed)
    truth = np.array([[0.5, 0.3], [0.2, 0.05]])
    b, s = rng.integers(0, 2, n), rng.integers(0, 2, n)
    sunny = rng.random(n) < 0.5  # one latent daily regime drives all hours: strong within-day correlation
    ghi = np.where(sunny[:, None], 0.8, 0.2) * np.sin(np.linspace(0, np.pi, HORIZON_STEPS))[None, :] + rng.normal(0, 0.05, (n, HORIZON_STEPS))
    load = np.where(sunny[:, None], 3.0, 2.0) + rng.normal(0, 0.3, (n, HORIZON_STEPS))
    y = rng.random(n) < truth[b, s]
    return torch.tensor(np.column_stack([b, s, y, ghi, load]), dtype=torch.float64), truth


def test_groups_cover_every_uncertainty_column_once():
    rows, _ = _rows()
    groups = correlation_groups(rows, 4)
    assert sorted(c for g in groups for c in g) == list(range(3, 3 + 2 * HORIZON_STEPS))


def test_two_level_mixture_recovers_known_risk():
    rows, truth = _rows()
    policy = dict(TRAINING, updates=150, batch_size=3000, microbatch=3000)
    model, best, history = fit(rows, truth, components=8, shape=(2, 2), groups=4, inner=2, policy=policy)
    assert np.abs(conditional_risk(model, (2, 2)) - truth).max() < 0.08
    with torch.no_grad():  # marginalized uncertainty: log_prob over decisions and event only is normalized
        panel = torch.tensor([[b, s, y] + [0.0] * (2 * HORIZON_STEPS) for b in range(2) for s in range(2) for y in range(2)],
                             dtype=torch.float64)
        assert abs(float(model.log_prob(panel, observed_xi=False).exp().sum()) - 1.0) < 1e-9


def test_three_level_mixture_recovers_known_risk_and_normalizes():
    from tpm_for_investment_planning.case_a.hierarchical import correlation_tree, fit_three

    rows, truth = _rows()
    tree = correlation_tree(rows, 3, 2)
    assert sorted(c for g in tree for sub in g for c in sub) == list(range(3, 3 + 2 * HORIZON_STEPS))
    policy = dict(TRAINING, updates=150, batch_size=3000, microbatch=3000)
    model, best, history = fit_three(rows, truth, components=8, shape=(2, 2), groups=3, subgroups=2, inner=2, leaves=2,
                                     policy=policy)
    assert np.abs(conditional_risk(model, (2, 2)) - truth).max() < 0.08
    with torch.no_grad():
        panel = torch.tensor([[b, s, y] + [0.0] * (2 * HORIZON_STEPS) for b in range(2) for s in range(2) for y in range(2)],
                             dtype=torch.float64)
        assert abs(float(model.log_prob(panel, observed_xi=False).exp().sum()) - 1.0) < 1e-9
