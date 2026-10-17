import numpy as np
import torch

from tpm_for_investment_planning.case_a import learned
from tpm_for_investment_planning.case_a.model import TRAINING, empirical_risk


def test_learned_structure_recovers_conditional():
    rng = np.random.default_rng(0)
    n, shape = 4000, (3, 3)
    b, s = rng.integers(0, 3, n), rng.integers(0, 3, n)
    truth = 0.1 + 0.2 * np.arange(3)[:, None] + 0.1 * np.arange(3)[None, :]
    y = (rng.random(n) < truth[b, s]).astype(float)
    u = np.column_stack([rng.normal(y, 1.0), rng.normal(0, 1, n)])  # one column informative of y, one noise
    rows = torch.tensor(np.column_stack([b, s, y, u]), dtype=torch.float64)

    model, config = learned.learn_structure(rows, shape, subsample=3000, min_instances_fraction=0.05, threshold=0.05)
    summary = learned.structure_summary(model)
    assert summary["y_depends_on_decisions"] and summary["max_depth"] >= 1
    best, history = learned.refine(model, rows, empirical_risk(rows, shape), shape, (0.05, 0.05),
                                   policy=dict(TRAINING, updates=50, batch_size=1024))
    assert len(history) == 3 and best in history
    assert np.abs(learned.conditional_risk(model, shape) - truth).mean() < 0.05
