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
