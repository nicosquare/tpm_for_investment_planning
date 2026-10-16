"""SAA by counting: at most floor(eps * K) violations, cheapest feasible design."""

import numpy as np

from tpm_for_investment_planning.case_a.saa import EventTable


def _table(events, cost):
    table = object.__new__(EventTable)
    table.days = np.arange(events.shape[0])
    table.events = events
    table.batteries = {f"bat-{2 * (i + 1)}": i for i in range(events.shape[1])}
    table.solars = {f"pv-{10 * (j + 1)}": j for j in range(events.shape[2])}
    table.cost = cost
    return table


def test_counting_rule_allows_floor_eps_k_violations():
    # Two designs over 20 days: the cheap one fails 2 days, the expensive one never.
    events = np.zeros((20, 1, 2), dtype=bool)
    events[:2, 0, 0] = True
    table = _table(events, np.array([[1.0, 2.0]]))

    assert table.decide(np.arange(20), 0.10)["solar_option_id"] == "pv-10"  # 2 <= floor(2.0)
    assert table.decide(np.arange(20), 0.05)["solar_option_id"] == "pv-20"  # 2 > floor(1.0)
    robust = table.decide(np.arange(10), 0.05)  # eps * K = 0.5: no violation allowed
    assert robust["solar_option_id"] == "pv-20" and robust["allowed"] == 0
    assert _table(np.ones((5, 1, 2), dtype=bool), np.array([[1.0, 2.0]])).decide(np.arange(5), 0.05) is None


def test_wilson_interval_brackets_the_proportion():
    from tpm_for_investment_planning.case_a.evaluate import wilson

    lo, hi = wilson(15, 30)
    assert lo < 0.5 < hi and round(hi - lo, 2) == 0.34
    assert wilson(30, 30)[1] == 1.0
