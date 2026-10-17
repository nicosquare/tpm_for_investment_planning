"""Reference summary: P(failure day) per configuration pooled over seeds and chunks."""

import pandas as pd

from tpm_for_investment_planning.case_b import garver, study


def test_summary_pools_job_files_and_finds_the_cheapest_feasible_plan(tmp_path):
    configs = garver.configurations()
    cheap, safe = 1, len(configs) - 1  # one cheap plan that fails often, the most expensive that never fails
    for seed in (0, 1):
        for k, failures in ((cheap, 30), (safe, 0)):
            path = study.job_path(tmp_path, seed, 0, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            ratios = [2 * garver.TAU] * failures + [0.0] * (100 - failures)
            pd.DataFrame({"date": pd.date_range("2005-01-01", periods=100), "shed_ratio": ratios, "seed": seed,
                          "config_index": k, **configs[k]}).to_parquet(path, index=False)

    table = study.summarize([tmp_path], tmp_path / "summary.csv", epsilons=(0.05,))

    row = table.set_index("config_index")
    assert row.loc[cheap, "n"] == 200 and row.loc[cheap, "p"] == 0.3
    assert row.loc[safe, "p"] == 0.0 and row.loc[safe, "lo"] < row.loc[safe, "hi"]
    assert (tmp_path / "summary.csv").exists()
