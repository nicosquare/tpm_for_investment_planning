import json

import pandas as pd

from tpm_for_investment_planning.case_b import inputs


def test_weather_days_shift_to_cet_and_keep_only_complete_days(tmp_path, monkeypatch):
    utc = pd.date_range("2005-01-01 00:00", periods=48, freq="h")
    rows = [
        {"time": t.strftime("%Y%m%d:%H11"), "G(i)": 0.0, "H_sun": 0.0, "T2m": float(i), "WS10m": float(i), "Int": 0.0}
        for i, t in enumerate(utc)
    ]
    path = tmp_path / "hourly.json"
    path.write_text(json.dumps({"outputs": {"hourly": rows}}))
    monkeypatch.setattr(inputs, "HOURLY", path)

    days = inputs.weather_days()

    # CET = UTC+1: 1 Jan lacks 00:00 and 3 Jan has only 00:00, so only 2 Jan is complete
    assert list(days["wind"].index) == [pd.Timestamp("2005-01-02")]
    assert days["wind"].iloc[0, 0] == 23.0  # CET 00:00 on 2 Jan is UTC 23:00 on 1 Jan (row 23)
    assert days["temperature"].shape == (1, 24)
