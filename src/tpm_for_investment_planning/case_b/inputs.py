"""Case B weather model: a north German coastal site (stylised north-south case, see notes/plan.md).

Fetches the PVGIS TMY once (network) into data/weather/, then fits OEL's
monthly weather model offline from the cache, as Case A does for Abu Dhabi.
Site: Husum, North Frisia (Schleswig-Holstein), a strong onshore wind region.

srv-01 cannot reach europa.eu over HTTPS. Download the raw PVGIS response on
another machine and place it at RAW_TMY; the canonical cache is then built
from it (same request: PVGIS v5.3, horizon on):

    curl -o husum_pvgis_tmy_raw.json \
      "https://re.jrc.ec.europa.eu/api/v5_3/tmy?lat=54.4858&lon=9.0524&usehorizon=1&outputformat=json"
"""

import json

import pandas as pd
import pvlib
from pvlib.iotools.pvgis import _coerce_and_roll_tmy
from open_energy_lab.weather.fit import WeatherFitConfig, fit_weather_dataset
from open_energy_lab.weather.tmy import load_or_fetch_tmy_dataset

from ..case_a import DATA_DIR

LATITUDE, LONGITUDE = 54.4858, 9.0524
TIMEZONE = "Europe/Berlin"
WEATHER_DIR = DATA_DIR / "weather"
RAW_TMY = WEATHER_DIR / "husum_pvgis_tmy_raw.json"
TMY_CACHE = WEATHER_DIR / "husum_pvgis_tmy.json"
WEATHER_ARTIFACT = WEATHER_DIR / "husum_weather_artifact.json"


HOURLY = WEATHER_DIR / "husum_pvgis_hourly_2005_2023.json"
# shortcut: fixed CET (UTC+1) so every day has 24 hours; daylight saving shifts load peaks by 1 h in summer.
DAY_OFFSET = pd.Timedelta(hours=1)


def weather_days() -> dict[str, pd.DataFrame]:
    """Real hourly weather 2005-2023 (PVGIS ERA5) as days in CET: field -> (day x 24 hours) frame.

    Fields: wind (10 m speed, m/s), temperature (2 m, C), ghi (W/m2). Download (srv-01 cannot reach
    PVGIS): https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?lat=54.4858&lon=9.0524&startyear=2005&endyear=2023&usehorizon=1&outputformat=json
    """
    rows = json.loads(HOURLY.read_text())["outputs"]["hourly"]
    frame = pd.DataFrame(rows)
    # PVGIS stamps hours as YYYYMMDD:HHmm with a radiation-time minute offset; keep the hour.
    time = pd.to_datetime(frame["time"].str[:11], format="%Y%m%d:%H") + DAY_OFFSET
    frame = frame.rename(columns={"WS10m": "wind", "T2m": "temperature", "G(i)": "ghi"}).set_index(time)
    days = {}
    for field in ("wind", "temperature", "ghi"):
        wide = frame[field].groupby([frame.index.normalize(), frame.index.hour]).first().unstack()
        days[field] = wide
    complete = days["wind"].notna().all(axis=1)
    for field in days:
        days[field] = days[field][complete]
    assert all(d.shape[1] == 24 for d in days.values())
    return days


def _read_raw_tmy(latitude, longitude):
    data, *meta = pvlib.iotools.read_pvgis_tmy(RAW_TMY, pvgis_format="json", map_variables=True)
    # get_pvgis_tmy (the live path) forces the TMY's mixed source years to 1990; the file reader does not.
    return (_coerce_and_roll_tmy(data, None, 1990), *meta)


def load_tmy(allow_network: bool = False):
    use_raw = not TMY_CACHE.exists() and RAW_TMY.exists()
    return load_or_fetch_tmy_dataset(
        LATITUDE,
        LONGITUDE,
        timezone_name=TIMEZONE,
        cache_path=TMY_CACHE,
        allow_network=allow_network or use_raw,
        fetcher=_read_raw_tmy if use_raw else None,
    )


def fit_weather() -> None:
    """Fetch (once) the PVGIS TMY through OEL's cache and fit the monthly weather model."""
    artifact = fit_weather_dataset(
        load_tmy(allow_network=True),
        fit_config=WeatherFitConfig(timestep_hours=1.0, notes=("case-b",), monthly=True),
        output_path=WEATHER_ARTIFACT,
    )
    print(artifact.artifact_id, artifact.training_record_summary)
