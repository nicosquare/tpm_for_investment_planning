"""Case A weather and demand models.

Weather: the Abu Dhabi weather artifact, fitted from a cached PVGIS TMY.

Fetches the TMY once (network) into data/weather/, then fits offline from the
cache. Site is the legacy old_tpm location (src_py/simulator/common/weather.py).

Demand: the demand artifact, fitted from a legacy-generator history on the TMY,
with day-level variability from real homes (see ``residual_days``).

The load model is legacy old_tpm ``generate_stochastic_load_profile`` and
``create_synthetic_load_profile`` (src_py/simulator/common/load.py) with the
"average_home" profile (src_py/configs/simulation/config.py), applied to each
local day of the Abu Dhabi TMY as the legacy simulator applied it per episode,
is the non-thermal demand. Cooling demand is added on top, proportional to
cooling degree-hours above 23 C (GCC degree-day base), and scaled so cooling
electricity is 60% of annual household electricity (Abu Dhabi DoE: 60-70% of
UAE building consumption) at an air-conditioner COP of 3.
"""

import numpy as np
from open_energy_lab.demand import fit_demand_model
from open_energy_lab.weather.fit import WeatherFitConfig, fit_weather_dataset
from open_energy_lab.weather.tmy import load_or_fetch_tmy_dataset

from . import DATA_DIR

LATITUDE, LONGITUDE = 24.43136953332443, 54.61702659711238
WEATHER_DIR = DATA_DIR / "weather"


def fit_weather() -> None:
    """Fetch (once) the PVGIS TMY through OEL's cache and fit the monthly weather model."""
    dataset = load_or_fetch_tmy_dataset(
        LATITUDE,
        LONGITUDE,
        timezone_name="Asia/Dubai",
        cache_path=WEATHER_DIR / "abu_dhabi_pvgis_tmy.json",
    )
    artifact = fit_weather_dataset(
        dataset,
        fit_config=WeatherFitConfig(timestep_hours=1.0, notes=("case-a",), monthly=True),
        output_path=WEATHER_DIR / "abu_dhabi_weather_artifact.json",
    )
    print(artifact.artifact_id, artifact.training_record_summary)



AVERAGE_HOME = {"base": 0.75, "morning": 0.6, "evening": 1.25, "night": 0.35}
SEED = 13
COOLING_BASE_C = 23.0
COOLING_SHARE = 0.60
# Real behavioural variability: 119 air-conditioned homes, Pecan Street Mueller, Austin TX,
# Aug 2015 - Jul 2016, hourly whole-house load (Mendeley Data, doi:10.17632/5vvffh53r5.2, CC BY 4.0).
PECAN_MULLER = DATA_DIR / "external" / "pecan-muller" / "MullerLoadData.mat"
PECAN_DOI = "10.17632/5vvffh53r5.2"
RESIDUAL_WINDOW_DAYS = 31
RESIDUAL_CAP = 3.0

# Electric kW per refrigeration ton (3.517 kW thermal) at COP 3; the study's
# local-electric cooling configuration must use the same value.
ELECTRIC_KW_PER_RT = 3.517 / 3.0


def legacy_daily_load(hours, temperature, irradiance, rng, *, base, morning, evening, night):
    load = (
        base
        + morning * np.exp(-0.5 * ((hours - 8) / 2) ** 2)
        + evening * np.exp(-0.5 * ((hours - 19) / 3) ** 2)
    )
    night_mask = ((hours < 5) | (hours > 22)).astype(float)
    load = load * (1 - 0.4 * night_mask) + night * night_mask
    temp_std = np.std(temperature) or 1.0
    load = load * (1.0 + 0.05 * (temperature - np.mean(temperature)) / temp_std)
    load = load * (1.0 - 0.02 * irradiance / (np.max(irradiance) + 1e-6))
    load = load * rng.normal(1.0, 0.05, size=len(hours))
    return np.clip(np.nan_to_num(load), 0.0, None)


def residual_days() -> np.ndarray:
    """Real residual days: each home-day divided, hour by hour, by that home's centred
    31-day mean for the same hour (removing season and the home's level and shape),
    capped at RESIDUAL_CAP and rescaled so every hour averages 1. Multiplying the expected
    profile by one of these reproduces the real homes' day-to-day variability
    (daily-energy CV 0.38 vs 0.35 real, evening-peak CV 0.57 vs 0.59)."""
    import pandas as pd
    import scipy.io

    days = []
    for load in scipy.io.loadmat(PECAN_MULLER, squeeze_me=True)["AggLoad"]:
        home = pd.DataFrame(np.asarray(load, dtype=float))
        mean = home.rolling(RESIDUAL_WINDOW_DAYS, center=True, min_periods=RESIDUAL_WINDOW_DAYS // 2).mean()
        days.append((home / mean)[mean.notna().all(axis=1)].to_numpy())
    multipliers = np.clip(np.vstack(days), 0.0, RESIDUAL_CAP)
    return multipliers / multipliers.mean(axis=0)


def fit_demand() -> None:
    """Fit the demand model from the legacy load plus degree-hour cooling on the TMY."""
    weather = load_or_fetch_tmy_dataset(
        LATITUDE,
        LONGITUDE,
        timezone_name="Asia/Dubai",
        cache_path=WEATHER_DIR / "abu_dhabi_pvgis_tmy.json",
        allow_network=False,
    )
    assert weather.timestep_hours == 1.0
    temperature = np.asarray(weather.field_series["dry_bulb_air_temperature_c"], float)
    irradiance = np.asarray(
        weather.field_series["global_horizontal_irradiance_w_per_m2"], float
    )
    labels = weather.local_civil_step_labels
    # TMY records start at 04:00 local (00:00 UTC), so days are grouped by local date.
    hours = np.array([int(label[11:13]) for label in labels], dtype=float)
    dates = np.array([label[:10] for label in labels])
    weather_fields = [f for f in weather.canonical_field_order if f != "timestamp_utc"]
    rng = np.random.default_rng(SEED)
    load = np.empty(len(labels))
    for date in dict.fromkeys(dates):
        day = dates == date
        load[day] = legacy_daily_load(
            hours[day], temperature[day], irradiance[day], rng, **AVERAGE_HOME
        )
    degree_hours = np.clip(temperature - COOLING_BASE_C, 0.0, None)
    cooling_electric_kwh = COOLING_SHARE / (1.0 - COOLING_SHARE) * load.sum()
    cooling_rt = degree_hours * cooling_electric_kwh / (ELECTRIC_KW_PER_RT * degree_hours.sum())
    assert abs(cooling_rt.sum() * ELECTRIC_KW_PER_RT / (cooling_rt.sum() * ELECTRIC_KW_PER_RT + load.sum()) - COOLING_SHARE) < 1e-9
    (DATA_DIR / "demand").mkdir(parents=True, exist_ok=True)
    artifact = fit_demand_model(
        {
            "dataset_id": f"legacy-average-home-cooling:{weather.dataset_id}:seed-{SEED}",
            "timezone_name": weather.timezone_name,
            "time_basis": weather.time_basis,
            "timestep_hours": weather.timestep_hours,
            "timestamp_utc": list(weather.timestamp_utc),
            "local_civil_step_labels": list(weather.local_civil_step_labels),
            "canonical_weather_fields": weather_fields,
            "weather_field_series": {f: list(weather.field_series[f]) for f in weather_fields},
            "non_thermal_electric_demand_kw": load.tolist(),
            "cooling_demand_rt": cooling_rt.tolist(),
            "provenance": {
                "origin": "legacy old_tpm average_home load plus degree-hour cooling",
                "cooling_model": {
                    "base_temperature_c": COOLING_BASE_C,
                    "annual_cooling_share": COOLING_SHARE,
                    "electric_kw_per_rt": ELECTRIC_KW_PER_RT,
                },
                "legacy_evidence_paths": [
                    "legacy/old_tpm/src_py/simulator/common/load.py",
                    "legacy/old_tpm/src_py/configs/simulation/config.py",
                ],
                "random_seed": SEED,
                "weather_dataset_id": weather.dataset_id,
            },
        },
        output_path=DATA_DIR / "demand" / "abu_dhabi_demand_artifact.json",
        residual_days=np.round(residual_days(), 4).tolist(),
        residual_days_provenance={
            "source": "Pecan Street Mueller homes, Austin TX, 2015-2016 (119 homes, hourly whole-house load)",
            "doi": PECAN_DOI,
            "license": "CC BY 4.0",
            "method": f"hourly ratio to the home's centred {RESIDUAL_WINDOW_DAYS}-day same-hour mean, "
            f"capped at {RESIDUAL_CAP:g}, rescaled to mean 1 per hour",
        },
    )
    print(artifact.artifact_id, artifact.training_record_summary)

