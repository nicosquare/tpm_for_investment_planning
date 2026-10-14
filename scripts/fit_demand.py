"""Fit the Case A demand artifact from a legacy-generator history on the TMY.

The load model is legacy old_tpm ``generate_stochastic_load_profile`` and
``create_synthetic_load_profile`` (src_py/simulator/common/load.py) with the
"average_home" profile (src_py/configs/simulation/config.py), applied to each
local day of the Abu Dhabi TMY as the legacy simulator applied it per episode.
The legacy load has no cooling split, so all of it is non-thermal demand and
cooling demand is zero.
"""

from pathlib import Path

import numpy as np

from open_energy_lab.demand import fit_demand_model
from open_energy_lab.weather.tmy import load_or_fetch_tmy_dataset

from fit_weather import DATA_DIR, LATITUDE, LONGITUDE

AVERAGE_HOME = {"base": 0.75, "morning": 0.6, "evening": 1.25, "night": 0.35}
SEED = 13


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


def main() -> None:
    weather = load_or_fetch_tmy_dataset(
        LATITUDE,
        LONGITUDE,
        timezone_name="Asia/Dubai",
        cache_path=DATA_DIR / "abu_dhabi_pvgis_tmy.json",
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
    artifact = fit_demand_model(
        {
            "dataset_id": f"legacy-average-home:{weather.dataset_id}:seed-{SEED}",
            "timezone_name": weather.timezone_name,
            "time_basis": weather.time_basis,
            "timestep_hours": weather.timestep_hours,
            "timestamp_utc": list(weather.timestamp_utc),
            "local_civil_step_labels": list(weather.local_civil_step_labels),
            "canonical_weather_fields": weather_fields,
            "weather_field_series": {f: list(weather.field_series[f]) for f in weather_fields},
            "non_thermal_electric_demand_kw": load.tolist(),
            "cooling_demand_rt": [0.0] * len(load),
            "provenance": {
                "origin": "legacy old_tpm generate_stochastic_load_profile, average_home",
                "legacy_evidence_paths": [
                    "legacy/old_tpm/src_py/simulator/common/load.py",
                    "legacy/old_tpm/src_py/configs/simulation/config.py",
                ],
                "random_seed": SEED,
                "weather_dataset_id": weather.dataset_id,
            },
        },
        output_path=DATA_DIR.parent / "demand" / "abu_dhabi_demand_artifact.json",
    )
    print(artifact.artifact_id, artifact.training_record_summary)


if __name__ == "__main__":
    main()
