"""Fit the Case A Abu Dhabi weather artifact from a cached PVGIS TMY.

Fetches the TMY once (network) into data/weather/, then fits offline from the
cache. Site is the legacy old_tpm location (src_py/simulator/common/weather.py).
"""

from pathlib import Path

from open_energy_lab.weather.fit import WeatherFitConfig, fit_weather_dataset
from open_energy_lab.weather.tmy import load_or_fetch_tmy_dataset

LATITUDE, LONGITUDE = 24.43136953332443, 54.61702659711238
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "weather"


def main() -> None:
    dataset = load_or_fetch_tmy_dataset(
        LATITUDE,
        LONGITUDE,
        timezone_name="Asia/Dubai",
        cache_path=DATA_DIR / "abu_dhabi_pvgis_tmy.json",
    )
    artifact = fit_weather_dataset(
        dataset,
        fit_config=WeatherFitConfig(timestep_hours=1.0, notes=("case-a",), monthly=True),
        output_path=DATA_DIR / "abu_dhabi_weather_artifact.json",
    )
    print(artifact.artifact_id, artifact.training_record_summary)


if __name__ == "__main__":
    main()
