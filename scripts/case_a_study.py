"""Generate a Case A planning-study dataset on OEL.

150 configurations of legacy old_tpm units (BAT04 batteries, PV01 panels;
src_py/simulator/README.md): 2-20 batteries in steps of 2 x 10-80 panels in
steps of 5, rescaled from the legacy 1-10 x 1-15 so the eps = 0.05 boundary
falls inside the grid for the cooling-driven household. One-day hourly
episodes from midnight starting at 50% state of charge, PV self-consumption
control, grid always available with a 3 kW import cap (legacy value), and
event shortfall_ratio > 0.01.
Usage: case_a_study.py SAMPLES OUTPUT_DIR [SEED [BATTERY_COUNTS PANEL_COUNTS]]
with optional comma-separated counts to restrict the grid (e.g. "12,14" "45,50").
"""

import math
import sys
import time
from pathlib import Path

from open_energy_lab.demand import load_demand_artifact
from open_energy_lab.planning import (
    AdequacyEventDefinition,
    BatteryDesignOption,
    GridAvailabilityPolicy,
    PlanningStudyRequest,
    SolarDesignOption,
)
from open_energy_lab.simulator import (
    BatteryComponent,
    BatteryLoadPVScenario,
    DispatchRequestSeries,
    PriceSignal,
    PVComponent,
)
from open_energy_lab.simulator._units import POSITIVE_DISPATCH_MEANING
from open_energy_lab.simulator.demand import (
    CoolingServiceConfiguration,
    LocalElectricCoolingConfiguration,
)
from open_energy_lab.simulator.load import LoadComponent
from open_energy_lab.simulator.planning_study import generate_planning_study_dataset
from open_energy_lab.simulator.pricing import ArbitrageObjectiveRepresentation
from open_energy_lab.simulator.weather import weather_component_from_sampled_trace
from open_energy_lab.weather import (
    WeatherSamplingRequest,
    load_weather_artifact,
    sample_weather_family,
)

from fit_demand import ELECTRIC_KW_PER_RT
from fit_weather import DATA_DIR

HORIZON_STEPS = 24
BATTERY_UNIT = {"capacity_kwh": 5.0, "power_kw": 3.84, "cost": 7200.0}  # BAT04
ROUND_TRIP_EFFICIENCY = 0.89
PANEL_UNIT = {"capacity_kw": 0.4, "cost": 320.0}  # PV01
BATTERY_COUNTS = range(2, 21, 2)
PANEL_COUNTS = range(10, 81, 5)
IMPORT_LIMIT_KW = 3.0
SHORTFALL_TAU = 0.01
# shortcut: fixed initial charge gives larger batteries proportionally more free
# energy; upgrade to a warm-up day if that bias shows in the results.
INITIAL_SOC = 0.5


def study_request(samples: int, seed: int) -> PlanningStudyRequest:
    one_way = math.sqrt(ROUND_TRIP_EFFICIENCY)
    return PlanningStudyRequest(
        study_id=f"case-a-seed-{seed}",
        battery_options=tuple(
            BatteryDesignOption(
                f"bat-{n}",
                BATTERY_UNIT["capacity_kwh"] * n,
                BATTERY_UNIT["power_kw"] * n,
                BATTERY_UNIT["power_kw"] * n,
                BATTERY_UNIT["cost"] * n,
                charge_efficiency=one_way,
                discharge_efficiency=one_way,
                initial_soc=INITIAL_SOC,
            )
            for n in BATTERY_COUNTS
        ),
        solar_options=tuple(
            SolarDesignOption(f"pv-{n}", PANEL_UNIT["capacity_kw"] * n, PANEL_UNIT["cost"] * n)
            for n in PANEL_COUNTS
        ),
        samples_per_configuration=samples,
        horizon_steps=HORIZON_STEPS,
        batch_size=min(samples, 100),
        worker_count=8,
        random_seed=seed,
        adequacy_event=AdequacyEventDefinition("shortfall_ratio", SHORTFALL_TAU),
        grid_availability=GridAvailabilityPolicy(
            mode="always_available", import_limit_kw=IMPORT_LIMIT_KW
        ),
    )


def base_scenario(weather_artifact) -> BatteryLoadPVScenario:
    """Template scenario; the study replaces battery size, PV size, weather and load."""

    weather = weather_component_from_sampled_trace(
        sample_weather_family(
            weather_artifact,
            request=WeatherSamplingRequest(num_steps=HORIZON_STEPS, scenario_count=1, family_seed=0),
            expected_timestep_hours=1.0,
        ).sampled_traces[0]
    )
    grid = weather.time_grid
    return BatteryLoadPVScenario(
        scenario_id="case-a",
        time_grid=grid,
        battery=BatteryComponent(
            name="battery",
            capacity_kwh=BATTERY_UNIT["capacity_kwh"],
            max_charge_kw=BATTERY_UNIT["power_kw"],
            max_discharge_kw=BATTERY_UNIT["power_kw"],
            charge_efficiency=math.sqrt(ROUND_TRIP_EFFICIENCY),
            discharge_efficiency=math.sqrt(ROUND_TRIP_EFFICIENCY),
            initial_soc=INITIAL_SOC,
        ),
        load=LoadComponent(
            name="load",
            demand_kw=[0.0] * grid.num_steps,
            interpretation="exogenous-consumption",
            time_grid=grid,
            source="case-a-template",
        ),
        weather=weather,
        pv=PVComponent(
            name="pv",
            rated_power_kw=PANEL_UNIT["capacity_kw"],
            temperature_coefficient_pct_per_c=-0.29,  # PV01
            reference_irradiance_w_per_m2=1000.0,
            reference_temperature_c=25.0,
            derivation_name="ghi-linear-temperature-adjusted",
            irradiance_field_names=("global_horizontal_irradiance_w_per_m2",),
        ),
        # Settlement is not used by the adequacy event; a flat price keeps it defined.
        price_signal=PriceSignal(
            currency="USD",
            unit_rate_name="energy-price",
            import_prices=[0.10] * grid.num_steps,
            export_price_ratio=0.5,
            interpretation="discounted export relative to import prices",
            time_alignment="step-start",
            time_grid=grid,
        ),
        objective=ArbitrageObjectiveRepresentation(
            objective_name="grid-settlement",
            settlement_basis="grid-settlement",
            allow_export=True,
            export_price_ratio=0.5,
        ),
        dispatch_requests=DispatchRequestSeries(
            requested_power_kw=[0.0] * grid.num_steps,
            sign_convention=POSITIVE_DISPATCH_MEANING,
            source="case-a-template",
        ),
    )


def main() -> None:
    samples, output_dir = int(sys.argv[1]), Path(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 13
    if len(sys.argv) > 5:
        global BATTERY_COUNTS, PANEL_COUNTS
        BATTERY_COUNTS = [int(n) for n in sys.argv[4].split(",")]
        PANEL_COUNTS = [int(n) for n in sys.argv[5].split(",")]
    weather = load_weather_artifact(DATA_DIR / "abu_dhabi_weather_artifact.json", expected_timestep_hours=1.0)
    demand = load_demand_artifact(
        DATA_DIR.parent / "demand" / "abu_dhabi_demand_artifact.json", expected_timestep_hours=1.0
    )
    started = time.perf_counter()
    manifest = generate_planning_study_dataset(
        study_request(samples, seed),
        weather_artifact=weather,
        demand_artifact=demand,
        base_scenario_reference=base_scenario(weather),
        cooling_service_configuration=CoolingServiceConfiguration(
            service_path="local-electric",
            source="case-a",
            local_electric_cooling=LocalElectricCoolingConfiguration(
                source_name="case-a-cop-3",
                electric_kw_per_rt=ELECTRIC_KW_PER_RT,
                valid_for_feature_version="008-weather-demand-modeling",
            ),
        ),
        output_dir=output_dir,
        expected_timestep_hours=1.0,
    )
    elapsed = time.perf_counter() - started
    print(f"{manifest.row_count} rows in {elapsed:.1f} s ({elapsed / manifest.row_count * 1e3:.2f} ms/row)")


if __name__ == "__main__":
    main()
