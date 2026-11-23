"""Generate a Case A planning-study dataset on OEL.

225 configurations of legacy old_tpm units (BAT04 batteries, PV01 panels;
src_py/simulator/README.md): 2-30 batteries in steps of 2 x 20-90 panels in
steps of 5. Widened from 2-20 x 10-80 (16 Oct) once real behavioural
variability put the eps = 0.01 optimum at that grid's corner. One-day hourly
episodes from midnight starting at 50% state of charge, PV self-consumption
control, grid always available with a 3 kW import cap (legacy value), and
event shortfall_ratio > 0.01.
"""

import math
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

from . import DATA_DIR
from .inputs import ELECTRIC_KW_PER_RT

HORIZON_STEPS = 24
BATTERY_UNIT = {"capacity_kwh": 5.0, "power_kw": 3.84, "cost": 5.0 * 476.74 + 3.84 * 100.0}  # BAT04; NREL ATB 2024 4-h battery, 2023, 2022$: overnight 476.74 $/kWh + grid connection 100 $/kW (was 7200, catalog)
ROUND_TRIP_EFFICIENCY = 0.89
PANEL_UNIT = {"capacity_kw": 0.4, "cost": 0.4 * (1434.79 + 120.39)}  # PV01; NREL ATB 2024 utility PV, 2023, 2022$: overnight + grid connection, $/kW_AC (was 320, catalog)
BATTERY_COUNTS = range(2, 31, 2)
PANEL_COUNTS = range(20, 91, 5)
IMPORT_LIMIT_KW = 3.0


def option_cost(option_id: str) -> float:
    """Installed cost of a battery (\"bat-N\") or PV (\"pv-N\") option at the unit prices above; every Case A cost (MILPs,
    SAA, reference optima, paper assets) is computed here, not read from stored files, so the prices have one source."""
    kind, n = option_id.split("-")
    return (BATTERY_UNIT if kind == "bat" else PANEL_UNIT)["cost"] * int(n)
SHORTFALL_TAU = 0.01
# shortcut: fixed initial charge gives larger batteries proportionally more free
# energy; upgrade to a warm-up day if that bias shows in the results.
INITIAL_SOC = 0.5


def study_request(samples: int, seed: int, batteries=BATTERY_COUNTS, panels=PANEL_COUNTS) -> PlanningStudyRequest:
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
            for n in batteries
        ),
        solar_options=tuple(
            SolarDesignOption(f"pv-{n}", PANEL_UNIT["capacity_kw"] * n, PANEL_UNIT["cost"] * n)
            for n in panels
        ),
        samples_per_configuration=samples,
        horizon_steps=HORIZON_STEPS,
        # 1,000-day batches: fewer worker-pool start-ups per study (100 left cores idle).
        batch_size=min(samples, 1000),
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


def generate(samples: int, output_dir, seed: int = 13, batteries=BATTERY_COUNTS, panels=PANEL_COUNTS) -> None:
    """Simulate SAMPLES days for every configuration into OUTPUT_DIR (resumable)."""
    output_dir = Path(output_dir)
    weather = load_weather_artifact(DATA_DIR / "weather" / "abu_dhabi_weather_artifact.json", expected_timestep_hours=1.0)
    demand = load_demand_artifact(
        DATA_DIR / "demand" / "abu_dhabi_demand_artifact.json", expected_timestep_hours=1.0
    )
    started = time.perf_counter()
    manifest = generate_planning_study_dataset(
        study_request(samples, seed, batteries, panels),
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
