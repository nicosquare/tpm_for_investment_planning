"""SAA chance-constrained baseline by counting on the simulator.

For K sampled days, a design is feasible when it violates the event on at most
floor(eps * K) of them; the decision is the cheapest feasible design. At
eps * K < 1 this is the scenario-robust rule (no violation allowed). It uses the
same simulated days as the TPM fit of the same (days, trial), so both methods
see the same information.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds

from .model import option_index
from .study import BATTERY_UNIT, PANEL_UNIT


class EventTable:
    """Event indicator per (day, battery, solar) for a whole study pool, loaded once."""

    def __init__(self, study_dir):
        study_dir = Path(study_dir)
        event = json.loads((study_dir / "manifest.json").read_text())["metadata"]["active_event_target"]
        table = ds.dataset(study_dir / "shards", format="parquet").to_table(
            columns=["sample_id", "battery_option_id", "solar_option_id", event]
        ).to_pandas()
        self.batteries = option_index(table.battery_option_id)
        self.solars = option_index(table.solar_option_id)
        self.days = np.unique(table.sample_id.to_numpy())
        day = np.searchsorted(self.days, table.sample_id.to_numpy())
        self.events = np.zeros((len(self.days), len(self.batteries), len(self.solars)), dtype=bool)
        self.events[day, table.battery_option_id.map(self.batteries), table.solar_option_id.map(self.solars)] = table[event]
        self.cost = (
            np.array([BATTERY_UNIT["cost"] * int(o.split("-")[1]) for o in self.batteries])[:, None]
            + np.array([PANEL_UNIT["cost"] * int(o.split("-")[1]) for o in self.solars])[None, :]
        )

    def decide(self, sample_ids, eps: float) -> dict | None:
        """Cheapest design with at most floor(eps * K) violations over these days, or None."""
        counts = self.events[np.searchsorted(self.days, sample_ids)].sum(axis=0)
        allowed = math.floor(eps * len(sample_ids) + 1e-9)
        feasible = counts <= allowed
        if not feasible.any():
            return None
        b, s = np.unravel_index(np.where(feasible, self.cost, np.inf).argmin(), self.cost.shape)
        return dict(battery_option_id=list(self.batteries)[b], solar_option_id=list(self.solars)[s],
                    cost=float(self.cost[b, s]), violations=int(counts[b, s]), allowed=allowed)
