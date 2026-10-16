"""Wind farm availability from 10 m wind speed: power-law hub-height shear and a generic turbine curve.

shortcut: generic curve (cubic between cut-in and rated, no wake or availability losses);
use a manufacturer curve if the wind farm's output level needs to be realistic, not stylised.
"""

import numpy as np

HUB_HEIGHT_M = 100.0
SHEAR_ALPHA = 1 / 7  # open terrain
CUT_IN, RATED, CUT_OUT = 3.0, 12.0, 25.0  # m/s


def hub_speed(speed_10m):
    return np.asarray(speed_10m, float) * (HUB_HEIGHT_M / 10.0) ** SHEAR_ALPHA


def capacity_factor(speed_10m):
    """Per-unit output in [0, 1] of a wind farm for each 10 m wind speed."""
    v = hub_speed(speed_10m)
    ramp = (v**3 - CUT_IN**3) / (RATED**3 - CUT_IN**3)
    return np.where((v < CUT_IN) | (v >= CUT_OUT), 0.0, np.clip(ramp, 0.0, 1.0))
