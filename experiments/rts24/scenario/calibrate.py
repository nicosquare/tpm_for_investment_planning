"""RTS-24 calibration scan (25 Oct). Scan 1 (calibrate.csv): uniform thermal retirement, wind at bus 21, solar at bus
2 -> renewables barely matter. Scan 2, transition (calibrate_transition.csv): retire a share of the southern (buses
1-10) and northern thermal, replaced by a solar hub at bus 2 and a wind hub at bus 21 of twice the retired capacity.
300 random weather days (load draw 0); failure share (tau 1%) with no new lines, Fang and Hill's traditional plan, and
every corridor at its maximum (what lines cannot fix is generation shortage)."""
import itertools, multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import demand, inputs, network, rts24, wind

PLT = {"1-5": 1, "3-24": 1, "6-10": 1, "7-8": 2, "10-12": 1, "14-16": 1, "16-17": 2, "17-18": 1}


def point(args):
    south, north = args
    base = rts24.network()
    gen = {b: mw * (1 - (south if b <= 10 else north)) for b, mw in base.gen_max_mw.items()}
    solar_mw = 2 * south * sum(mw for b, mw in base.gen_max_mw.items() if b <= 10)
    wind_mw = 2 * north * sum(mw for b, mw in base.gen_max_mw.items() if b > 10)
    net = network.Network(base.buses, base.load_mw, gen, base.corridors, base.candidates,
                          {"wind": (21, wind_mw), "solar": (2, solar_mw)}, base.base_mva)
    w = inputs.weather_days()
    days = np.random.default_rng(0).choice(len(w["temperature"]), 300, replace=False)
    loads = {b: f.to_numpy() for b, f in demand.bus_loads(w["temperature"].iloc[days], seed=0, peaks=net.load_mw, zones=rts24.bus_zones(net)).items()}
    avail = {"wind": wind.capacity_factor(w["wind"].iloc[days].to_numpy()), "solar": rts24.solar_cf(w["ghi"].iloc[days].to_numpy())}
    none, plt = network.shed_ratio(net, {}, loads, avail), network.shed_ratio(net, PLT, loads, avail)
    strong = network.shed_ratio(net, {c: 3 for c in net.corridors}, loads, avail)
    return dict(south=south, north=north, solar_mw=round(solar_mw), wind_mw=round(wind_mw), fail_none=float(np.mean(none > 0.01)),
                fail_plt=float(np.mean(plt > 0.01)), fail_strong=float(np.mean(strong > 0.01)))


if __name__ == "__main__":
    grid = list(itertools.product((0.25, 0.5, 0.75), (0.1, 0.2, 0.3)))
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        out = pd.DataFrame(pool.map(point, grid))
    out.to_csv("data/case_b/rts24/calibrate_transition.csv", index=False)
    print(out.round(3).to_string())
