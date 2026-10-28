"""RTS-24 candidate pre-screen (25 Oct), transition scenario chosen by calibrate.py (south thermal -50% -> 2,052 MW
solar at bus 2, north thermal -10% -> 1,633 MW wind at bus 21): failure share (tau 1%) on 300 random days with one
added circuit on each of the 41 corridors alone, against none. -> data/case_b/rts24/prescreen.csv"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import demand, inputs, network, rts24, wind

SOUTH, NORTH = 0.4, 0.1  # 25 Oct: 0.5 left eps 0.01 at the edge (best reachable 1.0%); 0.4 eases it


def scenario():
    base = rts24.network()
    gen = {b: mw * (1 - (SOUTH if b <= 10 else NORTH)) for b, mw in base.gen_max_mw.items()}
    hubs = {"wind": (21, 2 * NORTH * sum(mw for b, mw in base.gen_max_mw.items() if b > 10)),
            "solar": (2, 2 * SOUTH * sum(mw for b, mw in base.gen_max_mw.items() if b <= 10))}
    return network.Network(base.buses, base.load_mw, gen, base.corridors, base.candidates, hubs, base.base_mva)


def days(net):
    w = inputs.weather_days()
    pick = np.random.default_rng(0).choice(len(w["temperature"]), 300, replace=False)
    loads = {b: f.to_numpy() for b, f in demand.bus_loads(w["temperature"].iloc[pick], seed=0, peaks=net.load_mw, zones=rts24.bus_zones(net)).items()}
    return loads, {"wind": wind.capacity_factor(w["wind"].iloc[pick].to_numpy()), "solar": rts24.solar_cf(w["ghi"].iloc[pick].to_numpy())}


def one(corridor):
    net = scenario()
    loads, avail = days(net)
    r = network.shed_ratio(net, {corridor: 1} if corridor else {}, loads, avail)
    return dict(corridor=corridor or "none", cost=net.cost({corridor: 1}) if corridor else 0, fail=float(np.mean(r > 0.01)), shed=float(r.mean()))


if __name__ == "__main__":
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        out = pd.DataFrame(pool.map(one, [None, *rts24.network().corridors]))
    base = out.loc[out.corridor == "none", "fail"].item()
    out["gain"] = base - out.fail
    out["published"] = out.corridor.isin(rts24.PUBLISHED)
    out = out.sort_values(["gain", "cost"], ascending=[False, True])
    out.to_csv("data/case_b/rts24/prescreen.csv", index=False)
    print(out.round(4).head(20).to_string())
