"""IEEE RTS-24 as a Case B network (notes/case_b_rts24_design.md).

Network: PYPOWER's ``case24_ieee_rts`` (24 buses, 38 branches, 33 units). Expansion data: Fang and Hill, "A new
strategy for transmission expansion in competitive electricity markets", IEEE Trans. Power Syst. 18(1), 2003: 41 rights
of way, the 34 existing branches (their Table VI) and 7 new corridors (Table I), up to 3 new circuits each; reactance
p.u. (100 MVA), rating MW and cost 10^4 US$ per circuit. Their planning scenario multiplies generation capacity and load
by 3 (10,215 MW, 8,550 MW peak). Existing circuits per corridor are counted from the PYPOWER branches.
"""

from __future__ import annotations

from collections import Counter

from .network import Network

# (from, to): (reactance p.u., rating MW, cost 10^4 US$) per circuit
EXISTING = {  # Fang and Hill, Table VI
    (1, 2): (0.0139, 175, 3), (1, 3): (0.2112, 175, 55), (1, 5): (0.0845, 175, 22), (2, 4): (0.1267, 175, 33),
    (2, 6): (0.192, 175, 50), (3, 9): (0.119, 175, 31), (3, 24): (0.0839, 400, 50), (4, 9): (0.1037, 175, 27),
    (5, 10): (0.0883, 175, 23), (6, 10): (0.0605, 175, 16), (7, 8): (0.0614, 175, 16), (8, 9): (0.1651, 175, 43),
    (8, 10): (0.1651, 175, 43), (9, 11): (0.0839, 400, 50), (9, 12): (0.0839, 400, 50), (10, 11): (0.0839, 400, 50),
    (10, 12): (0.0839, 400, 50), (11, 13): (0.0476, 500, 66), (11, 14): (0.0418, 500, 58), (12, 13): (0.0476, 500, 66),
    (12, 23): (0.0966, 500, 134), (13, 23): (0.0865, 500, 120), (14, 16): (0.0389, 500, 54), (15, 16): (0.0173, 500, 24),
    (15, 21): (0.049, 500, 68), (15, 24): (0.0519, 500, 72), (16, 17): (0.0259, 500, 36), (16, 19): (0.0231, 500, 32),
    (17, 18): (0.0144, 500, 20), (17, 22): (0.1053, 500, 146), (18, 21): (0.0259, 500, 36), (19, 20): (0.0396, 500, 55),
    (20, 23): (0.0216, 500, 30), (21, 22): (0.0678, 500, 94),
}
NEW = {  # Fang and Hill, Table I
    (1, 8): (0.1344, 175, 35), (2, 8): (0.1267, 175, 33), (6, 7): (0.192, 175, 50), (13, 14): (0.0447, 500, 62),
    (14, 23): (0.062, 500, 86), (16, 23): (0.0822, 500, 114), (19, 23): (0.0606, 500, 84),
}
MAX_ADDED = 3
SCALE = 3.0  # Fang and Hill's planning scenario: generation capacity and load x 3
# corridors of Fang and Hill's five optimal plans (Table III): the pool for the pre-screened candidate list
PUBLISHED = ("1-5", "2-8", "3-24", "6-10", "7-8", "10-12", "12-13", "14-16", "14-23", "15-21", "15-24", "16-17",
             "16-19", "17-18")


def case():
    from pypower.case24_ieee_rts import case24_ieee_rts
    return case24_ieee_rts()


def existing_circuits() -> Counter:
    """Circuits per (from, to) in the PYPOWER case (parallel branches counted)."""
    branch = case()["branch"]
    return Counter((int(min(f, t)), int(max(f, t))) for f, t in branch[:, :2])


def network(candidates: dict[str, int] | None = None, scale: float = SCALE, hubs: dict[str, tuple[int, float]] | None = None) -> Network:
    """RTS-24 at Fang and Hill's scenario (x ``scale``), with the given candidate set (default: all 41 corridors, up to
    3 circuits) and renewable hubs (bus, MW)."""
    c = case()
    count = existing_circuits()
    corridors = {f"{i}-{j}": (count[i, j], x, rating, cost) for (i, j), (x, rating, cost) in (EXISTING | NEW).items()}
    load = {int(b): scale * float(pd) for b, pd in zip(c["bus"][:, 0], c["bus"][:, 2]) if pd > 0}
    gen = {}
    for b, p_max, status in zip(c["gen"][:, 0], c["gen"][:, 8], c["gen"][:, 7]):
        if status > 0 and p_max > 0:
            gen[int(b)] = gen.get(int(b), 0.0) + scale * float(p_max)
    if candidates is None:
        candidates = {name: MAX_ADDED for name in corridors}
    return Network(tuple(int(b) for b in c["bus"][:, 0]), load, gen, corridors, candidates, hubs or {}, float(c["baseMVA"]))


def bus_zones(net: Network) -> dict[int, str]:
    """TSO zone whose profile each load bus follows: the 138 kV south (buses 1-10) alternates two zones, the 230 kV
    north the other two, so each half carries two distinct but realistic load shapes."""
    # shortcut: zones by voltage area only, no geography behind RTS-24; refine if load diversity matters in calibration
    from .demand import ZONES
    south, north = [b for b in net.load_mw if b <= 10], [b for b in net.load_mw if b > 10]
    return {b: ZONES[k % 2] for k, b in enumerate(south)} | {b: ZONES[2 + k % 2] for k, b in enumerate(north)}


def solar_cf(ghi):
    """Per-unit output of the solar hub from global horizontal irradiance (W/m2)."""
    import numpy as np
    # shortcut: GHI / 1,000 W/m2, no panel angle, temperature or inverter effects; use OEL's PV model if solar's
    # shape starts to matter in calibration
    return np.clip(np.asarray(ghi, dtype=float) / 1000.0, 0.0, 1.0)


# Calibration (25 Oct, data/case_b/rts24/): a transition scenario in which renewables replace thermal where it counts.
# South (138 kV, buses 1-10) retires 40% of its thermal for a solar hub at bus 2, north retires 10% for a wind hub at
# bus 21, each of twice the retired capacity. Unexpanded, about 17% of days fail; eps 0.10 / 0.05 / 0.01 need plans of
# cost 66 / 120 / 272 among the candidates (300-day enumeration), eps 0.01 for the winter peaks without wind or sun.
SOUTH_RETIRED, NORTH_RETIRED, SOLAR_BUS, WIND_BUS = 0.4, 0.1, 2, 21
# DC pre-screen (25 Oct): the eps 0.01 plan of a backward elimination in DC plus 11-13 (the greedy path's strongest
# step); 9-12 up to 2 circuits, the others yes/no -> 2^9 x 3 = 1,536 plans. Its campaign and the studies built on it
# (baselines, margin, loss, AC probes) are in data/case_b/rts24/.
CANDIDATES_DC = {"3-24": 1, "4-9": 1, "6-10": 1, "8-9": 1, "9-12": 2, "10-11": 1, "11-13": 1, "12-13": 1, "14-16": 1, "16-17": 1}
# The instance since 29 Oct, for the DC and the AC campaigns (data/case_b/rts24-864/): the same backward elimination
# run under AC (experiments/rts24/ac/backward_ac.py; notes/case_b_rts24_design.md, "AC pre-screen rule"); 4-9, 6-10 and
# 7-8 up to 2 circuits, the others yes/no -> 3^3 x 2^5 = 864 plans
CANDIDATES = {"4-9": 2, "6-10": 2, "7-8": 2, "9-12": 1, "10-11": 1, "14-16": 1, "16-17": 1, "17-18": 1}


def transition(candidates: dict[str, int] | None = None, scale: float = SCALE, south: float = SOUTH_RETIRED,
               north: float = NORTH_RETIRED) -> Network:
    """The calibrated RTS-24: Fang and Hill's network at load and generation x ``scale``, the south (buses 1-10) retiring
    a share ``south`` of its thermal capacity for a solar hub at bus 2 and the north a share ``north`` for a wind hub at
    bus 21, each of twice the retired capacity. Defaults: the x 3 scenario above; the native-load instance (28 Oct,
    notes/case_b_rts24_design.md) uses scale 1 with its own calibrated shares."""
    base = network(scale=scale)
    gen = {b: mw * (1 - (south if b <= 10 else north)) for b, mw in base.gen_max_mw.items()}
    solar = 2 * south * sum(mw for b, mw in base.gen_max_mw.items() if b <= 10)
    wind_mw = 2 * north * sum(mw for b, mw in base.gen_max_mw.items() if b > 10)
    return Network(base.buses, base.load_mw, gen, base.corridors, CANDIDATES if candidates is None else candidates,
                   {"wind": (WIND_BUS, wind_mw), "solar": (SOLAR_BUS, solar)}, base.base_mva)


def day_inputs(net: Network, seed: int, chunk: int, chunk_days: int = 500):
    """(dates, loads bus -> (days x 24) MW, hub availability -> (days x 24)) for a chunk of weather days and a load draw
    (seed * 10,000 + chunk, as Garver's pools)."""
    from . import demand, wind
    from .model import _weather
    w = _weather()
    days = slice(chunk * chunk_days, (chunk + 1) * chunk_days)
    temperature = w["temperature"].iloc[days]
    loads = demand.bus_loads(temperature, seed=seed * 10_000 + chunk, peaks=net.load_mw, zones=bus_zones(net))
    avail = {"wind": wind.capacity_factor(w["wind"].iloc[days].to_numpy()), "solar": solar_cf(w["ghi"].iloc[days].to_numpy())}
    return temperature.index, {b: f.to_numpy() for b, f in loads.items()}, avail


def _pool_job(out: str, seed: int, chunk: int, batch: int, size: int, days: int | None = None, candidates=None) -> str:
    import pandas as pd
    from pathlib import Path
    from . import garver, network as dispatch
    path = Path(out) / f"seed-{seed}" / f"chunk-{chunk:03d}" / f"batch-{batch:03d}.parquet"
    if path.exists():
        return str(path)
    net = transition(candidates)
    plans = garver.configurations(net.candidates)[batch * size:(batch + 1) * size]
    dates, loads, avail = day_inputs(net, seed, chunk)
    if days is not None:
        dates, loads, avail = dates[:days], {b: v[:days] for b, v in loads.items()}, {k: v[:days] for k, v in avail.items()}
    frames = [pd.DataFrame(dict(date=dates, seed=seed, config_index=batch * size + k, shed_ratio=dispatch.shed_ratio(net, p, loads, avail), **p))
              for k, p in enumerate(plans)]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pd.concat(frames, ignore_index=True).to_parquet(temporary, index=False)
    temporary.rename(path)  # a batch file exists only when complete
    return str(path)


def run_pool(out, seed: int, chunks, *, size: int = 64, workers: int = 10, shard=(0, 1), days: int | None = None,
             candidates=None) -> None:
    """Every candidate plan (``candidates``, default CANDIDATES) on the given chunks of weather days with load draw
    SEED (full coverage), in batches of SIZE plans; existing batch files are skipped; shard (i, n) runs every n-th job
    from i."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from . import garver
    batches = -(-len(garver.configurations(candidates or CANDIDATES)) // size)
    jobs = [(str(out), seed, c, b, size, days, candidates) for c in chunks for b in range(batches)][shard[0]::shard[1]]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for done in pool.map(_pool_job, *zip(*jobs)):
            print(done, flush=True)


# TPM uncertainty columns: 6-hour blocks of mean wind and solar availability and system demand (MWh); widths are the
# continuous columns' floors, about 1% of each column's range (demand blocks are about 10-50 GWh)
WIDTHS = (0.01,) * 8 + (300.0,) * 4


def day_summaries(seed: int, chunk: int):
    """u0 ... u11 per weather day of a chunk: 4 blocks each of wind, solar (mean p.u.) and system demand (MWh)."""
    import numpy as np
    import pandas as pd
    if (seed, chunk) not in _SUMMARIES:
        dates, loads, avail = day_inputs(transition(), seed, chunk)
        blocks = lambda x: x.reshape(len(x), 4, 6)
        values = np.column_stack([blocks(avail["wind"]).mean(axis=2), blocks(avail["solar"]).mean(axis=2),
                                  blocks(sum(loads.values())).sum(axis=2)])
        _SUMMARIES[seed, chunk] = pd.DataFrame(values, index=dates, columns=[f"u{i}" for i in range(values.shape[1])])
    return _SUMMARIES[seed, chunk]


_SUMMARIES: dict = {}


def load_pool(pool):
    """All (day, plan) rows of a full-coverage pool, with the failure label and the day's uncertainty columns."""
    import pandas as pd
    from pathlib import Path
    from . import garver
    frames = []
    for chunk_dir in sorted(Path(pool).glob("seed-*/chunk-*")):
        seed, chunk = int(chunk_dir.parent.name[5:]), int(chunk_dir.name[6:])
        frame = pd.concat(pd.read_parquet(f) for f in sorted(chunk_dir.glob("batch-*.parquet")))
        u = day_summaries(seed, chunk).loc[frame.date]
        frames.append(frame.assign(day=list(zip(frame.seed, frame.date)), **{c: u[c].to_numpy() for c in u.columns}))
    rows = pd.concat(frames, ignore_index=True)
    rows["failure"] = (rows.shed_ratio > garver.TAU).astype(float)
    return rows


def empirical_risk(rows, candidates=None):
    """Failure frequency per plan, in configurations(candidates) order (default CANDIDATES)."""
    from . import garver
    return rows.groupby("config_index").failure.mean().reindex(range(len(garver.configurations(candidates or CANDIDATES)))).to_numpy()


def fit_run(train_pool, val_pool, days: int, out, trial: int = 0, components: int = 128, conditional_weight: float = 0.0,
            candidates=None) -> dict:
    """TPM on DAYS days of the training pool (trial 0: the first days, t: a seed-t draw), checkpoint chosen on the
    validation pool's per-plan failure rate; writes model.pt, risk.csv, fit.json (instance "rts24")."""
    import json, time
    from pathlib import Path
    import pandas as pd
    import torch
    from . import garver, model
    out, cands = Path(out), candidates or CANDIDATES
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = load_pool(train_pool)
    rows = model.rows_tensor(train, model.training_days(train, days, trial), candidates=cands).to(device)
    started = time.perf_counter()
    fitted, best, history = model.fit(rows, empirical_risk(load_pool(val_pool), cands), components=components, uncertainty="6h",
                                      candidates=cands, widths=WIDTHS, conditional_weight=conditional_weight)
    out.mkdir(parents=True, exist_ok=True)
    plans = garver.configurations(cands)
    pd.DataFrame([{**p, "config_index": k, "tpm_p": r} for k, (p, r) in enumerate(zip(plans, model.conditional_risk(fitted, None, cands)))]
                 ).to_csv(out / "risk.csv", index=False)
    torch.save(fitted.state_dict(), out / "model.pt")
    meta = dict(instance="rts24", train_pool=str(train_pool), val_pool=str(val_pool), days=days, rows=len(rows), trial=trial,
                components=components, conditional_weight=conditional_weight, features="base", uncertainty="6h", widths=list(WIDTHS), device=device,
                fit_seconds=time.perf_counter() - started, selected=best, history=history)
    (out / "fit.json").write_text(json.dumps(meta, indent=1))
    return meta
