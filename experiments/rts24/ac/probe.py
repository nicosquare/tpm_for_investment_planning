"""Superseded (28 Oct): run before the model fix in acopf.rts24_case (cable reactors, installed capacitors).
RTS-24 under AC, step 1 (28 Oct): AC OPF per (plan, day) of the calibrated RTS-24 (acopf.rts24_case). Run from the
repo root: experiments/rts24/ac/probe.py STAGE.
  time               one truth day for no expansion and for all candidates: seconds per day-plan, unresolved hours
  window SHARD N     AC failure-day rate of the DC risk-cost frontier plans on 200 truth days (load draw 0)
                     -> data/case_b/rts24/ac-probe/window-reactor-SHARD.csv (Ipopt, grid-code hubs, bus-6 reactor
                     unscaled; earlier runs: window-SHARD.csv PIPS, window-ipopt-SHARD.csv Ipopt without hub Q,
                     window-gridcode-SHARD.csv with hub Q and the reactor wrongly scaled x3)
  attribute N W      for N day-plans that fail under AC but not under DC (window-reactor), every shedding hour's binding
                     constraints: buses at a voltage limit, lines at their rating -> ac-probe/attribute-reactor.csv
"""
import logging, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/case_b/rts24")
TAU = 0.01


def day_ratio(plan, loads, avail, k, net):
    from tpm_for_investment_planning.case_b import acopf
    shed, unresolved = 0.0, 0
    for h in range(24):
        s = acopf.rts24_shed_mw(plan, {b: v[k, h] for b, v in loads.items()}, {n: mw * avail[n][k, h] for n, (_, mw) in net.hubs.items()})
        unresolved += s is None
        shed += s or 0.0
    return shed / sum(v[k].sum() for v in loads.values()), unresolved


def job(args):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import garver, rts24
    index, position = args
    net = rts24.transition()
    plan = garver.configurations(rts24.CANDIDATES_DC)[index]
    dates, loads, avail = rts24.day_inputs(net, 0, position // 500)
    started = time.perf_counter()
    ratio, unresolved = day_ratio(plan, loads, avail, position % 500, net)
    return dict(config_index=index, position=position, date=dates[position % 500], ac_ratio=ratio, unresolved_hours=unresolved,
                seconds=time.perf_counter() - started)


def attribute(args):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, garver, rts24
    index, position = args
    net = rts24.transition()
    plan = garver.configurations(rts24.CANDIDATES_DC)[index]
    dates, loads, avail = rts24.day_inputs(net, 0, position // 500)
    k = position % 500
    rows = []
    for h in range(24):
        hour_loads = {b: v[k, h] for b, v in loads.items()}
        r = acopf.shed_ipopt(acopf.rts24_case(plan, hour_loads, {n: mw * avail[n][k, h] for n, (_, mw) in net.hubs.items()}),
                             hour_loads, details=True)
        if r and r["shed"] > 1e-3:
            rows.append(dict(config_index=index, position=position, hour=h, shed_mw=r["shed"], v_low=" ".join(map(str, r["v_low"])),
                             v_high=" ".join(map(str, r["v_high"])), saturated=" ".join(r["saturated"])))
    return rows


if __name__ == "__main__":
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    stage = sys.argv[1]
    if stage == "time":
        from tpm_for_investment_planning.case_b import garver, rts24
        plans = garver.configurations(rts24.CANDIDATES_DC)
        for index in (0, len(plans) - 1):
            r = job((index, 17))
            print(plans[index], r, flush=True)
    elif stage == "attribute":
        import glob
        n, workers = int(sys.argv[2]), int(sys.argv[3])
        w = pd.concat(pd.read_csv(f) for f in sorted((ROOT / "ac-probe").glob("window-reactor-*.csv")))
        dc = pd.concat(pd.read_parquet(f, columns=["date", "config_index", "shed_ratio"]) for f in glob.glob(str(ROOT / "truth-s0/seed-0/chunk-*/batch-*.parquet")))
        dc["date"], w["date"] = pd.to_datetime(dc.date), pd.to_datetime(w.date)
        w = w.merge(dc, on=["date", "config_index"], how="left")
        only_ac = w[(w.ac_ratio > TAU) & (w.shed_ratio <= TAU)]
        only_ac = only_ac.sample(min(n, len(only_ac)), random_state=0)
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = [r for part in pool.map(attribute, list(zip(only_ac.config_index, only_ac.position))) for r in part]
        out = pd.DataFrame(rows)
        out.to_csv(ROOT / "ac-probe/attribute-reactor.csv", index=False)
        print(f"{len(only_ac)} AC-only failure days, {len(out)} shedding hours")
        print("hours with: low voltage", round((out.v_low != "").mean(), 3), "| high voltage", round((out.v_high != "").mean(), 3),
              "| a saturated line", round((out.saturated != "").mean(), 3))
        print("most frequent saturated lines:", out.saturated.str.split().explode().value_counts().head(8).to_dict())
        print("most frequent low-voltage buses:", out.v_low.str.split().explode().value_counts().head(8).to_dict())
    elif stage == "window":
        shard, n = int(sys.argv[2]), int(sys.argv[3])
        truth = pd.read_csv(ROOT / "truth_summary.csv").sort_values("cost")
        frontier = truth[truth.p < truth.p.cummin().shift(fill_value=1.0)].config_index.tolist()  # DC risk-cost frontier
        days = np.random.default_rng(0).permutation(6938)[:200]
        jobs = [(i, int(d)) for i in frontier for d in days][shard::n]
        out = ROOT / "ac-probe"; out.mkdir(exist_ok=True)
        print(f"{len(frontier)} frontier plans, {len(jobs)} day-plans in shard {shard}", flush=True)
        rows = []
        with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
            for k, r in enumerate(pool.map(job, jobs, chunksize=2)):
                rows.append(r)
                if k % 100 == 0:
                    pd.DataFrame(rows).to_csv(out / f"window-reactor-{shard}.csv", index=False)
                    print(f"{k}/{len(jobs)}", flush=True)
        pd.DataFrame(rows).to_csv(out / f"window-reactor-{shard}.csv", index=False)
