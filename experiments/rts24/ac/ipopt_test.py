"""RTS-24 AC calibration, step 2 (28 Oct): Ipopt (acopf.shed_ipopt) on the hours of diagnose.py, same case data.
Agreement: shed of Ipopt vs PIPS on a sample of the hours PIPS solved; rescue: Ipopt on every hour PIPS did not solve.
  ipopt_test.py N_AGREE WORKERS -> data/case_b/rts24/ac-probe/ipopt_test.csv
"""
import logging, multiprocessing, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path("data/case_b/rts24/ac-probe")


def job(args):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, garver, rts24
    index, position, hour = args
    net = rts24.transition()
    plan = garver.configurations(rts24.CANDIDATES_DC)[index]
    dates, loads, avail = rts24.day_inputs(net, 0, position // 500)
    k = position % 500
    hour_loads = {b: v[k, hour] for b, v in loads.items()}
    hubs = {n: mw * avail[n][k, hour] for n, (_, mw) in net.hubs.items()}
    started = time.perf_counter()
    shed = acopf.shed_ipopt(acopf.rts24_case(plan, hour_loads, hubs), hour_loads)
    return dict(config_index=index, position=position, hour=hour, ipopt_shed=shed, ipopt_seconds=time.perf_counter() - started,
                load_mw=sum(hour_loads.values()))


if __name__ == "__main__":
    n_agree, workers = int(sys.argv[1]), int(sys.argv[2])
    d = pd.read_csv(ROOT / "diagnose.csv")
    base = d[d.variant == "base"]
    failed = base[~base.converged]
    agree = base[base.converged].sample(n_agree, random_state=0)
    hours = pd.concat([failed.assign(group="pips failed"), agree.assign(group="pips solved")])
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(job, list(zip(hours.config_index, hours.position, hours.hour)), chunksize=2))
    out = hours.reset_index(drop=True).join(pd.DataFrame(rows)[["ipopt_shed", "ipopt_seconds", "load_mw"]])
    out["pips_shed"] = out.shed_share * out.load_mw
    out.to_csv(ROOT / "ipopt_test.csv", index=False)
    out["ipopt_ok"] = out.ipopt_shed.notna()
    print(out.groupby("group").agg(n=("ipopt_ok", "size"), ipopt_converged=("ipopt_ok", "mean"), seconds=("ipopt_seconds", "median")).round(3).to_string())
    a = out[(out.group == "pips solved") & out.ipopt_ok]
    gap = (a.ipopt_shed - a.pips_shed).abs()
    print(f"agreement on PIPS-solved hours: |shed difference| median {gap.median():.3f} MW, max {gap.max():.2f} MW, "
          f"within 1 MW {(gap <= 1).mean():.3f}; failure-day relevant (shed > 1% of load) agree {((a.ipopt_shed > 0.01 * a.load_mw) == (a.pips_shed > 0.01 * a.load_mw)).mean():.3f}")
    f = out[(out.group == "pips failed") & out.ipopt_ok]
    print(f"PIPS-failed hours solved by Ipopt: {len(f)}; their shed > 1% of load: {(f.ipopt_shed > 0.01 * f.load_mw).mean():.3f}")
