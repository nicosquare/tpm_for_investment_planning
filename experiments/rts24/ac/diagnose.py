"""RTS-24 AC calibration, step 1 (28 Oct): why do AC OPF hours fail to converge? On a sample of the window probe's
day-plans with unconverged hours, every hour is re-solved under the base model and under calibration variants
(acopf.rts24_case options), recording convergence, the hour, and the hour's load relative to the design peak.
  diagnose.py N_SAMPLE WORKERS -> data/case_b/rts24/ac-probe/diagnose.csv (one row per day-plan, hour and variant)
"""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path("data/case_b/rts24/ac-probe")
VARIANTS = {"base": {}, "absorb": dict(absorb=True), "v0.90-1.10": dict(v_limits=(0.90, 1.10)),
            "absorb+v0.90-1.10": dict(absorb=True, v_limits=(0.90, 1.10))}


def job(args):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, garver, rts24
    index, position = args
    net = rts24.transition()
    plan = garver.configurations(rts24.CANDIDATES_DC)[index]
    dates, loads, avail = rts24.day_inputs(net, 0, position // 500)
    k = position % 500
    peak = sum(net.load_mw.values())
    rows = []
    for h in range(24):
        hour_loads = {b: v[k, h] for b, v in loads.items()}
        hubs = {n: mw * avail[n][k, h] for n, (_, mw) in net.hubs.items()}
        for name, options in VARIANTS.items():
            s = acopf.rts24_shed_mw(plan, hour_loads, hubs, solver="pips", **options)  # the PIPS diagnosis
            rows.append(dict(config_index=index, position=position, hour=h, load_share=sum(hour_loads.values()) / peak,
                             renewables_mw=sum(hubs.values()), variant=name, converged=s is not None,
                             shed_share=None if s is None else s / sum(hour_loads.values())))
    return rows


if __name__ == "__main__":
    n, workers = int(sys.argv[1]), int(sys.argv[2])
    w = pd.concat(pd.read_csv(f) for f in sorted(ROOT.glob("window-*.csv")))
    sample = w[w.unresolved_hours > 0].sample(n, random_state=0)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = [r for part in pool.map(job, list(zip(sample.config_index, sample.position))) for r in part]
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "diagnose.csv", index=False)
    base = out[out.variant == "base"]
    print("base: unconverged hours by load share quartile")
    print(base.assign(q=pd.qcut(base.load_share, 4)).groupby("q", observed=True).converged.agg(["mean", "size"]).round(3).to_string())
    print(base.groupby("hour").converged.mean().round(2).to_string())
    print(out.groupby("variant").converged.mean().round(3).to_string())
