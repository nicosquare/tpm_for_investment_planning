"""Joint transmission and reactive planning on the x3 RTS-24 (28 Oct; rules in notes/case_b_rts24_design.md, "Joint
transmission and reactive planning"). Run from the repo root.
  bound WORKERS   gate 1: the all-projects plan with unlimited reactive power at every bus, on the window probe's
                  200 days -> data/case_b/rts24/ac-probe/reactive-bound.csv
  sites WORKERS   device sites: buses at a voltage limit in the shedding hours of the unexpanded and all-projects
                  plans on 100 calibration days -> ac-probe/reactive-sites.csv
  extend WORKERS  the all-projects plan with 6-10 at 2 added circuits and 7-8 at +1 / +2 (the corridors the AC
                  literature builds), with the 100 Mvar capacitors and with unlimited reactive power
                  -> ac-probe/reactive-extend.csv
  diagnose WORKERS  the 6-10 cable reactors: the diagnostic variants -> ac-probe/reactive-diagnose.csv
  check WORKERS [MVAR]  checks 2-3: the DC frontier plans with every site built (MVAR each, default 100), on the
                  window probe's 200 days -> ac-probe/reactive-check.csv (100 Mvar) or reactive-check-MVAR.csv
"""
import logging, multiprocessing, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, TAU, PLAN, UNLIMITED = Path("data/case_b/rts24"), 0.01, 1535, 1e4
LOAD_BUSES = (3, 4, 5, 6, 8, 9, 10, 11, 12, 17, 19, 20, 24)  # no generator or condenser
SHARE, MAX_SITES, SIZE = 0.05, 5, 100.0  # check: SIZE from the command line (amendment, 28 Oct: 300)


def reactive_sources(ppc, q_range):
    """Add a reactive-only source per bus: q_range maps bus -> (q_min, q_max) Mvar."""
    extra = np.zeros((len(q_range), 21))
    for row, (b, (lo, hi)) in zip(extra, q_range.items()):
        row[0], row[3], row[4], row[5], row[6], row[7] = b, hi, lo, 1.0, ppc["baseMVA"], 1
    ppc["gen"] = np.vstack([ppc["gen"], extra])
    ppc["gencost"] = np.vstack([ppc["gencost"], np.tile([2, 0, 0, 2, 0, 0], (len(extra), 1))])
    return ppc


def day(plan_index, position, q_range, hours_out=False, extra=None, cable_reactors=False):
    logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
    from tpm_for_investment_planning.case_b import acopf, garver, rts24
    net = rts24.transition()
    plan = garver.configurations(rts24.CANDIDATES_DC)[plan_index] | (extra or {})
    dates, loads, avail = rts24.day_inputs(net, 0, position // 500)
    k = position % 500
    shed, unresolved, saturated, hours = 0.0, 0, set(), []
    for h in range(24):
        hour = {b: v[k, h] for b, v in loads.items()}
        ppc = acopf.rts24_case(plan, hour, {n: mw * avail[n][k, h] for n, (_, mw) in net.hubs.items()}, capacitors={})
        if not cable_reactors:  # as before the model fix (28 Oct): added 6-10 cables without their reactor
            ppc["bus"][ppc["bus"][:, 0] == 6, 5] += acopf.CABLE_REACTOR_MVAR * plan.get("6-10", 0)
        r = acopf.shed_ipopt(reactive_sources(ppc, q_range), hour, details=True)
        unresolved += r is None
        if r:
            shed += r["shed"]
            if r["shed"] > 1e-3:
                saturated |= set(r["saturated"])
                hours.append(dict(config_index=plan_index, position=position, hour=h, shed_mw=r["shed"],
                                  v_low=" ".join(map(str, r["v_low"])), v_high=" ".join(map(str, r["v_high"]))))
    if hours_out:
        return hours
    return dict(config_index=plan_index, position=position, date=dates[k], ac_ratio=shed / sum(v[k].sum() for v in loads.values()),
                unresolved_hours=unresolved, saturated=" ".join(sorted(saturated)))


def bound(position):
    return day(PLAN, position, {b: (-UNLIMITED, UNLIMITED) for b in range(1, 25)})


def site_hours(args):
    return day(*args, {}, hours_out=True)


def checked(args):
    plan_index, position, q_range = args
    return day(plan_index, position, q_range)


def sites(size=SIZE):
    s = pd.read_csv(ROOT / "ac-probe/reactive-sites.csv").fillna("")
    rows = []
    for b in LOAD_BUSES:
        low, high = s.v_low.str.split().apply(lambda x: str(b) in x).mean(), s.v_high.str.split().apply(lambda x: str(b) in x).mean()
        rows.append((max(low, high), b, size if low >= high else -size))
    chosen = sorted((r for r in rows if r[0] >= SHARE), reverse=True)[:MAX_SITES]
    return {b: (min(0.0, q), max(0.0, q)) for _, b, q in chosen}, rows


VARIANTS = {"7-8 +1, caps": ({"6-10": 2, "7-8": 1}, "caps"), "7-8 +2, caps": ({"6-10": 2, "7-8": 2}, "caps"),
            "7-8 +2, unlimited": ({"6-10": 2, "7-8": 2}, "unlimited"),
            "6-10 +2, 7-8 +2, caps, cable reactors": ({"6-10": 2, "7-8": 2}, "caps+reactors"),
            "6-10 +1, 7-8 +2, caps": ({"6-10": 1, "7-8": 2}, "caps"),
            "plan 1535, caps, cable reactors": ({}, "caps+reactors")}
DIAGNOSTIC = list(VARIANTS)[3:]


def extended(args):
    name, position = args
    extra, support = VARIANTS[name]
    q = sites()[0] if support.startswith("caps") else {b: (-UNLIMITED, UNLIMITED) for b in range(1, 25)}
    return day(PLAN, position, q, extra=extra, cable_reactors=support.endswith("reactors")) | dict(variant=name)


def frontier():
    truth = pd.read_csv(ROOT / "truth_summary.csv").sort_values("cost")
    return truth[truth.p < truth.p.cummin().shift(fill_value=1.0)].config_index.tolist()


WINDOW_DAYS = [int(d) for d in np.random.default_rng(0).permutation(6938)[:200]]
CALIBRATION_DAYS = [int(d) for d in np.random.default_rng(0).permutation(6938)[200:300]]

if __name__ == "__main__":
    stage, workers = sys.argv[1], int(sys.argv[2])
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    if stage == "bound":
        out = pd.DataFrame(pool.map(bound, WINDOW_DAYS, chunksize=2))
        out.to_csv(ROOT / "ac-probe/reactive-bound.csv", index=False)
        fail = (out.ac_ratio > TAU) | (out.unresolved_hours > 0)
        print(f"all-projects plan, unlimited reactive power at every bus: AC failure-day rate {fail.mean():.3f} "
              f"(DC 0.005; gate: <= 0.025), unresolved days {(out.unresolved_hours > 0).sum()}")
        print("lines at rating in failing days:", out[fail].saturated.str.split().explode().value_counts().head(8).to_dict())
    elif stage == "sites":
        jobs = [(p, d) for p in (0, PLAN) for d in CALIBRATION_DAYS]
        out = pd.DataFrame([h for part in pool.map(site_hours, jobs, chunksize=2) for h in part])
        out.to_csv(ROOT / "ac-probe/reactive-sites.csv", index=False)
        chosen, rows = sites()
        print(f"{len(out)} shedding hours ({(out.config_index == 0).sum()} unexpanded, {(out.config_index == PLAN).sum()} all projects)")
        print("share of shedding hours at a voltage limit, load buses:", {b: round(s, 3) for s, b, _ in sorted(rows, reverse=True)})
        print("sites (bus: Mvar range):", chosen)
    elif stage in ("extend", "diagnose"):
        names = DIAGNOSTIC if stage == "diagnose" else list(VARIANTS)[:3]
        out = pd.DataFrame(pool.map(extended, [(v, d) for v in names for d in WINDOW_DAYS], chunksize=2))
        out.to_csv(ROOT / f"ac-probe/reactive-{stage}.csv", index=False)
        out["fail"] = (out.ac_ratio > TAU) | (out.unresolved_hours > 0)
        print(out.groupby("variant").agg(fail=("fail", "mean"), unresolved=("unresolved_hours", "sum")).to_string())
        print("lines at rating in failing days:", out[out.fail].groupby("variant").saturated.apply(
            lambda s: s.str.split().explode().value_counts().head(6).to_dict()).to_dict())
    elif stage == "check":
        size = float(sys.argv[3]) if len(sys.argv) > 3 else SIZE
        chosen, _ = sites(size)
        jobs = [(p, d) for p in frontier() for d in WINDOW_DAYS]
        print("sites:", chosen, f"| {len(jobs)} day-plans", flush=True)
        pd.DataFrame(pool.map(checked, [(p, d, chosen) for p, d in jobs], chunksize=2)).to_csv(
            ROOT / ("ac-probe/reactive-check.csv" if size == SIZE else f"ac-probe/reactive-check-{size:.0f}.csv"), index=False)
    pool.shutdown()
