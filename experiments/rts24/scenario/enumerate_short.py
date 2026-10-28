"""Check of the pre-screened list (25 Oct): the top 10 single-addition corridors (prescreen.csv) as yes/no projects,
all 1,024 plans on the pre-screen's 300 days. Does the list reach every eps, and do the eps optima differ?
First list (south 50%, top 10 single additions, yes/no) -> enumerate_short-south50.csv; current list below.
-> data/case_b/rts24/enumerate_short.csv"""
import itertools, multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling prescreen.py, also for spawned workers
import prescreen  # noqa: E402

from tpm_for_investment_planning.case_b import network  # noqa: E402

# 25 Oct, south 40%: the eps 0.01 plan of backward.py (cost 442) plus 11-13 (greedy's strongest step); 9-12 up to 2
LIST = ("3-24", "4-9", "6-10", "8-9", "9-12", "10-11", "11-13", "12-13", "14-16", "16-17")
LEVELS = {c: (2 if c == "9-12" else 1) for c in LIST}


def batch(plans):
    net = prescreen.scenario()
    loads, avail = prescreen.days(net)
    return [dict(**p, cost=net.cost(p), fail=float(np.mean(network.shed_ratio(net, p, loads, avail) > 0.01))) for p in plans]


if __name__ == "__main__":
    plans = [dict(zip(LIST, bits)) for bits in itertools.product(*(range(LEVELS[c] + 1) for c in LIST))]
    chunks = [plans[k::20] for k in range(20)]
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        out = pd.DataFrame([r for part in pool.map(batch, chunks) for r in part])
    out.to_csv("data/case_b/rts24/enumerate_short.csv", index=False)
    print(len(out), "plans; none:", out[out[list(LIST)].sum(axis=1) == 0].fail.item(), "| fail quantiles", out.fail.quantile([0, .1, .5, .9]).round(3).tolist())
    for eps in (0.01, 0.05, 0.10):
        ok = out[out.fail <= eps]
        if len(ok):
            best = ok.cost.min()
            print(f"eps={eps}: optimum cost {best}, {len(ok[ok.cost == best])} plan(s): {ok[ok.cost == best][list(LIST)].to_dict('records')}")
        else:
            print(f"eps={eps}: no plan in the list")
