"""RTS-24 candidate pre-screen, second pass (25 Oct): greedy forward selection on the pre-screen's 300 days. From no
new lines, add at each step the one circuit (any of the 41 corridors, at most 3 per corridor) that most lowers the
failure share (tau 1%), ties by cost; stop at <= 0.5% or 14 steps. -> data/case_b/rts24/greedy.csv"""
import multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling prescreen.py, also for spawned workers
import prescreen  # noqa: E402

from tpm_for_investment_planning.case_b import network  # noqa: E402


def fail(plan):
    net = prescreen.scenario()
    loads, avail = prescreen.days(net)
    return float(np.mean(network.shed_ratio(net, plan, loads, avail) > 0.01))


if __name__ == "__main__":
    net, plan, rows = prescreen.scenario(), {}, []
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        current = fail(plan)
        for step in range(14):
            options = [c for c in net.corridors if plan.get(c, 0) < 3]
            trials = [plan | {c: plan.get(c, 0) + 1} for c in options]
            scores = list(pool.map(fail, trials))
            best = min(range(len(options)), key=lambda k: (scores[k], net.corridors[options[k]][3]))
            plan, current = trials[best], scores[best]
            rows.append(dict(step=step + 1, added=options[best], fail=current, cost=net.cost(plan), plan=dict(plan)))
            print(rows[-1], flush=True)
            if current <= 0.005:
                break
    pd.DataFrame(rows).to_csv("data/case_b/rts24/greedy.csv", index=False)
