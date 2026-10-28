import logging, sys, warnings
from concurrent.futures import ProcessPoolExecutor
logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
from tpm_for_investment_planning.case_b import acopf, garver

PLANS = {"optimum eps0.05": {"4-6": 0, "2-6": 2, "3-5": 1, "2-5": 0, "5-6": 0},
         "optimum eps0.01": {"4-6": 1, "2-6": 2, "3-5": 1, "2-5": 0, "5-6": 0},
         "all circuits": dict(garver.CANDIDATES)}
HOURS = [(0.27, 0.0), (0.27, 400.0), (0.4, 200.0), (0.7, 0.0), (0.85, 100.0), (1.0, 0.0)]

def run(args):
    alpha, name, scale, wind = args
    loads = {b: scale * p for b, p in garver.LOAD_MW.items() if p > 0}
    s = acopf.shed_mw(PLANS[name], loads, wind, shunt_fraction=alpha)
    dc_short = max(0.0, sum(loads.values()) - (150 + 360 + garver.FIRM_MW6 + wind))
    return alpha, name, scale, wind, s, dc_short

if __name__ == "__main__":
    jobs = [(a, n, s, w) for a in (1.0, 1.5) for n in PLANS for s, w in HOURS]
    with ProcessPoolExecutor(10) as pool:
        for alpha, name, scale, wind, s, dc in pool.map(run, jobs):
            print(f"alpha {alpha:.1f} | {name:16s} | load {scale:.0%} wind {wind:3.0f} MW | AC shed {'n/c' if s is None else f'{s:6.1f}'} MW | DC capacity shortfall {dc:.0f}")
