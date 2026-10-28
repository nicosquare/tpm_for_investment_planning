"""G2 pools (notes/case_b_g2_design.md), DC: per D, a training pool of 5,000 weather days x 32 sampled plans (load
draw 10, as G1's training pool) and a validation panel of 200 plans on 1,000 days (load draw 20).
Run from the g2 worktree: taskset -c 0-9 uv run python data/case_b/g2/pools.py"""
from tpm_for_investment_planning.case_b import g2, garver

if __name__ == "__main__":
    for d in (5, 8, 11, 15):
        instance = f"g2-{d}"
        g2.run_pool(f"data/case_b/g2/{instance}/train-s10", instance, 10, 5000, plans_per_day=32)
        g2.run_pool(f"data/case_b/g2/{instance}/panel-s20", instance, 20, 1000, fixed=g2.panel(garver.INSTANCES[instance]))
        print(f"{instance} pools done", flush=True)
