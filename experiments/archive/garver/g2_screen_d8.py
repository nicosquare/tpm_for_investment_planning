"""Does G2 at D = 8 have a cheaper optimum than G1's plans (cost 80 at eps 0.05 / 0.10, 110 at eps 0.01)? Truth of
every D = 8 plan costing less than 110 (251 of 65,536), cached with the probe's truth. -> data/case_b/g2/screen_d8.csv"""
from tpm_for_investment_planning.case_b import g2, garver

if __name__ == "__main__":
    candidates = garver.INSTANCES["g2-8"]
    plans = [p for p in garver.configurations(candidates) if garver.investment_cost(p) < 110]
    t = g2.truth("data/case_b/g2/truth/g2-8", plans, (0.01, 0.05, 0.10), workers=10)
    t.sort_values(["cost", "p"]).to_csv("data/case_b/g2/screen_d8.csv", index=False)
    for eps in (0.01, 0.05, 0.10):
        safe = t[t.hi <= eps]
        print(f"eps={eps}: cheapest plan safe with confidence: {safe.cost.min() if len(safe) else None};",
              f"cheapest with point estimate <= eps: {t[t.p <= eps].cost.min() if (t.p <= eps).any() else None}", flush=True)
