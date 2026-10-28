"""Agreed rule (16 Oct): the smallest probed bus-6 firm capacity with
P(2x 2-6 + 3-5, cost 80) <= 0.045, some cost-110 plan <= 0.009, P(2x 4-6 + 2x 2-6 + 3-5, cost 140) <= 0.004,
and eps 0.05 / 0.01 / 0.005 -> optimal costs 80 / 110 / 140. Prints the firm MW or NONE."""
import pandas as pd

t = pd.read_csv("data/case_b/probe/retune_firm.csv", dtype={"plan": str})
for firm in sorted(t.firm.unique()):
    s = t[t.firm == firm]
    p = dict(zip(s.plan, s.p))
    optimum = {e: s[s.p <= e].cost.min() for e in (0.05, 0.01, 0.005)}
    ok = (p.get("02100", 1) <= 0.045 and s[s.cost == 110].p.min() <= 0.009 and p.get("22100", 1) <= 0.004
          and optimum == {0.05: 80.0, 0.01: 110.0, 0.005: 140.0})
    print(f"firm {firm:g}: cost-80 {p.get('02100'):.4f}, best cost-110 {s[s.cost == 110].p.min():.4f}, cost-140 {p.get('22100'):.4f}, optima {optimum} -> {'OK' if ok else 'no'}")
    if ok:
        print(f"CHOICE {firm:g}")
        break
else:
    print("CHOICE NONE")
