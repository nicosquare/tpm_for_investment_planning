"""Plans whose AC verdict could change with more reference days (rule: notes/case_b_rts24_design.md, stages 3-4; global
protocol, 9 Nov): a returned plan with verdict "indistinguishable" goes to 1,000 days if it has fewer, then to 2,000 if
its upper bound is within 1 point of eps. Reads ac scores and the AC margin decisions of both transmission cases.
  extensions.py  -> prints, per case, the plans to extend to 1,000 and to 2,000 days
"""
import ast, glob

import pandas as pd

from tpm_for_investment_planning.case_a.evaluate import wilson
from tpm_for_investment_planning.case_b import garver, rts24


def listing(name, d):
    """d: returned decisions with plan, eps, days_ref (reference days), rate; prints the two lists."""
    d = d.dropna(subset=["plan"]).copy()
    d["hi"] = [wilson(int(round(p * n)), int(n))[1] for p, n in zip(d.rate, d.days_ref)]
    d["lo"] = [wilson(int(round(p * n)), int(n))[0] for p, n in zip(d.rate, d.days_ref)]
    near = d[(d.lo <= d.eps) & (d.hi > d.eps)]
    first = sorted(near[near.days_ref < 1000].plan.unique().tolist())
    second = sorted(near[(near.days_ref >= 1000) & (near.days_ref < 2000) & (near.hi <= near.eps + 0.01)].plan.unique().tolist())
    print(f"{name}: to 1,000 days {len(first)} plans {first}\n{name}: to 2,000 days {len(second)} plans {second}")


g = pd.read_csv("data/case_b/ac/eps_sweep_scores.csv", dtype={"plan": str})
g = g.rename(columns={"ac_days": "days_ref", "ac_p": "rate"})[["plan", "eps", "days_ref", "rate"]]
m = pd.read_csv("data/margin/b-ac.csv")
codes = m.plan.dropna().map(lambda t: "".join(c for c in str(t) if c.isdigit()))
ref = g.dropna(subset=["plan"]).drop_duplicates("plan").set_index("plan")
m = pd.DataFrame(dict(plan=codes, eps=m.loc[codes.index, "eps"])).join(ref[["days_ref", "rate"]], on="plan")
d = pd.read_csv("data/margin/b-dc-ac.csv").dropna(subset=["plan"])
d = pd.DataFrame(dict(plan=d.plan.map(lambda t: "".join(c for c in str(t) if c.isdigit())), eps=d.eps, days_ref=d.ref_days, rate=d.true_p))
listing("garver", pd.concat([g, m, d]))

r = pd.read_csv("data/case_b/rts24-864/ac/scores.csv").rename(columns={"ac_days": "days_ref", "ac_p": "rate"})[["plan", "eps", "days_ref", "rate"]]
m = pd.read_csv("data/margin/rts24-ac.csv").dropna(subset=["plan"])
plans = garver.configurations(rts24.CANDIDATES)
index = {tuple(int(p[c]) for c in rts24.CANDIDATES): i for i, p in enumerate(plans)}
per = pd.concat(pd.read_csv(f) for f in glob.glob("data/case_b/rts24-864/ac/truth/shard-*.csv")).drop_duplicates(["position", "config_index"])
per["failure"] = (per.ac_ratio > 0.01) | (per.unresolved_hours > 0)
per = per.groupby("config_index").failure.agg(["mean", "size"])
m["plan"] = [index[ast.literal_eval(t)] for t in m.plan]
m = m.assign(rate=per["mean"].reindex(m.plan).to_numpy(), days_ref=per["size"].reindex(m.plan).to_numpy())[["plan", "eps", "days_ref", "rate"]]
d = pd.read_csv("data/margin/rts24-864-dc-ac.csv").dropna(subset=["plan"])
d = pd.DataFrame(dict(plan=[index[ast.literal_eval(t)] for t in d.plan], eps=d.eps, days_ref=d.ref_days, rate=d.true_p))
listing("rts24", pd.concat([r, m, d]))
