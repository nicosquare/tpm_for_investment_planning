"""Exploration: Case B TPM variants on 2,000 training days (trial 0), scored against the reference.
Usage: tpm_explore.py RUN[,RUN...]  with RUN = K:selection:features. Writes data/case_b/tpm-explore/<run>/."""
import sys, json
import numpy as np, pandas as pd
from tpm_for_investment_planning.case_b import model as m, garver

ref = pd.read_csv("data/case_b/reference_summary.csv").sort_values("config_index").p.to_numpy()
cfg = garver.configurations(); plan = ["".join(str(v) for v in c.values()) for c in cfg]
cost = np.array([garver.investment_cost(c) for c in cfg])
for run in sys.argv[1].split(","):
    k, selection, features = run.split(":")
    out = f"data/case_b/tpm-explore/K{k}-{selection}-{features}"
    meta = m.fit_run("data/case_b/train-s10", "data/case_b/val-s20", 2000, out, 0, int(k), features, selection)
    risk = pd.read_csv(f"{out}/risk.csv").tpm_p.to_numpy()
    choice = {e: plan[np.flatnonzero(risk <= e)[np.argmin(cost[risk <= e])]] if (risk <= e).any() else None for e in (0.10, 0.05, 0.01)}
    row = dict(run=run, fit_s=round(meta["fit_seconds"]), mae=round(float(np.abs(risk - ref).mean()), 4),
               **{f"p_{s}": round(float(risk[plan.index(s)]), 4) for s in ("02100", "11100", "12100", "22100")},
               **{f"eps{e:g}": f"{c} (true {ref[plan.index(c)]:.4f})" if c else "none" for e, c in choice.items()})
    print(json.dumps(row), flush=True)
