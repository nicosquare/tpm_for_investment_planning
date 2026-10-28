"""RTS-24 budget probe (26 Oct): capacity (C 128 / 512), data (1,000 / 2,000 days) and a longer training schedule,
trial 0, scored against the exact truth (all 6,938 days, load draw 0). Stages: fit NAME C DAYS UPDATES | score.
-> data/case_b/rts24/probe/<name>/ and probe/summary.csv"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_a.model import TRAINING
from tpm_for_investment_planning.case_b import garver, model, rts24
from tpm_for_investment_planning.case_b.milp import solve

ROOT = Path("data/case_b/rts24")

if __name__ == "__main__":
    if sys.argv[1] == "fit":
        name, c, days, updates = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        out = ROOT / f"probe/{name}/trial-0"
        if not (out / "fit.json").exists():
            original = model.fit
            policy = TRAINING | {"updates": updates}  # a longer schedule; same objective
            model.fit = lambda *a, **k: original(*a, **k, policy=policy)
            meta = rts24.fit_run(ROOT / "train-s10", ROOT / "val-s20", days, out, components=c)
            print(name, meta["selected"], round(meta["fit_seconds"]), flush=True)
    else:
        truth = rts24.load_pool(ROOT / "truth-s0").groupby("config_index").failure.mean().reindex(range(1536)).to_numpy()
        np.save(ROOT / "truth_p.npy", truth)
        plans, net = garver.configurations(rts24.CANDIDATES), rts24.transition()
        cost = np.array([net.cost(p) for p in plans])
        rows = []
        for fit in sorted(ROOT.glob("probe/*/trial-0/fit.json")) + sorted(ROOT.glob("tpm/days-*/trial-0/fit.json")):
            risk = pd.read_csv(fit.parent / "risk.csv").tpm_p.to_numpy()
            for eps in (0.01, 0.05, 0.10):
                path = fit.parent / f"milp-eps{eps:g}.json"
                r = json.loads(path.read_text()) if path.exists() else solve(fit.parent, eps, threads=3, cuts=True)
                path.write_text(json.dumps(r, indent=1))
                plan = (r.get("milp") or {}).get("plan")
                k = plans.index(plan) if plan else None
                rows.append(dict(fit=str(fit.parent.relative_to(ROOT)), eps=eps, mae=round(float(abs(risk - truth).mean()), 4),
                                 status=r["status"], seconds=round(r["solve_seconds"], 1), cost=cost[k] if plan else None,
                                 true_p=truth[k] if plan else None, optimum_cost=cost[truth <= eps].min()))
        out = pd.DataFrame(rows)
        out.to_csv(ROOT / "probe/summary.csv", index=False)
        print(out.round(4).to_string(), flush=True)
