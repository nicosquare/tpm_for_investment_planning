"""First RTS-24 TPM fits (25 Oct): trial 0 at 100 and 1,000 days (C = 128), MILPs with cuts at the three eps, and the
returned plans against the validation pool's per-plan failure rate (provisional, until the truth pool is done)."""
import json, sys
from pathlib import Path

import pandas as pd

from tpm_for_investment_planning.case_b import garver, rts24
from tpm_for_investment_planning.case_b.milp import solve

ROOT = Path("data/case_b/rts24")

if __name__ == "__main__":
    if sys.argv[1] == "fit":
        k = int(sys.argv[2])
        out = ROOT / f"tpm/days-{k}/trial-0"
        if not (out / "fit.json").exists():
            meta = rts24.fit_run(ROOT / "train-s10", ROOT / "val-s20", k, out)
            print(out, meta["selected"], round(meta["fit_seconds"]), flush=True)
    else:
        val = rts24.empirical_risk(rts24.load_pool(ROOT / "val-s20"))
        plans, net = garver.configurations(rts24.CANDIDATES), rts24.transition()
        cost = pd.Series([net.cost(p) for p in plans])
        rows = []
        for fit in sorted(ROOT.glob("tpm/days-*/trial-0/fit.json")):
            risk = pd.read_csv(fit.parent / "risk.csv").tpm_p.to_numpy()
            mae = float(abs(risk - val).mean())
            for eps in (0.01, 0.05, 0.10):
                r = solve(fit.parent, eps, threads=3, cuts=True)
                (fit.parent / f"milp-eps{eps:g}.json").write_text(json.dumps(r, indent=1))
                plan = (r.get("milp") or {}).get("plan")
                k = plans.index(plan) if plan else None
                best = cost[val <= eps].min()
                rows.append(dict(days=json.loads(fit.read_text())["days"], eps=eps, mae=round(mae, 4), status=r["status"],
                                 seconds=round(r["solve_seconds"], 1), binaries=r["size"]["binaries"], cost=r["milp"]["cost"] if plan else None,
                                 model_p=r["milp"]["exact_p"] if plan else None, val_p=val[k] if plan else None, val_optimum_cost=best))
        print(pd.DataFrame(rows).round(4).to_string(), flush=True)
