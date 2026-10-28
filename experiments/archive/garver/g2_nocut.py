"""G2 check (25 Oct): the probe's D = 11 and 15 MILPs (C = 128, 2,000 days) re-solved without the group cuts, to
measure what the cuts do at large D. Writes milp-nocut-eps*.json next to the probe's milp-eps*.json."""
import json
from pathlib import Path

from tpm_for_investment_planning.case_b.milp import solve

if __name__ == "__main__":
    for fit in ("data/case_b/g2/probe/g2-11/C128/days-2000/trial-0", "data/case_b/g2/probe/C128/days-2000/trial-0"):
        for eps in (0.01, 0.05, 0.10):
            path = Path(fit) / f"milp-nocut-eps{eps:g}.json"
            if not path.exists():
                r = solve(fit, eps, threads=4, cuts=False)
                path.write_text(json.dumps(r, indent=1))
                print(path, r["status"], round(r["solve_seconds"], 1), (r.get("milp") or {}).get("cost"), flush=True)
