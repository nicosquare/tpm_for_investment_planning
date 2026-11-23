"""Garver encoding sweep under the protocol (9 Nov): the max-only encoding and PWL with 3, 5, 9 and 17 points on the DC
campaign's fits at K = 1,000, trials 0-9, eps 0.01 / 0.05 / 0.10, with the re-time's solver settings (no group cuts,
NumericFocus 3, 3,600 s, 8 threads; PWL with the exact check, max-only scored as it is). The October sweep
(data/experiments/encoding/case_b) used older settings and stays.
  taskset -c CPUS python experiments/garver/encoding_protocol.py [OUT]
-> data/experiments/encoding/case_b-protocol/days-1000/trial-T/<encoding>-eps<eps>.json
"""
import json, os, sys
from pathlib import Path

from tpm_for_investment_planning.case_b.milp import solve
from tpm_for_investment_planning.encoding import POINTS

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/experiments/encoding/case_b-protocol")  # the cluster run: case_b-protocol-epyc
for t in range(10):
    fit = Path(f"data/case_b/campaign/days-1000/trial-{t}")
    for eps in (0.01, 0.05, 0.10):
        for encoding, points in [("max", 9)] + [("pwl", p) for p in POINTS]:
            path = OUT / f"days-1000/trial-{t}/{encoding}{points if encoding == 'pwl' else ''}-eps{eps:g}.json"
            if path.exists():
                continue
            r = solve(fit, eps, threads=8, time_limit=3600.0, encoding=encoding, points=points, cuts=False, numeric_focus=3)
            r["cpus"] = sorted(os.sched_getaffinity(0))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(r, indent=1, default=str))
            print(path, r["status"], round(r["solve_seconds"], 1), flush=True)
