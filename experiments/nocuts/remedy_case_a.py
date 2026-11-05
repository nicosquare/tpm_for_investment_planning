"""Do stricter numerics stop the uncut Case A MILP from missing the optimum? (5 Nov) The two solves that missed it
(debug_case_a.py), re-solved without group cuts under Gurobi settings forced on the model.
  remedy_case_a.py FIT_DIR EPS
"""
import sys

import gurobipy as gp

from tpm_for_investment_planning.case_a import milp as case_a

fit, eps = sys.argv[1], float(sys.argv[2])
SETTINGS = {"default": {}, "NumericFocus 3": dict(NumericFocus=3),
            "tolerances 1e-9": dict(FeasibilityTol=1e-9, IntFeasTol=1e-9, OptimalityTol=1e-9)}
real = gp.Model
for name, params in SETTINGS.items():
    for presolve in (0, -1):
        class Forced(real):
            def optimize(self, *a):
                self.Params.Presolve = presolve
                for k, v in params.items():
                    self.setParam(k, v)
                return super().optimize(*a)
        gp.Model = Forced
        r = case_a.solve(fit, eps, cuts=False)
        gp.Model = real
        m, e = r.get("milp") or {}, r["enumerated"] or {}
        print(f"{name:16s} presolve {presolve:2d}: cost {m.get('cost')} (model optimum {e.get('cost')}) "
              f"{'OK' if abs((m.get('cost') or 0) - (e.get('cost') or 0)) < 1e-3 else 'MISSED'} {r['solve_seconds']:.0f} s", flush=True)
