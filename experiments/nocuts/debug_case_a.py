"""Why does the Case A MILP without group cuts (exact check only) miss the optimum in 1 of 540 solves? (5 Nov)
Replays one solve, records every lazy cut of the exact check and tests: (1) does any cut exclude a plan whose exact model
risk is <= eps (an invalid cut)? (2) is the model's optimum feasible for the MILP itself (PWL constraint at eps e^0.25),
checked by fixing the selectors to it? (3) presolve on / off.
  debug_case_a.py FIT_DIR EPS
"""
import itertools, json, math, sys

import numpy as np

from tpm_for_investment_planning import encoding
from tpm_for_investment_planning.case_a import milp as case_a

fit, eps = sys.argv[1], float(sys.argv[2])
cuts = []
original = case_a.exact_cut_callback


def recording(selectors, exact_risk, e):
    """The exact-check callback, also recording each certificate's groups."""
    callback, stats = original(selectors, exact_risk, e)
    separator_certify = None

    def wrapped(model, where):
        import gurobipy as gp
        if where == gp.GRB.Callback.MIPSOL:
            orders = tuple(int(np.argmax(model.cbGetSolution(z))) for z in selectors)
            before = stats["cuts"]
            callback(model, where)
            if stats["cuts"] > before:
                cuts.append(orders)
        else:
            callback(model, where)
    recording.risk = exact_risk
    return wrapped, stats


case_a.exact_cut_callback = recording
model, batteries, solars, (battery_cost, solar_cost) = case_a.load_fit(fit)
risk = case_a.conditional_risk(model, (len(batteries), len(solars)))
cost = battery_cost[:, None] + solar_cost[None, :]
best = np.unravel_index(np.where(risk <= eps, cost, np.inf).argmin(), cost.shape)
grid = np.array([(b, s) for b in range(len(batteries)) for s in range(len(solars))])
pwl = np.exp(case_a.evaluate_categorical_log_ratio(case_a.log_ratio_records(model, None, 9), grid)).reshape(risk.shape)
limit = eps * math.exp(encoding.PWL_MARGIN)
print(f"model optimum {batteries[best[0]]} {solars[best[1]]} cost {cost[best]:.0f} exact {risk[best]:.5f} pwl {pwl[best]:.5f} "
      f"(PWL limit {limit:.5f}: {'accepted' if pwl[best] <= limit else 'REJECTED by the PWL constraint'})")

# (1) every incumbent the exact check cut off, and the group the cut excludes (re-certified)
from tpm.categorical_gurobi import CategoricalGroupSeparator
separator = CategoricalGroupSeparator(lambda o: np.log(risk[np.asarray(o)[:, 0], np.asarray(o)[:, 1]]),
                                      [list(range(len(batteries))), list(range(len(solars)))],
                                      lambda o: np.ones(len(o), dtype=bool), math.log(eps))
for presolve in (0, -1):
    cuts.clear()
    import gurobipy as gp
    real_model = gp.Model

    class Presolved(real_model):  # the solver sets Presolve 0 itself on this branch; force the value under test
        def optimize(self, *a):
            self.Params.Presolve = presolve
            return super().optimize(*a)
    gp.Model = Presolved
    r = case_a.solve(fit, eps, cuts=False)
    gp.Model = real_model
    m = r.get("milp") or {}
    print(f"\npresolve {presolve}: status {r['status']} cost {m.get('cost')} {m.get('battery_option_id')} {m.get('solar_option_id')} "
          f"exact cuts {r['exact_cuts']}")
    invalid = 0
    for orders in cuts:
        cert = separator.certify(orders)
        members = list(itertools.product(*cert["groups"]))
        low = [o for o in members if risk[o] <= eps]
        invalid += bool(low)
        if best in members or low:
            print(f"  cut at {orders}: group {len(members)} plans, contains optimum {best in members}, plans <= eps {len(low)}")
    print(f"  {len(cuts)} lazy cuts, {invalid} exclude a plan with exact risk <= eps")

# (3) the model's optimum fixed in the MILP (no callback): is it feasible for the encoding Gurobi solves?
import gurobipy as gp
real_model, built = gp.Model, []


class Capture(real_model):
    def optimize(self, *a):
        built.append(self)
        return super().optimize(*a)


gp.Model = Capture
case_a.solve(fit, eps, cuts=False, exact=False)  # same encoding (PWL at eps when exact=False), so attach the limit explicitly below
gp.Model = real_model
for exact_limit in (True,):
    case_a.exact_cut_callback = original
    gp.Model = Capture
    built.clear()
    r = case_a.solve(fit, eps, cuts=False)
    gp.Model = real_model
    m = built[-1]
    for k, v in enumerate(m.getVars()):
        if v.VarName == f"battery_{best[0]}" or v.VarName == f"solar_{best[1]}":
            v.LB = 1
    m.Params.LazyConstraints = 0
    m.optimize()
    print(f"\noptimum fixed (PWL at eps e^0.25, no callback): status {m.Status} objective {m.ObjVal if m.SolCount else None}")
    for tol in (1e-9,):
        m.Params.FeasibilityTol, m.Params.IntFeasTol = tol, tol
        m.reset(); m.optimize()
        print(f"  with FeasibilityTol / IntFeasTol {tol}: status {m.Status} objective {m.ObjVal if m.SolCount else None}")
