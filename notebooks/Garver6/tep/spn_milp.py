"""The SPN inside the planning MILP: the log-space encodings SPN-Max and SPN-Piecewise of [CTN+26], and the
chance-constrained plan that uses them.

    from tep import spn_milp
    v, size, info = spn_milp.root_value(model, "101", method="max")        # MILP value of log TPM(plan, y=1), to verify
    r = spn_milp.plan(model, eps=0.05, method="max")                       # min investment s.t. P(adequate | plan) >= 1 - eps
    spn_milp.eps_sweep(model, p_emp)                                       # the plan for a grid of eps, next to enumeration
    p = spn_milp.approx_conditional(model, method="piecewise", segments=5) # the same approximation evaluated directly

The idea: the decision bits x are MILP variables; for every node of the circuit a continuous variable o_n stands for its
log-output under the evidence (x chosen by the optimiser, y = 1, hours marginalised). Leaves on decision bits are linear
in x, product nodes are sums, and sum nodes (a log of a sum of exponentials) are the one non-linear piece:
  - SPN-Max replaces log sum_a exp(z_a) by max_a z_a with one binary per child (eq. 18-20), a LOWER bound off by at
    most log(number of children);
  - SPN-Piecewise keeps the max and adds the correction log sum_a exp(z_a - max) with piecewise-linear exp and log.
The chance constraint is then one row: o_root >= log(1 - eps) + log p_X(x).
Sub-circuits that do not involve x are evaluated exactly and inserted as constants ("constant folding").
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import gurobipy as gp
import numpy as np
import pandas as pd
import scipy.sparse as sps
from gurobipy import GRB

from . import paper2_mmv16 as paper
from . import scenarios as sc
from . import solver
from . import spn as spnlib
from .spn import Leaf, Product, Sum, log_eval, nodes_of, layout_of


class MB:
    """A tiny model builder (variables with bounds / cost / integrality, rows lo <= a.x <= hi) that is handed to Gurobi
    in one go. Keeping the pieces as plain lists makes the SPN encoder easy to read and lets the SPN rows be combined
    with power-flow rows in one model."""

    def __init__(self):
        self.names, self.lb, self.ub, self.cost, self.integ = [], [], [], [], []
        self.rows, self.rlo, self.rhi = [], [], []

    def var(self, name, lo=-np.inf, hi=np.inf, c=0.0, is_int=0):
        self.names.append(name)
        self.lb.append(lo)
        self.ub.append(hi)
        self.cost.append(c)
        self.integ.append(is_int)
        return len(self.names) - 1

    def add(self, coefs, lo, hi):
        """coefs: {variable index: coefficient}; lo == hi gives an equality."""
        self.rows.append(dict(coefs))
        self.rlo.append(lo)
        self.rhi.append(hi)

    @property
    def size(self):
        return dict(variables=len(self.names), binaries=int(sum(self.integ)), rows=len(self.rows))

    def solve(self, time_limit=None):
        n = len(self.names)
        lb = np.array([-GRB.INFINITY if v == -np.inf else v for v in self.lb], float)
        ub = np.array([GRB.INFINITY if v == np.inf else v for v in self.ub], float)
        vtype = np.where(np.array(self.integ) > 0, GRB.INTEGER, GRB.CONTINUOUS)
        A = sps.lil_matrix((len(self.rows), n))
        for r, coefs in enumerate(self.rows):
            for k, v in coefs.items():
                A[r, k] += v
        A = A.tocsr()
        lo, hi = np.array(self.rlo, float), np.array(self.rhi, float)
        t0 = time.time()
        try:
            m = solver.new_model("spn")
            x = m.addMVar(n, lb=lb, ub=ub, obj=np.array(self.cost, float), vtype=vtype)
            eq = lo == hi
            le = ~eq & np.isfinite(hi)
            ge = ~eq & np.isfinite(lo)
            if eq.any():
                m.addMConstr(A[eq], x, "=", lo[eq])
            if le.any():
                m.addMConstr(A[le], x, "<", hi[le])
            if ge.any():
                m.addMConstr(A[ge], x, ">", lo[ge])
            m.Params.DualReductions = 0
            m.Params.NumericFocus = 3          # piecewise rows have coefficients down to 0.001
            if time_limit:
                m.Params.TimeLimit = time_limit
            m.optimize()
            if m.Status == GRB.INFEASIBLE and vtype.any():   # cross-check an "infeasible" MIP without presolve
                m.Params.Presolve = 0
                m.optimize()
            status = {GRB.OPTIMAL: "optimal", GRB.INFEASIBLE: "infeasible"}.get(m.Status, f"gurobi status {m.Status}")
            xv, fun = (x.X, m.ObjVal) if m.SolCount else (None, None)
        except gp.GurobiError as err:
            status, xv, fun = f"not solved: {err}", None, None
        return SimpleNamespace(status=status, x=xv, fun=fun, seconds=time.time() - t0, size=self.size)


# ------------------------------------------------------------------ the encoder
def interval_bounds(root, x_vars, evidence, marg):
    """[lo, hi] of the log-output of every node over all values of the decision bits (for the big-M constants)."""
    B = {}
    for n in nodes_of(root):
        if isinstance(n, Leaf):
            if marg[n.var]:
                B[n.id] = (0.0, 0.0)
            elif n.var in x_vars:
                vals = [float(n.logp(np.array([v]), False)[0]) for v in (0.0, 1.0)]
                B[n.id] = (min(vals), max(vals))
            else:
                v = float(n.logp(np.array([evidence[n.var]]), False)[0])
                B[n.id] = (v, v)
        elif isinstance(n, Product):
            B[n.id] = (sum(B[c.id][0] for c in n.children), sum(B[c.id][1] for c in n.children))
        else:
            z = [(B[c.id][0] + np.log(w), B[c.id][1] + np.log(w)) for c, w in zip(n.children, n.weights)]
            B[n.id] = (max(l for l, _ in z), max(h for _, h in z) + np.log(len(z)))
    return B


def add_pwl(mb, x_idx, xs, ys, tag):
    """y = piecewise-linear interpolation of the points (xs, ys) at x, in the convex-combination form with one binary per
    segment. Returns the index of y."""
    k = len(xs) - 1
    lam = [mb.var((tag, "lam", i), 0.0, 1.0) for i in range(k + 1)]
    seg = [mb.var((tag, "seg", i), 0, 1, is_int=1) for i in range(k)]
    y = mb.var((tag, "y"), float(min(ys)), float(max(ys)))
    mb.add({l: 1.0 for l in lam}, 1.0, 1.0)
    mb.add({**{l: float(v) for l, v in zip(lam, xs)}, x_idx: -1.0}, 0.0, 0.0)
    mb.add({**{l: float(v) for l, v in zip(lam, ys)}, y: -1.0}, 0.0, 0.0)
    mb.add({s: 1.0 for s in seg}, 1.0, 1.0)
    for i in range(k + 1):                                   # lambda_i may be positive only if an adjacent segment is active
        adj = {}
        if i > 0:
            adj[seg[i - 1]] = -1.0
        if i < k:
            adj[seg[i]] = -1.0
        mb.add({lam[i]: 1.0, **adj}, -np.inf, 0.0)
    return y


def encode(mb, root, x_var_index, evidence, marg, method="max", segments=5, eps_floor=1e-3, tag="spn"):
    """Add to `mb` the variables and rows that compute o_root = log TPM(evidence, x) with the hours marginalised.
    x_var_index: {SPN column of a decision bit: index of its binary in mb}. Returns (index of o_root, info)."""
    x_vars = set(x_var_index)
    B = interval_bounds(root, x_vars, evidence, marg)
    const, var = {}, {}
    info = dict(sum_nodes_encoded=0, product_nodes_encoded=0, leaves_encoded=0, constant_nodes=0)
    X_ev = np.zeros((1, len(marg)))
    for v, val in evidence.items():
        X_ev[0, v] = val

    def z_terms(n):
        out = []
        for c, w in zip(n.children, n.weights):
            if c.id in const:
                out.append(({}, const[c.id] + np.log(w)))
            else:
                out.append(({var[c.id]: 1.0}, np.log(w)))
        return out

    for n in nodes_of(root):
        if not (set(n.scope) & x_vars):                                    # constant folding
            const[n.id] = float(log_eval(n, X_ev, marg)[0])
            info["constant_nodes"] += 1
            continue
        lo, hi = B[n.id]
        o = mb.var((tag, "o", n.id), lo, hi)
        if isinstance(n, Leaf):                                            # Bernoulli leaf on a decision bit
            l0, l1 = np.log(1 - n.p1), np.log(n.p1)
            mb.add({o: 1.0, x_var_index[n.var]: -(l1 - l0)}, l0, l0)
            info["leaves_encoded"] += 1
        elif isinstance(n, Product):
            coefs, rhs = {o: 1.0}, 0.0
            for c in n.children:
                if c.id in const:
                    rhs += const[c.id]
                else:
                    coefs[var[c.id]] = coefs.get(var[c.id], 0.0) - 1.0
            mb.add(coefs, rhs, rhs)
            info["product_nodes_encoded"] += 1
        else:
            zs = z_terms(n)
            nch = len(zs)
            zlo = [B[c.id][0] + np.log(w) for c, w in zip(n.children, n.weights)]
            ms = [mb.var((tag, "m", n.id, a), 0, 1, is_int=1) for a in range(nch)]
            target = o if method == "max" else mb.var((tag, "mx", n.id), lo, hi)
            for a, ((coefs, k), m_) in enumerate(zip(zs, ms)):             # eq. (19) with a per-child big-M
                mb.add({target: 1.0, **{v: -cv for v, cv in coefs.items()}, m_: -(hi - zlo[a])}, -np.inf, k)
                if method == "piecewise":                                  # target >= z_a too: target = exact max
                    mb.add({target: 1.0, **{v: -cv for v, cv in coefs.items()}}, k, np.inf)
            mb.add({m_: 1.0 for m_ in ms}, nch - 1, nch - 1)               # eq. (20)
            if method == "piecewise":
                L = np.log(eps_floor)
                es = []
                for a, (coefs, k) in enumerate(zs):
                    dlo = zlo[a] - hi
                    d = mb.var((tag, "d", n.id, a), dlo, 0.0)              # d_a = z_a - max <= 0
                    mb.add({d: 1.0, target: 1.0, **{v: -cv for v, cv in coefs.items()}}, k, k)
                    dc = mb.var((tag, "dc", n.id, a), L, 0.0)              # dc_a = max(d_a, L)
                    u = mb.var((tag, "u", n.id, a), 0, 1, is_int=1)
                    mb.add({dc: 1.0, d: -1.0}, 0.0, np.inf)
                    mb.add({dc: 1.0, d: -1.0, u: -(L - dlo)}, -np.inf, 0.0)
                    mb.add({dc: 1.0, u: -L}, -np.inf, 0.0)
                    xs = np.linspace(L, 0.0, segments + 1)
                    es.append(add_pwl(mb, dc, xs, np.exp(xs), (tag, "exp", n.id, a)))
                S = mb.var((tag, "S", n.id), 1.0, float(nch))
                mb.add({S: 1.0, **{e_: -1.0 for e_ in es}}, 0.0, 0.0)      # S = sum_a exp(dc_a), in [1, |ch|]
                xs = np.linspace(1.0, float(nch), segments + 1)
                lg = add_pwl(mb, S, xs, np.log(xs), (tag, "log", n.id))
                mb.add({o: 1.0, target: -1.0, lg: -1.0}, 0.0, 0.0)         # o = max + log S
            info["sum_nodes_encoded"] += 1
        var[n.id] = o
    if root.id in const:
        return mb.var((tag, "o_root"), const[root.id], const[root.id]), info
    return var[root.id], info


def encode_upper(mb, root, x_var_index, marg, tag):
    """Upper-bound rows for a marginal query (no binaries): o_n >= z_a + log|ch| for every child, so o_root >= true value.
    The conservative direction for a denominator, but loose."""
    x_vars = set(x_var_index)
    B = interval_bounds(root, x_vars, {}, marg)
    const, var = {}, {}
    X_ev = np.zeros((1, len(marg)))
    for n in nodes_of(root):
        if not (set(n.scope) & x_vars):
            const[n.id] = float(log_eval(n, X_ev, marg)[0])
            continue
        lo, hi = B[n.id]
        o = mb.var((tag, "o", n.id), lo, hi + np.log(2) * 50)
        if isinstance(n, Leaf):
            l0, l1 = np.log(1 - n.p1), np.log(n.p1)
            mb.add({o: 1.0, x_var_index[n.var]: -(l1 - l0)}, l0, l0)
        elif isinstance(n, Product):
            coefs, rhs = {o: 1.0}, 0.0
            for c in n.children:
                if c.id in const:
                    rhs += const[c.id]
                else:
                    coefs[var[c.id]] = coefs.get(var[c.id], 0.0) - 1.0
            mb.add(coefs, rhs, rhs)
        else:
            for c, w in zip(n.children, n.weights):
                k = np.log(w) + np.log(len(n.children))
                if c.id in const:
                    mb.add({o: 1.0}, const[c.id] + k, np.inf)
                else:
                    mb.add({o: 1.0, var[c.id]: -1.0}, k, np.inf)
        var[n.id] = o
    return var[root.id] if root.id in var else mb.var((tag, "o_root"), const[root.id], const[root.id])


# ------------------------------------------------------------------ direct evaluation of the same approximations
def _pwl_interp(f, lo, hi, k, v):
    xs = np.linspace(lo, hi, k + 1)
    return np.interp(v, xs, f(xs))


def log_eval_approx(node, X, marg, method="max", x_vars=None, fold_const=True, segments=5, eps_floor=1e-3, cache=None):
    """SPN-Max / SPN-Piecewise evaluated directly (no MILP), to verify the encoder. fold_const=False approximates every
    sum node, as the paper does; True keeps x-independent sub-circuits exact, as encode() does."""
    x_vars = layout_of(node).vx if x_vars is None else x_vars
    cache = {} if cache is None else cache
    if node.id in cache:
        return cache[node.id]
    if fold_const and not (set(node.scope) & set(x_vars)):
        out = log_eval(node, X, marg)
    elif isinstance(node, Leaf):
        out = node.logp(X[:, node.var], marg[node.var])
    elif isinstance(node, Product):
        out = sum(log_eval_approx(c, X, marg, method, x_vars, fold_const, segments, eps_floor, cache) for c in node.children)
    else:
        z = np.stack([log_eval_approx(c, X, marg, method, x_vars, fold_const, segments, eps_floor, cache) + np.log(w)
                      for c, w in zip(node.children, node.weights)], 1)
        m = z.max(1, keepdims=True)
        if method == "max":
            out = m[:, 0]
        else:
            d = np.clip(z - m, np.log(eps_floor), 0.0)
            S = _pwl_interp(np.exp, np.log(eps_floor), 0.0, segments, d).sum(1)
            out = m[:, 0] + _pwl_interp(np.log, 1.0, float(z.shape[1]), segments, S)
    cache[node.id] = out
    return out


def approx_conditional(model, method="max", fold_const=True, segments=5, known_px=None) -> np.ndarray:
    """P(adequate | plan) for every plan under the approximation, with the known design density (1 / number of plans)
    as denominator."""
    L = layout_of(model)
    known_px = 1 / len(L.configs) if known_px is None else known_px
    return np.exp(log_eval_approx(model, L.x_query, L.marg_xi, method, fold_const=fold_const, segments=segments) - np.log(known_px))


# ------------------------------------------------------------------ the planning problems
def root_value(model, cfg: str, method: str = "max", segments: int = 5):
    """Fix the plan, maximise o_root: the MILP's value of log TPM(plan, y = 1). Returns (value, size, info)."""
    L = layout_of(model)
    mb = MB()
    xs = [mb.var(("x", j), int(cfg[j]), int(cfg[j]), is_int=1) for j in range(len(L.vx))]
    o, info = encode(mb, model, dict(zip(L.vx, xs)), {L.vy: 1.0}, L.marg_xi, method=method, segments=segments)
    mb.cost[o] = -1.0
    r = mb.solve()
    return (-r.fun if r.x is not None else np.nan), mb.size, info


def plan(model, eps: float, method: str = "max", denominator: str = "known", segments: int = 5, physics: bool = False,
         p_ref: pd.Series | None = None) -> dict:
    """Chance-constrained plan: min investment s.t. P(adequate | plan) >= 1 - eps with the SPN inside the MILP.
    denominator: 'known' uses p_X = 1 / number of plans; 'encoded' encodes TPM(plan) with the same one-sided rows (unsound, shown on
    purpose); 'upper' uses the sandwich upper bound (sound but loose). physics=True adds the nominal DC-OPF block with its
    operating cost, so that the plan's total can be checked against Table III."""
    L = layout_of(model)
    n_plans = len(L.configs)
    mb = MB()
    xs = [mb.var(("x", j), 0, 1, c=L.costs[c], is_int=1) for j, c in enumerate(L.candidates)]
    o_num, info = encode(mb, model, dict(zip(L.vx, xs)), {L.vy: 1.0}, L.marg_xi, method=method, segments=segments, tag="num")
    if denominator == "known":
        mb.add({o_num: 1.0}, np.log(1 - eps) + np.log(1 / n_plans), np.inf)
    elif denominator == "encoded":
        o_den, _ = encode(mb, model, dict(zip(L.vx, xs)), {}, L.marg_xi_y, method=method, segments=segments, tag="den")
        mb.add({o_num: 1.0, o_den: -1.0}, np.log(1 - eps), np.inf)
    else:
        o_den = encode_upper(mb, model, dict(zip(L.vx, xs)), L.marg_xi_y, tag="den")
        mb.add({o_num: 1.0, o_den: -1.0}, np.log(1 - eps), np.inf)
    if physics:
        assert L.candidates == list(paper.CANDIDATES), "the nominal DC block is written for the paper's three candidates"
        _nominal_dc_block(mb, xs)
    r = mb.solve()
    out = dict(method=method, eps=eps, denominator=denominator, status=r.status, seconds=r.seconds, **mb.size)
    if r.x is None:
        if r.status.startswith("not solved"):
            print(f"[spn_milp.plan] the MILP ({mb.size['variables']} variables) was not solved: {r.status}")
        out.update(plan=None, investment=np.nan, objective=np.nan, milp_P=np.nan, spn_P=np.nan, P_ref=np.nan)
        return out
    cfg = "".join(str(int(round(r.x[v]))) for v in xs)
    milp_P = np.exp(r.x[o_num]) * n_plans if denominator == "known" else np.exp(r.x[o_num] - r.x[o_den])
    out.update(plan=cfg, investment=L.investment(cfg), objective=r.fun, milp_P=float(milp_P),
               spn_P=float(spnlib.conditional(model, L.x_query[[L.configs.index(cfg)]], known_px=1 / n_plans)[0]),
               P_ref=float(p_ref[cfg]) if p_ref is not None else np.nan)
    return out


def eps_sweep(model, p_emp: pd.Series, method: str = "piecewise", segments: int = 8,
              eps_grid=(0.01, 0.05, 0.10, 0.20, 0.30, 0.40)) -> pd.DataFrame:
    """plan() for every eps of the grid, next to two enumerations: of the empirical probabilities p_emp (one value per
    plan) and of the SPN's own exact probabilities. The last column says whether the MILP's plan is the one enumerating
    the SPN gives ('same'), or differs only because every plan involved sits within 0.05 of the threshold 1 - eps
    ('borderline', which the encoding's approximation cannot resolve), or 'different'."""
    L = layout_of(model)
    p_exact = pd.Series(spnlib.conditional(model), index=L.configs)
    rows = []
    for eps in eps_grid:
        r = plan(model, eps, method, segments=segments, p_ref=p_emp)
        r["enumeration of the empirical P"] = L.exact_optimum(p_emp, eps)
        r["enumeration of the exact SPN"] = L.exact_optimum(p_exact, eps)
        rows.append(r)
    df = pd.DataFrame(rows).set_index("eps")
    df["MILP vs enumeration of the SPN"] = agreement(df, p_exact)
    return df[["plan", "investment", "milp_P", "spn_P", "P_ref", "enumeration of the empirical P", "enumeration of the exact SPN",
               "MILP vs enumeration of the SPN", "variables", "binaries", "rows", "seconds", "status"]]


def agreement(sweep: pd.DataFrame, p_exact: pd.Series, col: str = "enumeration of the exact SPN", tol: float = 0.05) -> pd.Series:
    out = []
    for eps, r in sweep.iterrows():
        a, b = r["plan"], r[col]
        if (pd.isna(a) and pd.isna(b)) or a == b:
            out.append("same")
        elif all(abs(p_exact[x] - (1 - eps)) < tol for x in (a, b) if isinstance(x, str)):
            out.append("borderline")
        else:
            out.append("different")
    return pd.Series(out, index=sweep.index, name="MILP vs enumeration of the SPN")


def _nominal_dc_block(mb, xs, theta_max=np.pi):
    """The nominal-hour DC-OPF written in MB rows (investment + operating cost objective), sharing the binaries xs."""
    b, cor, base = paper.BUSES, paper.CORRIDORS, paper.BASE_MVA
    ids = list(b.index)
    load = b["load_mw"]
    g = {bus: mb.var(("g", bus), 0.0, float(b.loc[bus, "gen_max_mw"]), c=float(b.loc[bus, "gen_cost"])) for bus in ids if b.loc[bus, "gen_max_mw"] > 0}
    th = {bus: mb.var(("th", bus), 0.0 if bus == ids[0] else -theta_max, 0.0 if bus == ids[0] else theta_max) for bus in ids}
    f = {k: mb.var(("f", k), -float(cor.loc[k, "cap_mw"]), float(cor.loc[k, "cap_mw"])) for k in cor.index}
    for bus in ids:
        coefs = {g[bus]: 1.0} if bus in g else {}
        for k in cor.index:
            if cor.loc[k, "to"] == bus:
                coefs[f[k]] = coefs.get(f[k], 0.0) + 1.0
            if cor.loc[k, "from"] == bus:
                coefs[f[k]] = coefs.get(f[k], 0.0) - 1.0
        mb.add(coefs, float(load[bus]), float(load[bus]))
    for k in cor.index:
        i, j = int(cor.loc[k, "from"]), int(cor.loc[k, "to"])
        bc = base / float(cor.loc[k, "x"])
        cap = float(cor.loc[k, "cap_mw"])
        if cor.loc[k, "n_existing"] > 0:
            mb.add({f[k]: 1.0, th[i]: -bc, th[j]: bc}, 0.0, 0.0)
        else:
            y = xs[paper.CANDIDATES.index(k)]
            M = bc * 2 * theta_max
            mb.add({f[k]: 1.0, y: -cap}, -np.inf, 0.0)
            mb.add({f[k]: -1.0, y: -cap}, -np.inf, 0.0)
            mb.add({f[k]: 1.0, th[i]: -bc, th[j]: bc, y: M}, -np.inf, M)
            mb.add({f[k]: -1.0, th[i]: bc, th[j]: -bc, y: M}, -np.inf, M)


def error_study(train: pd.DataFrame, p_ref: pd.Series, min_fracs=(4, 8, 16, 32, 64, 128), eps: float = 0.05) -> pd.DataFrame:
    """Approximation error of the exact SPN, SPN-Max and SPN-Piecewise (each with and without constant folding) against
    the reference probabilities, for circuits of growing size (smaller min_instances)."""
    rows = []
    for mf in min_fracs:
        model = spnlib.fit(train, min_instances=max(20, len(train) // mf))
        L = layout_of(model)
        st = spnlib.stats(model)
        evals = {"exact SPN": spnlib.conditional(model, known_px=1 / len(L.configs)),
                 "SPN-Max (all sum nodes)": approx_conditional(model, "max", fold_const=False),
                 "SPN-Max (folded)": approx_conditional(model, "max", fold_const=True),
                 "SPN-Piecewise (all sum nodes)": approx_conditional(model, "piecewise", fold_const=False),
                 "SPN-Piecewise (folded)": approx_conditional(model, "piecewise", fold_const=True)}
        for name, p in evals.items():
            p = pd.Series(p, index=L.configs)
            chosen = L.exact_optimum(p, eps)
            rows.append(dict(min_instances=len(train) // mf, nodes=st["nodes"], sum_nodes=st["sum_nodes"], depth=st["depth"],
                             evaluator=name, max_abs_error=float((p - p_ref[L.configs]).abs().max()),
                             plan_at_eps=chosen, cost=L.investment(chosen) if chosen else np.nan))
    return pd.DataFrame(rows)
