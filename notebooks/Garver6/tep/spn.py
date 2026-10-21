"""A sum-product network (SPN) from scratch: node classes, exact evaluation, and a small LearnSPN structure learner.

    from tep import spn
    model = spn.fit(df)                             # columns x... (plan bits), uncertain quantities, y (see Layout)
    spn.conditional(model)                          # P(adequate | plan) for every plan, eq. (9) of [CTN+26]
    spn.conditional_on_hours(model, "101", hours)   # P(adequate | plan, hour) for every row of hours
    spn.stats(model)                                # size of the circuit
    spn.plan(model, eps=0.10, method="piecewise")   # min investment s.t. P(adequate | plan) >= 1 - eps, SPN inside a MILP

An SPN is a circuit of three kinds of nodes that together define a probability density over several variables:
  - a leaf is a distribution of ONE variable (Bernoulli for a 0/1 variable, histogram for a continuous one);
  - a product node multiplies its children, which must cover disjoint sets of variables ("these groups are independent");
  - a sum node is a weighted average (a mixture) of children that cover the same variables ("one of these clusters").
To marginalise a variable (integrate it out) every leaf of that variable is set to 1 and the circuit is evaluated once;
a conditional probability is the ratio of two such evaluations. That is what makes SPNs "tractable".
All evaluation is done in log space to avoid underflow.

The planning MILP (the encodings SPN-Max and SPN-Piecewise of [CTN+26]): the decision bits x are MILP variables; for
every node of the circuit a continuous variable o_n stands for its log-output under the evidence (x chosen by the
optimiser, y = 1, hours marginalised). Leaves on decision bits are linear in x, product nodes are sums, and sum nodes
(a log of a sum of exponentials) are the one non-linear piece:
  - SPN-Max replaces log sum_a exp(z_a) by max_a z_a with one binary per child (eq. 18-20), a LOWER bound off by at
    most log(number of children);
  - SPN-Piecewise keeps the max and adds the correction log sum_a exp(z_a - max) with piecewise-linear exp and log.
The chance constraint is then one row: o_root >= log(1 - eps) + log p_X(x).
Sub-circuits that do not involve x are evaluated exactly and inserted as constants ("constant folding").
"""
from __future__ import annotations

import itertools
import time
from types import SimpleNamespace

import gurobipy as gp
import numpy as np
import pandas as pd
import scipy.sparse as sps
from gurobipy import GRB

from . import paper2_mmv16 as paper
from . import solver

class Layout:
    """Which column of the data matrix is what: the decision bits x (one per candidate line), the uncertain quantities
    xi (demand, wind, ...) and the outcome y. The SPN code only needs this object; the number of candidates is free."""

    def __init__(self, columns, x_cols, y_col="y", ranges=None, candidates=None, costs=None):
        import itertools
        self.columns = list(columns)
        n = len(self.columns)
        self.vx = [self.columns.index(c) for c in x_cols]                       # decision bits
        self.vy = self.columns.index(y_col)                                       # outcome
        self.vxi = [i for i in range(n) if i not in self.vx and i != self.vy]     # uncertain quantities
        self.is_binary = [i in self.vx or i == self.vy for i in range(n)]
        self.ranges = [(0, 1) if self.is_binary[i] else tuple(ranges[self.columns[i]]) for i in range(n)]
        self.marg_xi = np.array([i in self.vxi for i in range(n)])              # evidence: plan and y; hours marginalised
        self.marg_xi_y = np.array([i in self.vxi or i == self.vy for i in range(n)])    # evidence: plan only
        self.candidates = list(candidates) if candidates is not None else [_corridor_of(c) for c in x_cols]
        self.costs = dict(costs) if costs is not None else {c: float(paper.CORRIDORS.loc[c, "cost"]) for c in self.candidates}
        self.configs = ["".join(b) for b in itertools.product("01", repeat=len(self.vx))]   # '000' ... '111'
        self.x_query = np.zeros((len(self.configs), n))                           # every plan with y = 1, xi left free
        for r, cfg in enumerate(self.configs):
            self.x_query[r, self.vx] = [int(c) for c in cfg]
            self.x_query[r, self.vy] = 1.0

    def investment(self, config: str) -> float:
        return float(sum(self.costs[c] * int(b) for c, b in zip(self.candidates, config)))

    def exact_optimum(self, p, eps: float):
        """Cheapest plan whose adequacy probability is at least 1 - eps (None if there is none)."""
        ok = [c for c in self.configs if p[c] >= 1 - eps - 1e-12]
        return min(ok, key=self.investment) if ok else None

    @classmethod
    def from_frame(cls, df: pd.DataFrame, x_cols=None, y_col="y", candidates=None, costs=None):
        """Read the layout off a dataset: columns named x... are the decision bits, y is the outcome, every other
        column used is an uncertain quantity whose histogram range is the data's min..max."""
        x_cols = [c for c in df.columns if c.startswith("x")] if x_cols is None else list(x_cols)
        xi_cols = [c for c in df.columns if c not in x_cols and c != y_col and c not in ("shed_mw", "op_cost", "solver", "timestamp")]
        columns = x_cols + xi_cols + [y_col]
        ranges = {c: (float(df[c].min()), float(df[c].max())) for c in xi_cols}
        return cls(columns, x_cols, y_col, ranges, candidates, costs)

    def __repr__(self):
        return f"Layout(x={[self.columns[i] for i in self.vx]}, xi={[self.columns[i] for i in self.vxi]}, y={self.columns[self.vy]}, candidates={self.candidates})"


def _corridor_of(col: str) -> str:
    """'x26' -> '2-6', 'x46b' -> '4-6' (a second circuit of the same corridor)."""
    digits = [c for c in col[1:] if c.isdigit()]
    return f"{digits[0]}-{digits[1]}"


class Node:
    _ids = itertools.count()

    def __init__(self, scope):
        self.id = next(Node._ids)
        self.scope = tuple(sorted(scope))


class Leaf(Node):
    pass


class Bernoulli(Leaf):
    """Leaf of a 0/1 variable: P(var = 1) = p1."""

    def __init__(self, var, p1):
        super().__init__([var])
        self.var, self.p1 = var, float(p1)

    def logp(self, col, marg):
        out = np.where(col > 0.5, np.log(self.p1), np.log(1.0 - self.p1))
        return np.where(marg, 0.0, out)                     # marginalised: the density integrates to 1, log 1 = 0


class Histogram(Leaf):
    """Leaf of a continuous variable: a piecewise-constant density on fixed bins."""

    def __init__(self, var, edges, dens):
        super().__init__([var])
        self.var, self.edges, self.dens = var, np.asarray(edges), np.asarray(dens)

    def logp(self, col, marg):
        idx = np.clip(np.searchsorted(self.edges, col, side="right") - 1, 0, len(self.dens) - 1)
        return np.where(marg, 0.0, np.log(self.dens[idx]))


class Product(Node):
    def __init__(self, children):
        scopes = [set(c.scope) for c in children]
        assert all(s.isdisjoint(t) for s, t in itertools.combinations(scopes, 2)), "product children must be disjoint"
        super().__init__(set().union(*scopes))
        self.children = children


class Sum(Node):
    def __init__(self, children, weights):
        assert all(c.scope == children[0].scope for c in children), "sum children must share the scope"
        super().__init__(children[0].scope)
        self.children = children
        self.weights = np.asarray(weights, float) / np.sum(weights)


def log_eval(node, X, marg, cache=None):
    """Exact log-output of `node` for every row of X (n rows, one column per variable). marg[v] = True marginalises variable v."""
    cache = {} if cache is None else cache
    if node.id in cache:
        return cache[node.id]
    if isinstance(node, Leaf):
        out = node.logp(X[:, node.var], marg[node.var])
    elif isinstance(node, Product):
        out = sum(log_eval(c, X, marg, cache) for c in node.children)
    else:
        z = np.stack([log_eval(c, X, marg, cache) + np.log(w) for c, w in zip(node.children, node.weights)], 1)
        m = z.max(1, keepdims=True)
        out = (m + np.log(np.exp(z - m).sum(1, keepdims=True)))[:, 0]      # log-sum-exp, numerically stable
    cache[node.id] = out
    return out


def nodes_of(root):
    """All nodes, children before parents."""
    seen, order = set(), []

    def visit(n):
        if n.id in seen:
            return
        seen.add(n.id)
        for c in getattr(n, "children", []):
            visit(c)
        order.append(n)

    visit(root)
    return order


def stats(root) -> dict:
    ns = nodes_of(root)

    def depth(n):
        return 0 if isinstance(n, Leaf) else 1 + max(depth(c) for c in n.children)

    return dict(nodes=len(ns), sum_nodes=sum(isinstance(n, Sum) for n in ns), product_nodes=sum(isinstance(n, Product) for n in ns),
                leaves=sum(isinstance(n, Leaf) for n in ns), sum_edges=sum(len(n.children) for n in ns if isinstance(n, Sum)),
                depth=depth(root))


# ------------------------------------------------------------------ LearnSPN (Gens & Domingos 2013), minimal version
def _kmeans2(Z, rng, iters=30):
    c = Z[rng.choice(len(Z), 2, replace=False)].copy()
    lab = np.zeros(len(Z), int)
    for _ in range(iters):
        new = ((Z[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        if (new == lab).all():
            break
        lab = new
        for k in range(2):
            if (lab == k).any():
                c[k] = Z[lab == k].mean(0)
    return lab


def _discretise(col, is_binary, n_bins=8):
    if is_binary:
        return (col > 0.5).astype(int)
    q = np.quantile(col, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(q, col)


def _mutual_info(a, b):
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())


def _components(vars_, edges):
    comp, seen = [], set()
    for v in vars_:
        if v in seen:
            continue
        stack, group = [v], set()
        while stack:
            u = stack.pop()
            if u in group:
                continue
            group.add(u)
            stack += [w for w in vars_ if (min(u, w), max(u, w)) in edges and w not in group]
        seen |= group
        comp.append(sorted(group))
    return comp


class LearnSPN:
    """The recursion: one variable -> leaf; few rows -> product of leaves; independent groups of variables (mutual
    information below a threshold) -> product node; otherwise split the rows in two clusters -> sum node."""

    def __init__(self, is_binary, ranges, min_instances=500, mi_threshold=0.001, n_bins=10, alpha=1.0, seed=0):
        self.is_binary, self.ranges = list(is_binary), list(ranges)
        self.min_instances, self.mi_threshold, self.n_bins, self.alpha = min_instances, mi_threshold, n_bins, alpha
        self.rng = np.random.default_rng(seed)

    def leaf(self, X, v):
        col = X[:, v]
        if self.is_binary[v]:
            return Bernoulli(v, (col.sum() + self.alpha) / (len(col) + 2 * self.alpha))
        lo, hi = self.ranges[v]
        edges = np.linspace(lo, hi, self.n_bins + 1)
        counts, _ = np.histogram(col, bins=edges)
        dens = (counts + self.alpha) / ((len(col) + self.alpha * self.n_bins) * np.diff(edges))
        return Histogram(v, edges, dens)

    def fit(self, X, scope=None):
        scope = list(range(X.shape[1])) if scope is None else list(scope)
        if len(scope) == 1:
            return self.leaf(X, scope[0])
        if len(X) < self.min_instances:
            return Product([self.leaf(X, v) for v in scope])
        disc = {v: _discretise(X[:, v], self.is_binary[v]) for v in scope}
        edges = {(a, b) for a, b in itertools.combinations(scope, 2) if _mutual_info(disc[a], disc[b]) > self.mi_threshold}
        groups = _components(scope, edges)
        if len(groups) > 1:
            return Product([self.fit(X, g) for g in groups])
        Z = X[:, scope].astype(float)
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
        lab = _kmeans2(Z, self.rng)
        if min((lab == 0).sum(), (lab == 1).sum()) < max(2, self.min_instances // 10):
            return Product([self.leaf(X, v) for v in scope])
        return Sum([self.fit(X[lab == k], scope) for k in range(2)], [(lab == k).mean() for k in range(2)])


def fit(df: pd.DataFrame, min_instances: int | None = None, mi_threshold: float = 0.001, seed: int = 0, layout: Layout | None = None,
        n_bins: int = 10):
    """Train on a dataset whose layout is read off its columns (or pass one): x... are the plan bits, y the outcome, the
    rest the uncertain quantities. Default min_instances = N / 16 [notebook choice], which keeps the circuit size roughly constant when the amount of data changes.
    n_bins is the number of bins of every histogram leaf (continuous variables)."""
    if layout is None:
        layout = Layout.from_frame(df)
    X = df[layout.columns].to_numpy(float)
    mi = max(50, len(X) // 16) if min_instances is None else min_instances
    model = LearnSPN(layout.is_binary, layout.ranges, min_instances=mi, mi_threshold=mi_threshold, n_bins=n_bins, seed=seed).fit(X)
    model.layout = layout
    return model


def conditional(model, X=None, known_px: float | None = None) -> np.ndarray:
    """P(adequate | plan) by eq. (9): TPM(plan, y = 1) / TPM(plan), for the rows of X (default: every plan). With known_px
    the denominator is the known design density of the plans (1/8 for a uniform design of 8 plans) instead of a second evaluation."""
    L = model.layout
    X = L.x_query if X is None else X
    num = log_eval(model, X, L.marg_xi)
    den = np.log(known_px) if known_px is not None else log_eval(model, X, L.marg_xi_y)
    return np.exp(num - den)


def conditional_on_hours(model, config: str, hours: pd.DataFrame) -> np.ndarray:
    """P(y = 1 | plan, the hour's uncertain quantities) for every row of `hours` (columns named like the layout's
    uncertain quantities): the SPN with full evidence, divided by the SPN with y marginalised."""
    L = model.layout
    X = np.zeros((len(hours), len(L.columns)))
    X[:, L.vx] = [int(c) for c in config]
    for i in L.vxi:
        X[:, i] = hours[L.columns[i]].to_numpy(float)
    X[:, L.vy] = 1.0
    none = np.zeros(len(L.columns), bool)
    marg_y = none.copy()
    marg_y[L.vy] = True
    return np.exp(log_eval(model, X, none) - log_eval(model, X, marg_y))


# ------------------------------------------------------------------ the planning MILP with the SPN inside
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


# ------------------------------------------------------------------ the encoder: the SPN as MILP rows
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


def plan(model, eps: float, method: str = "max", segments: int = 5) -> dict:
    """Chance-constrained plan: min investment s.t. P(adequate | plan) >= 1 - eps, with the SPN inside the MILP and the
    known design density p_X = 1 / number of plans as denominator."""
    L = model.layout
    n_plans = len(L.configs)
    mb = MB()
    xs = [mb.var(("x", j), 0, 1, c=L.costs[c], is_int=1) for j, c in enumerate(L.candidates)]
    o_num, info = encode(mb, model, dict(zip(L.vx, xs)), {L.vy: 1.0}, L.marg_xi, method=method, segments=segments, tag="num")
    mb.add({o_num: 1.0}, np.log(1 - eps) + np.log(1 / n_plans), np.inf)
    r = mb.solve()
    out = dict(method=method, eps=eps, status=r.status, seconds=r.seconds, **mb.size)
    if r.x is None:
        if r.status.startswith("not solved"):
            print(f"[spn.plan] the MILP ({mb.size['variables']} variables) was not solved: {r.status}")
        out.update(plan=None, investment=np.nan, objective=np.nan, milp_P=np.nan, spn_P=np.nan)
        return out
    cfg = "".join(str(int(round(r.x[v]))) for v in xs)
    out.update(plan=cfg, investment=L.investment(cfg), objective=r.fun, milp_P=float(np.exp(r.x[o_num]) * n_plans),
               spn_P=float(conditional(model, L.x_query[[L.configs.index(cfg)]], known_px=1 / n_plans)[0]))
    return out
