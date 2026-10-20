"""A sum-product network (SPN) from scratch: node classes, exact evaluation, and a small LearnSPN structure learner.

    from tep import spn
    model = spn.fit(train_df)                       # LearnSPN on the columns x26, x36, x46, demand_mult, solar_mw, wind_mw, y
    spn.conditional(model)                          # P(adequate | plan) for the 8 plans, eq. (9) of [CTN+26]
    spn.fit(ac_df)                                  # any dataset with columns x..., uncertain quantities, y (see Layout)
    spn.stats(model); spn.describe(model)           # size and the top of the circuit
    spn.toy()                                       # the two-variable worked example

An SPN is a circuit of three kinds of nodes that together define a probability density over several variables:
  - a leaf is a distribution of ONE variable (Bernoulli for a 0/1 variable, histogram for a continuous one);
  - a product node multiplies its children, which must cover disjoint sets of variables ("these groups are independent");
  - a sum node is a weighted average (a mixture) of children that cover the same variables ("one of these clusters").
To marginalise a variable (integrate it out) every leaf of that variable is set to 1 and the circuit is evaluated once;
a conditional probability is the ratio of two such evaluations. That is what makes SPNs "tractable".
All evaluation is done in log space to avoid underflow.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import paper2_mmv16 as paper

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


# The layout of the tep.scenarios datasets of the unified notebook (three candidates, demand + solar + wind)
COLUMNS = ["x26", "x36", "x46", "demand_mult", "solar_mw", "wind_mw", "y"]
DEFAULT = Layout(COLUMNS, ["x26", "x36", "x46"], "y", {"demand_mult": (0.7, 1.6), "solar_mw": (0.0, 150.0), "wind_mw": (0.0, 250.0)},
                 candidates=paper.CANDIDATES)
VX, VXI, VY = DEFAULT.vx, DEFAULT.vxi, DEFAULT.vy
IS_BINARY, RANGES = DEFAULT.is_binary, DEFAULT.ranges
MARG_XI, MARG_XI_Y, X_QUERY = DEFAULT.marg_xi, DEFAULT.marg_xi_y, DEFAULT.x_query


def layout_of(model) -> Layout:
    """The layout a model was trained with (models built by hand, e.g. toy(), have none and get the default)."""
    return getattr(model, "layout", DEFAULT)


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


def describe(node, names=None, depth=0, max_depth=2):
    """Print the top of the circuit, indented."""
    names = layout_of(node).columns if names is None else names
    pad = "  " * depth
    scope = ",".join(names[v] for v in node.scope)
    if isinstance(node, Leaf):
        kind = f"Bernoulli p1={node.p1:.3f}" if isinstance(node, Bernoulli) else f"Histogram({len(node.dens)} bins)"
        print(f"{pad}leaf [{scope}] {kind}")
        return
    kind = "PRODUCT" if isinstance(node, Product) else "SUM w=" + "/".join(f"{w:.2f}" for w in node.weights)
    print(f"{pad}{kind} [{scope}]")
    if depth < max_depth:
        for c in node.children:
            describe(c, names, depth + 1, max_depth)
    else:
        print(f"{pad}  ... {len(nodes_of(node)) - 1} nodes below")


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


def fit(df: pd.DataFrame, min_instances: int | None = None, mi_threshold: float = 0.001, seed: int = 0, layout: Layout | None = None):
    """Train on a dataset. Datasets of the unified notebook (columns x26, x36, x46, demand_mult, solar_mw, wind_mw, y)
    use the default layout; any other dataset gets its layout read off its columns (or pass one). Default
    min_instances = N / 16 [notebook choice], which keeps the circuit size roughly constant when the amount of data changes."""
    if layout is None:
        layout = DEFAULT if all(c in df.columns for c in COLUMNS) else Layout.from_frame(df)
    X = df[layout.columns].to_numpy(float)
    mi = max(50, len(X) // 16) if min_instances is None else min_instances
    model = LearnSPN(layout.is_binary, layout.ranges, min_instances=mi, mi_threshold=mi_threshold, seed=seed).fit(X)
    model.layout = layout
    return model


def conditional(model, X=None, known_px: float | None = None) -> np.ndarray:
    """P(adequate | plan) by eq. (9): TPM(plan, y = 1) / TPM(plan), for the rows of X (default: every plan). With known_px
    the denominator is the known design density of the plans (1/8 for a uniform design of 8 plans) instead of a second evaluation."""
    L = layout_of(model)
    X = L.x_query if X is None else X
    num = log_eval(model, X, L.marg_xi)
    den = np.log(known_px) if known_px is not None else log_eval(model, X, L.marg_xi_y)
    return np.exp(num - den)


def conditional_on_hours(model, config: str, hours: pd.DataFrame) -> np.ndarray:
    """P(y = 1 | plan, the hour's uncertain quantities) for every row of `hours` (columns named like the layout's
    uncertain quantities): the SPN with full evidence, divided by the SPN with y marginalised."""
    L = layout_of(model)
    X = np.zeros((len(hours), len(L.columns)))
    X[:, L.vx] = [int(c) for c in config]
    for i in L.vxi:
        X[:, i] = hours[L.columns[i]].to_numpy(float)
    X[:, L.vy] = 1.0
    none = np.zeros(len(L.columns), bool)
    marg_y = none.copy()
    marg_y[L.vy] = True
    return np.exp(log_eval(model, X, none) - log_eval(model, X, marg_y))


def marginal_of_plans(model, X=None) -> np.ndarray:
    """TPM(plan): the learned marginal probability of each plan (should be close to 1/8 for a uniform design of 8 plans)."""
    L = layout_of(model)
    return np.exp(log_eval(model, L.x_query if X is None else X, L.marg_xi_y))


def toy():
    """The two-variable worked example: A = a line is built, Y = adequate. Returns the circuit and the three numbers."""
    model = Sum([Product([Bernoulli(0, 0.9), Bernoulli(1, 0.95)]), Product([Bernoulli(0, 0.2), Bernoulli(1, 0.5)])], [0.6, 0.4])
    X = np.array([[1.0, 1.0]])
    joint = float(np.exp(log_eval(model, X, np.array([False, False])))[0])
    marg_A = float(np.exp(log_eval(model, X, np.array([False, True])))[0])
    return model, {"SPN(A=1, Y=1)": joint, "SPN(A=1)": marg_A, "P(Y=1 | A=1)": joint / marg_A}
