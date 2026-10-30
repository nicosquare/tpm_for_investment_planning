"""Discriminative-surrogate probe (27 Oct): is a classifier P(failure | plan), trained on the TPM's labels and embedded in
a MILP, a reasonable alternative to the TPM? Plan-only classifiers are the embeddable kind (the decision needs
P(failure | plan), so weather features would have to be integrated out again).

Per case (Case A, Garver, RTS-24), sizes K and trials 0-9 on the campaigns' own days:
  counting   per-plan failure frequency over the K days (no model; choosing by it is SAA by enumeration)
  logistic   one-hot plan + pairwise interactions, L2 chosen on the validation pool's per-plan risk
  mlp        one-hot plan -> 2 x 32 ReLU -> logit, L2 chosen the same way (MILP embedding: 64 big-M binaries)
  tpm        the campaign's TPM (Case A and Garver joint MLE; RTS-24 w = 10), from its risk.csv
Every model is fitted on per-plan counts (k failures of n days; the binomial likelihood of the full-coverage rows).
Decisions: cheapest plan with predicted risk <= eps (ties: lowest predicted risk), i.e. the exact-risk MILP's answer.
  run CASE   -> data/classifier/CASE.csv (one row per model, K, trial, eps)
"""
import json, sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch


OUT, EPS, TRIALS = Path("data/classifier"), (0.01, 0.05, 0.10), range(10)
SIZES = {"a": (100, 500, 2000), "b": (20, 100, 500), "rts24": (20, 100, 1000)}
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1)


def case_a():
    from tpm_for_investment_planning.case_a import model
    train, val = "data/studies/train-s13-10k", "data/studies/val-s2001"
    _, batteries, solars = model.load_rows(train, model.training_days(train, 1, 0))
    batteries, solars = sorted(batteries, key=batteries.get), sorted(solars, key=solars.get)  # option ids in index order
    levels = [len(batteries), len(solars)]
    plans = np.array([(b, s) for b in range(levels[0]) for s in range(levels[1])])
    ref = pd.read_csv("data/studies/reference_summary.csv").set_index(["battery_option_id", "solar_option_id"])
    truth = ref.loc[[(batteries[b], solars[s]) for b, s in plans]].reset_index()
    val_rows, _, _ = model.load_rows(val)
    validation = model.empirical_risk(val_rows, tuple(levels)).ravel()

    def counts(k, t):
        rows, _, _ = model.load_rows(train, model.training_days(train, k, t))
        r = rows.numpy()
        idx = r[:, 0].astype(int) * levels[1] + r[:, 1].astype(int)
        return np.bincount(idx, r[:, 2], len(plans)), np.bincount(idx, minlength=len(plans)).astype(float)

    def tpm_risk(k, t):
        return pd.read_csv(f"data/fits/sweep-6h-k128-pool10k/days-{k}/trial-{t}/risk.csv").tpm_p.to_numpy()  # battery-major, as plans

    optimum = {e: truth[truth.p <= e].cost.min() for e in EPS}
    return levels, plans, truth, validation, counts, tpm_risk, optimum


def case_b():
    from tpm_for_investment_planning.case_b import garver, model
    pool = model.load_pool("data/case_b/train-s10")
    configs = garver.configurations()
    levels = [m + 1 for m in garver.CANDIDATES.values()]
    plans = np.array([[c[k] for k in garver.CANDIDATES] for c in configs])
    truth = pd.read_csv("data/case_b/reference_summary.csv").sort_values("config_index").reset_index(drop=True)
    validation = model.empirical_risk(model.load_pool("data/case_b/val-s20"))

    def counts(k, t):
        rows = pool[pool.day.isin(set(model.training_days(pool, k, t)))]
        g = rows.groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(plans)))
        return g["sum"].to_numpy(float), g["size"].to_numpy(float)

    def tpm_risk(k, t):
        return pd.read_csv(f"data/case_b/campaign/days-{k}/trial-{t}/risk.csv").sort_values("config_index").tpm_p.to_numpy()

    optimum = {e: truth[truth.p <= e].cost.min() for e in EPS}
    return levels, plans, truth, validation, counts, tpm_risk, optimum


def case_rts24():
    from tpm_for_investment_planning.case_b import garver, model, rts24
    pool = rts24.load_pool("data/case_b/rts24/train-s10")[["day", "config_index", "failure"]]
    configs = garver.configurations(rts24.CANDIDATES_DC)
    levels = [m + 1 for m in rts24.CANDIDATES_DC.values()]
    plans = np.array([[c[k] for k in rts24.CANDIDATES_DC] for c in configs])
    truth = pd.read_csv("data/case_b/rts24/truth_summary.csv").sort_values("config_index").reset_index(drop=True)
    validation = rts24.empirical_risk(rts24.load_pool("data/case_b/rts24/val-s20"), rts24.CANDIDATES_DC)

    def counts(k, t):
        rows = pool[pool.day.isin(set(model.training_days(pool, k, t)))]
        g = rows.groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(plans)))
        return g["sum"].to_numpy(float), g["size"].to_numpy(float)

    def tpm_risk(k, t):
        return pd.read_csv(f"data/case_b/rts24/campaign-w10/days-{k}/trial-{t}/risk.csv").sort_values("config_index").tpm_p.to_numpy()

    optimum = {e: truth[truth.hi <= e].cost.min() for e in EPS}  # the RTS-24 campaign's convention
    return levels, plans, truth, validation, counts, tpm_risk, optimum


def features(plans, levels, pairwise):
    onehot = [np.eye(n)[plans[:, j]] for j, n in enumerate(levels)]
    cols = list(onehot)
    if pairwise:
        cols += [(a[:, :, None] * b[:, None, :]).reshape(len(plans), -1) for a, b in combinations(onehot, 2)]
    return torch.tensor(np.hstack(cols), dtype=torch.float64)


def fit(x, k, n, kind, lam, steps=1500):
    """Binomial NLL per labelled row (mean over the K x plans rows) + lam x squared weights; full-batch Adam."""
    torch.manual_seed(0)
    if kind == "logistic":
        net = torch.nn.Linear(x.shape[1], 1).double()
    else:
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(),
                                  torch.nn.Linear(32, 1)).double()
    k, n = torch.tensor(k), torch.tensor(n)
    with torch.no_grad():  # start at the overall rate
        net[-1].bias.fill_(float(torch.logit(k.sum() / n.sum()))) if kind == "mlp" else net.bias.fill_(float(torch.logit(k.sum() / n.sum())))
    opt = torch.optim.Adam(net.parameters(), lr=0.03 if kind == "logistic" else 0.01)
    for _ in range(steps):
        opt.zero_grad()
        z = net(x).squeeze(1)
        nll = -(k * torch.nn.functional.logsigmoid(z) + (n - k) * torch.nn.functional.logsigmoid(-z)).sum() / n.sum()
        penalty = sum((w ** 2).sum() for name, w in net.named_parameters() if "weight" in name)
        (nll + lam * penalty).backward()
        opt.step()
    with torch.no_grad():
        return torch.sigmoid(net(x).squeeze(1)).numpy()


def decide(risk, cost, eps):
    ok = np.flatnonzero(risk <= eps)
    return ok[np.lexsort((risk[ok], cost[ok]))[0]] if len(ok) else None


if __name__ == "__main__":
    case = sys.argv[1]
    torch.set_num_threads(4)
    levels, plans, truth, validation, counts, tpm_risk, optimum = {"a": case_a, "b": case_b, "rts24": case_rts24}[case]()
    p = truth.p.to_numpy()
    lohi = truth[["lo", "hi"]].to_numpy()  # Wilson 95% of the frozen truth
    cost = truth.cost.to_numpy()
    xs = {"logistic": features(plans, levels, True), "mlp": features(plans, levels, False)}
    rows = []
    for size in SIZES[case]:
        for t in TRIALS:
            k, n = counts(size, t)
            risks = {"counting": k / n, "tpm": tpm_risk(size, t)}
            chosen = {}
            for kind in ("logistic", "mlp"):
                fits = {lam: fit(xs[kind], k, n, kind, lam) for lam in LAMBDAS}
                lam = min(fits, key=lambda l: np.abs(fits[l] - validation).mean())  # selected on validation, as the TPM
                risks[kind], chosen[kind] = fits[lam], lam
            for model, risk in risks.items():
                for eps in EPS:
                    i = decide(risk, cost, eps)
                    verdict = "no plan" if i is None else ("unsafe" if lohi[i, 0] > eps else ("indist." if lohi[i, 1] > eps else "safe"))
                    rows.append(dict(case=case, model=model, days=size, trial=t, eps=eps, lam=chosen.get(model), error=np.abs(risk - p).mean(),
                                     verdict=verdict, cost_gap=np.nan if i is None else cost[i] / optimum[eps] - 1))
            print(case, size, t, {m: round(np.abs(r - p).mean(), 4) for m, r in risks.items()}, flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / f"{case}.csv", index=False)
    out["safe"] = out.verdict == "safe"
    print(out.groupby(["days", "model"]).error.median().unstack().round(4).to_string())
    print(out.pivot_table(index=["eps", "days"], columns="model", values="safe", aggfunc="mean").round(2).to_string())
