"""Sparse-labels probe (27 Oct): does the TPM generalize across plans better than a plan-only classifier when only some
(day, plan) pairs are labelled? Labels are subsampled from the full-coverage pools (no new simulation; truth known
for every plan). Two regimes, applied to the training days and, with the same budget, to the validation days:
  random   each day labels m plans drawn uniformly without replacement (independently per day; seed = trial)
  subset   a fixed random subset of plans (seed = trial) is labelled on every day; the rest are never seen
Cases: rts24 (DC, 1,536 plans; TPM w = 10 as in its campaign): K 200 / 1,000 / 2,000, m 1 / 8 / 64, subset 5% / 20%;
       ac (Garver under AC, 96 plans; TPM w = 0 as G1-AC): K 100 / 500 / 1,000, m 1 / 4 / 16 / 96, subset 10 / 30 plans.
Trials 0-4. Models: tpm (refit on the sparse rows), counting (unseen plans: risk 1, never chosen), logistic (pairwise),
mlp (2 x 32), the classifiers of classifier.py. Selection for every model on the sparse validation labels
(per-plan MAE over the plans validation observed). Decisions: cheapest plan with predicted risk <= eps (= exact MILP).
  prep ac              cache the AC label rows -> data/sparse/ac-{train,val}.parquet
  run CASE REGIME      -> data/sparse/CASE-REGIME.csv
"""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifier import LAMBDAS, features, fit  # plan-only classifiers

from tpm_for_investment_planning.case_a.evaluate import wilson

OUT, EPS, TRIALS = Path("data/sparse"), (0.01, 0.05, 0.10), range(5)
GRID = {"rts24": dict(days=(200, 1000, 2000), random=(1, 8, 64), subset=(0.05, 0.20)),
        "ac": dict(days=(100, 500, 1000), random=(1, 4, 16, 96), subset=(10, 30))}


def load(case):
    """(cands, train frame, val frame, truth frame with p, lo, hi, cost, error_mask, optimum rule)."""
    from tpm_for_investment_planning.case_b import garver, rts24
    if case == "rts24":
        tr, va = rts24.load_pool("data/case_b/rts24/train-s10"), rts24.load_pool("data/case_b/rts24/val-s20")
        truth = pd.read_csv("data/case_b/rts24/truth_summary.csv").sort_values("config_index").reset_index(drop=True)
        return rts24.CANDIDATES_DC, tr, va, truth, np.ones(len(truth), bool), "hi"
    tr, va = pd.read_parquet(OUT / "ac-train.parquet"), pd.read_parquet(OUT / "ac-val.parquet")
    for f in (tr, va):
        f["day"] = f.position
    import glob
    ac = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob("data/case_b/ac/plans/*.csv"))
    g = ac.groupby("plan").ac_ratio.agg(k=lambda x: int((x > 0.01).sum()), n="size")
    configs = garver.configurations()
    codes = ["".join(str(c[k]) for k in garver.CANDIDATES) for c in configs]
    g = g.reindex(codes)
    lohi = np.array([wilson(int(a), int(b)) for a, b in zip(g.k, g.n)])
    truth = pd.DataFrame(dict(config_index=range(len(codes)), p=(g.k / g.n).to_numpy(), lo=lohi[:, 0], hi=lohi[:, 1], n=g.n.to_numpy(),
                              cost=[garver.investment_cost(c) for c in configs]))
    return garver.CANDIDATES, tr, va, truth, truth.n.to_numpy() >= 1000, "p"  # error on plans with >= 1,000 truth days


def sparsify(frame, regime, level, n_plans, seed):
    rng = np.random.default_rng(seed)
    if regime == "subset":
        keep = rng.choice(n_plans, int(round(level * n_plans)) if level < 1 else int(level), replace=False)
        return frame[frame.config_index.isin(keep)]
    days = sorted(frame.day.unique(), key=str)  # day keys can be (seed, date) tuples
    pick = {d: set(rng.choice(n_plans, level, replace=False)) for d in days}
    return frame[[c in pick[d] for d, c in zip(frame.day, frame.config_index)]]


def per_plan(frame, n_plans):
    g = frame.groupby("config_index").failure.agg(["sum", "size"]).reindex(range(n_plans), fill_value=0)
    return g["sum"].to_numpy(float), g["size"].to_numpy(float)


if __name__ == "__main__":
    stage, case = sys.argv[1], sys.argv[2]
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "prep":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "garver_ac"))
        import campaign as fc
        table = fc.labels()
        fc.frame(table[table.pool == "train"], "train", 10).to_parquet(OUT / "ac-train.parquet")
        fc.frame(table, "val", 20).to_parquet(OUT / "ac-val.parquet")
        sys.exit()
    regime = sys.argv[3]
    from tpm_for_investment_planning.case_b import garver, model
    cands, train, val, truth, mask, rule = load(case)
    plans_list = garver.configurations(cands)
    n_plans = len(plans_list)
    plans = np.array([[p[c] for c in cands] for p in plans_list])
    levels = [m + 1 for m in cands.values()]
    xs = {"logistic": features(plans, levels, True), "mlp": features(plans, levels, False)}
    p_true, lohi, cost = truth.p.to_numpy(), truth[["lo", "hi"]].to_numpy(), truth.cost.to_numpy()
    optimum = {e: cost[(lohi[:, 1] if rule == "hi" else p_true) <= e].min() for e in EPS}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows_out = []
    sizes = [int(x) for x in os.environ["SPARSE_DAYS"].split(",")] if "SPARSE_DAYS" in os.environ else GRID[case]["days"]
    suffix = "-" + os.environ["SPARSE_DAYS"].replace(",", "-") if "SPARSE_DAYS" in os.environ else ""  # parallel runs of some sizes
    for size in sizes:
        for level in GRID[case][regime]:
            for t in TRIALS:
                if case == "ac":
                    days = (list(range(size)) if t == 0 else sorted(np.random.default_rng(t).choice(1000, size, replace=False)))
                    tr = train[train.position.isin(days)]
                else:
                    tr = train[train.day.isin(set(model.training_days(train, size, t)))]
                tr = sparsify(tr, regime, level, n_plans, seed=1000 + t)
                va = sparsify(val, regime, level, n_plans, seed=1000 + t if regime == "subset" else 2000 + t)  # subset: same candidate list
                k, n = per_plan(tr, n_plans)
                vk, vn = per_plan(va, n_plans)
                observed = np.flatnonzero(vn > 0)
                target = vk[observed] / vn[observed]
                risks = {"counting": np.where(n > 0, k / np.maximum(n, 1), 1.0)}
                for kind in ("logistic", "mlp"):
                    fits = {lam: fit(xs[kind], k, np.maximum(n, 1e-9), kind, lam) for lam in LAMBDAS}
                    risks[kind] = fits[min(fits, key=lambda l: np.abs(fits[l][observed] - target).mean())]
                rows = model.rows_tensor(tr, candidates=cands).to(device)
                from tpm_for_investment_planning.case_b import rts24
                components = min(128, len(rows) // 2)  # sp-tpm needs at least as many rows as components (AC, 100 days x 1 plan)
                fitted, best, _ = model.fit(rows, target, components=components, uncertainty="6h", candidates=cands,
                                            panel=[plans_list[i] for i in observed], widths=rts24.WIDTHS if case == "rts24" else None,
                                            conditional_weight=10.0 if case == "rts24" else 0.0)
                risks["tpm"] = model.conditional_risk(fitted, None, cands)
                unseen = n == 0
                for name, risk in risks.items():
                    err = np.abs(risk - p_true)
                    row = dict(case=case, regime=regime, level=level, days=size, trial=t, model=name, labels=int(n.sum()),
                               seen_share=float((~unseen).mean()), val_labels=int(vn.sum()), error=float(err[mask].mean()),
                               error_unseen=float(err[mask & unseen].mean()) if (mask & unseen).any() else np.nan,
                               error_seen=float(err[mask & ~unseen].mean()) if (mask & ~unseen).any() else np.nan,
                               selected=None if name != "tpm" else best["update"], components=components if name == "tpm" else None)
                    for eps in EPS:
                        ok = np.flatnonzero(risk <= eps)
                        i = ok[np.lexsort((risk[ok], cost[ok]))[0]] if len(ok) else None
                        row[f"verdict{eps:g}"] = "no plan" if i is None else ("unsafe" if lohi[i, 0] > eps else ("indist." if lohi[i, 1] > eps else "safe"))
                        row[f"gap{eps:g}"] = np.nan if i is None else cost[i] / optimum[eps] - 1
                        row[f"curse{eps:g}"] = np.nan if i is None else p_true[i] - risk[i]  # true minus predicted risk of the chosen plan
                        row[f"unseen{eps:g}"] = np.nan if i is None else bool(unseen[i])
                    rows_out.append(row)
                print(case, regime, size, level, t, int(n.sum()), {m: round(float(np.abs(r - p_true)[mask].mean()), 4) for m, r in risks.items()}, flush=True)
                pd.DataFrame(rows_out).to_csv(OUT / f"{case}-{regime}{suffix}.csv", index=False)
