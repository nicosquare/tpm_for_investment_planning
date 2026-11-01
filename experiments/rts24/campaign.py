"""RTS-24 campaign (26 Oct; notes/case_b_rts24_design.md). Stages (run from the repo root; experiments/rts24/pipeline.py drives them):
  fits SHARD N      TPM C = 128 at K in SIZES, trials 0-29 (trial 0: the first K days, t: a seed-t draw), one process
                    per GPU; checkpoint on the 2,000-day validation pool -> campaign/days-K/trial-t/
  milps SHARD N     MILPs with group cuts and tie-break at the three eps
  saa SHARD N       plain and conservative SAA (alpha in {eps/4, eps/2, eps}, validated on K independent validation
                    days, seed 1000 + t) on the same training days; 10 trials up to 100 days, 5 beyond; 1-hour limit
  score             every decision against the exact truth (all 6,938 days, load draw 0) -> campaign/scores.csv
Pools: train-s10 (2,000 days), val-s20 (2,000 days), truth-s0 (6,938 days), every plan on every day.
W=<w> (env): TPM fits and MILPs with joint NLL + w x conditional NLL of failure (26 Oct, w = 10 canonical for RTS-24:
joint MLE alone drifts from accurate risks, see notes) in campaign-w<w>/; SAA always in campaign/, scored with them."""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import garver, model, rts24

ROOT = Path("data/case_b/rts24-864")
W = float(os.environ.get("W", 0))
SAA_OUT = ROOT / "campaign"
OUT = SAA_OUT if not W else ROOT / f"campaign-w{W:g}"
SIZES, EPS = (10, 20, 50, 100, 200, 500, 1000), (0.01, 0.05, 0.10)
PLANS = garver.configurations(rts24.CANDIDATES)


def jobs(trials_for, shard):
    return [(k, t) for k in SIZES for t in trials_for(k)][shard[0]::shard[1]]


def training_days(k, t):
    """The (seed, date) training days of (K, trial), as the TPM fit uses them (model.training_days on the pool)."""
    all_days = []
    for chunk in range(4):
        all_days += [(10, d) for d in rts24.day_summaries(10, chunk).index]
    pool = pd.DataFrame(dict(day=all_days))
    return model.training_days(pool, k, t)


def inputs(days, seed):
    """Loads and availability (K x 24) of the given (seed, date) days, in order."""
    net = rts24.transition()
    position = {d: i for i, d in enumerate(model._weather()["temperature"].index)}
    per_chunk = {}
    rows = []
    for _, date in days:
        chunk = position[date] // 500
        if chunk not in per_chunk:
            per_chunk[chunk] = rts24.day_inputs(net, seed, chunk)
        dates, loads, avail = per_chunk[chunk]
        k = dates.get_loc(date)
        rows.append(({b: v[k] for b, v in loads.items()}, {h: v[k] for h, v in avail.items()}))
    return {b: np.array([r[0][b] for r in rows]) for b in rows[0][0]}, {h: np.array([r[1][h] for r in rows]) for h in rows[0][1]}


if __name__ == "__main__":
    stage = sys.argv[1]
    shard = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    if stage == "fits":
        import time
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        train, val = rts24.load_pool(ROOT / "train-s10"), rts24.load_pool(ROOT / "val-s20")
        validation = rts24.empirical_risk(val)
        for k, t in jobs(lambda k: range(30), shard):
            out = OUT / f"days-{k}" / f"trial-{t}"
            if (out / "fit.json").exists():
                continue
            rows = model.rows_tensor(train, model.training_days(train, k, t), candidates=rts24.CANDIDATES).to(device)
            started = time.perf_counter()
            fitted, best, history = model.fit(rows, validation, components=128, uncertainty="6h", candidates=rts24.CANDIDATES,
                                              widths=rts24.WIDTHS, conditional_weight=W)
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{**p, "config_index": i, "tpm_p": r} for i, (p, r) in
                          enumerate(zip(PLANS, model.conditional_risk(fitted, None, rts24.CANDIDATES)))]).to_csv(out / "risk.csv", index=False)
            torch.save(fitted.state_dict(), out / "model.pt")
            (out / "fit.json").write_text(json.dumps(dict(instance="rts24", days=k, trial=t, rows=len(rows), components=128, conditional_weight=W, features="base",
                                                          uncertainty="6h", widths=list(rts24.WIDTHS), device=device,
                                                          fit_seconds=time.perf_counter() - started, selected=best, history=history), indent=1))
            print(out, best, flush=True)
    elif stage == "milps":
        from tpm_for_investment_planning.case_b.milp import solve
        for k, t in jobs(lambda k: range(30), shard):
            folder = OUT / f"days-{k}" / f"trial-{t}"
            for eps in EPS:
                path = folder / f"milp-eps{eps:g}.json"
                if (folder / "fit.json").exists() and not path.exists():
                    r = solve(folder, eps, threads=3, cuts=True)
                    path.write_text(json.dumps(r, indent=1))
                    print(path, r["status"], round(r["solve_seconds"], 1), flush=True)
    elif stage == "saa":
        from tpm_for_investment_planning.case_b import saa
        net = rts24.transition()
        val_days = []
        for chunk in range(4):
            val_days += [(20, d) for d in rts24.day_summaries(20, chunk).index]
        for k, t in jobs(lambda k: range(10) if k <= 100 else range(5), shard):
            folder = SAA_OUT / f"days-{k}" / f"trial-{t}"  # SAA does not depend on w
            if all((folder / f"{name}-eps{eps:g}.json").exists() for name in ("saa", "saac") for eps in EPS):
                continue
            loads, avail = inputs(training_days(k, t), 10)
            pick = np.random.default_rng(1000 + t).choice(len(val_days), k, replace=False)
            val_loads, val_avail = inputs([val_days[i] for i in sorted(pick)], 20)
            solved = {}
            folder.mkdir(parents=True, exist_ok=True)
            for eps in EPS:
                r = saa.conservative(loads, None, val_loads, val_avail, eps, solved=solved, net=net, availability=avail,
                                     threads=9, time_limit=3600.0)
                plain = solved[int(np.floor(eps * k + 1e-9))]
                (folder / f"saa-eps{eps:g}.json").write_text(json.dumps(plain, indent=1, default=str))
                (folder / f"saac-eps{eps:g}.json").write_text(json.dumps(r, indent=1, default=str))
                print(folder, eps, plain["status"], round(plain["solve_seconds"]), (r["choice"] or {}).get("cost"), flush=True)
    elif stage == "score":
        from tpm_for_investment_planning.case_a.evaluate import wilson
        truth = rts24.load_pool(ROOT / "truth-s0").groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(PLANS)))
        p = (truth["sum"] / truth["size"]).to_numpy()
        lohi = np.array([wilson(int(a), int(b)) for a, b in zip(truth["sum"], truth["size"])])
        net = rts24.transition()
        cost = np.array([net.cost(x) for x in PLANS])
        optimum = {eps: cost[lohi[:, 1] <= eps].min() if (lohi[:, 1] <= eps).any() else np.nan for eps in EPS}  # cheapest plan safe with confidence; nan: none
        print("DC optimum (cheapest plan with interval below eps):", optimum, "best plan", p.min().round(4), lohi[p.argmin()].round(4), flush=True)
        rows = []
        paths = [*OUT.glob("days-*/trial-*/milp-eps*.json"), *SAA_OUT.glob("days-*/trial-*/saa-eps*.json"),
                 *SAA_OUT.glob("days-*/trial-*/saac-eps*.json")]
        for path in paths:
            method = path.name.split("-eps")[0]
            if method not in ("milp", "saa", "saac"):
                continue
            r = json.loads(path.read_text())
            plan = (r.get("milp") or {}).get("plan") if method == "milp" else (r.get("plan") if method == "saa" else (r.get("choice") or {}).get("plan"))
            i = PLANS.index(plan) if plan else None
            eps = float(path.stem.split("-eps")[1])  # plain SAA files store the solver's alpha = (count + 0.5) / K as eps
            verdict = "no plan" if i is None else ("unsafe" if lohi[i, 0] > eps else ("indistinguishable" if lohi[i, 1] > eps else "safe"))
            rows.append(dict(method={"milp": "tpm", "saa": "saa", "saac": "saa-c"}[method], days=int(path.parent.parent.name[5:]),
                             trial=int(path.parent.name[6:]), eps=eps, status=r.get("status"), seconds=r.get("solve_seconds"),
                             plan=i, cost=cost[i] if i is not None else None, true_p=p[i] if i is not None else None, verdict=verdict,
                             optimum_cost=optimum[eps]))
        out = pd.DataFrame(rows)
        out["safe"] = out.verdict == "safe"
        out["cost_gap"] = out.cost / out.optimum_cost - 1
        out.to_csv(OUT / "scores.csv", index=False)
        print(out.pivot_table(index=["eps", "days"], columns="method", values="safe").round(2).to_string(), flush=True)
