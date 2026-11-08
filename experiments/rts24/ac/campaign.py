"""RTS-24 AC campaign (30 Oct), as Garver-AC: TPM-AC trained on the AC labels (labels.py: all 864 plans on the 2,000
training days and 100 validation days), and every TPM-AC, TPM-DC and SAA-DC decision scored under the AC truth (truth.py).
Fits as the DC campaign (C = 128, 6-hour blocks, loss joint NLL + 10 x NLL(failure | plan)), checkpoint on every
labelled AC validation day (8 Nov refit: the 2,000-day validation pool; the 30 Oct fits used its first 100 days, one
winter, and are kept in ac/campaign-val100/). Trial 0 uses the first K days, the DC campaign's trial 0; trial t a seed-t draw from the 2,000 labelled
days, the same days as the DC campaign's trial t (refit 1 Nov; the 1,000-day run is in ac/campaign-pool1000/). A day fails when more than 1% of its energy is shed or an hour does not converge.
  fits SHARD N    -> data/case_b/rts24-864/ac/campaign/days-K/trial-T (risk.csv, model.pt, fit.json)
  milps SHARD N   exact-risk TPM-AC MILPs (group cuts, tie-break) at eps 0.01 / 0.05 / 0.10
  score           TPM-AC, TPM-DC (campaign-w10), SAA-DC and conservative SAA-DC (campaign) under the AC truth, three-way
                  verdicts on Wilson intervals -> data/case_b/rts24-864/ac/scores.csv
Run through experiments/rts24/pipeline.py (ac-fits, ac-milps, ac-score).
"""
import glob, json, sys, time
from pathlib import Path

import pandas as pd

from tpm_for_investment_planning.case_b import garver, model, rts24

ROOT = Path("data/case_b/rts24-864")
AC, OUT = ROOT / "ac", ROOT / "ac/campaign"
TAU, W, SIZES, EPS = 0.01, 10.0, (10, 20, 50, 100, 200, 500, 1000), (0.01, 0.05, 0.10)
PLANS = garver.configurations(rts24.CANDIDATES)


def frame(pool):
    """Labelled (day, plan) rows of one AC pool, in rts24.load_pool's layout (plan columns, failure, u0 ... u11)."""
    t = pd.concat(pd.read_csv(f) for f in glob.glob(str(AC / "labels/shard-*.csv")))
    t = t[t.pool == pool]
    seed = int(t.seed.iloc[0])
    u = pd.concat(rts24.day_summaries(seed, c) for c in sorted(set(t.position // 500)))
    t["date"] = pd.to_datetime(t.date)
    t["day"] = list(zip(t.seed, t.date))
    t["failure"] = ((t.ac_ratio > TAU) | (t.unresolved_hours > 0)).astype(float)
    plans = pd.DataFrame(PLANS)
    return pd.concat([t.reset_index(drop=True), plans.loc[t.config_index].reset_index(drop=True),
                      u.loc[t.date].reset_index(drop=True)], axis=1)


def fits(shard):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = frame("train")
    validation = rts24.empirical_risk(frame("val"))
    for k, t in [(k, t) for k in SIZES for t in range(30)][shard[0]::shard[1]]:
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
        (out / "fit.json").write_text(json.dumps(dict(instance="rts24", physics="ac", days=k, trial=t, rows=len(rows), components=128,
                                                      conditional_weight=W, features="base", uncertainty="6h", widths=list(rts24.WIDTHS),
                                                      device=device, fit_seconds=time.perf_counter() - started, selected=best,
                                                      history=history), indent=1))
        print(out, best, flush=True)


def milps(shard):
    from tpm_for_investment_planning.case_b.milp import solve
    for f in sorted(glob.glob(str(OUT / "days-*/trial-*/fit.json")))[shard[0]::shard[1]]:
        folder = Path(f).parent
        for eps in EPS:
            path = folder / f"milp-eps{eps:g}.json"
            if not path.exists():
                r = solve(folder, eps, threads=3, cuts=True)
                path.write_text(json.dumps(r, indent=1))
                print(path, r["status"], round(r["solve_seconds"], 1), flush=True)


def score():
    from tpm_for_investment_planning.case_a.evaluate import wilson
    truth = pd.concat(pd.read_csv(f) for f in glob.glob(str(AC / "truth/shard-*.csv"))).drop_duplicates(["position", "config_index"])
    truth["failure"] = (truth.ac_ratio > TAU) | (truth.unresolved_hours > 0)
    per = truth.groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(PLANS)))
    lohi = {i: wilson(int(a), int(b)) for i, (a, b) in per.iterrows()}
    net = rts24.transition()
    cost = [net.cost(x) for x in PLANS]
    optimum = {e: min(cost[i] for i in lohi if lohi[i][1] <= e) if any(lohi[i][1] <= e for i in lohi) else None for e in EPS}
    sources = [("tpm-ac", OUT, "milp"), ("tpm-dc", ROOT / "campaign-w10", "milp"), ("saa-dc", ROOT / "campaign", "saa"),
               ("saa-c-dc", ROOT / "campaign", "saac")]
    rows = []
    for method, folder, prefix in sources:
        for path in glob.glob(str(folder / f"days-*/trial-*/{prefix}-eps*.json")):
            path = Path(path)
            r = json.loads(path.read_text())
            plan = {"milp": (r.get("milp") or {}).get("plan"), "saa": r.get("plan"), "saac": (r.get("choice") or {}).get("plan")}[prefix]
            i = PLANS.index(plan) if plan else None
            eps = float(path.stem.split("-eps")[1])
            lo, hi = lohi[i] if i is not None else (None, None)
            verdict = "no plan" if i is None else ("unsafe" if lo > eps else ("indistinguishable" if hi > eps else "safe"))
            rows.append(dict(method=method, days=int(path.parent.parent.name[5:]), trial=int(path.parent.name[6:]), eps=eps,
                             plan=i, cost=cost[i] if i is not None else None, ac_p=per["sum"][i] / per["size"][i] if i is not None else None,
                             ac_days=per["size"][i] if i is not None else None, verdict=verdict, optimum_cost=optimum[eps]))
    out = pd.DataFrame(rows)
    out["safe"] = out.verdict == "safe"
    out["cost_gap"] = out.cost / out.optimum_cost - 1
    out.to_csv(AC / "scores.csv", index=False)
    print("AC optimum (cheapest plan with interval below eps):", optimum)
    print(out.pivot_table(index=["eps", "days"], columns="method", values="safe").round(2).to_string(), flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    shard = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    {"fits": lambda: fits(shard), "milps": lambda: milps(shard), "score": score}[stage]()
