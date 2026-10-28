"""G2 calibration probe at D = 15 (design section 5.3): does the risk still separate plausible plans at eps
0.10 / 0.05 / 0.01, and does C = 128 suffice (vs 256)? Stages (from the g2 worktree):
  panel                   per D: share of panel plans with empirical risk <= eps, and their cheapest cost
  fit C DAYS [D]          G2-D fit (default D = 15), trial 0 (GPU if visible) -> data/case_b/g2/probe[/g2-D]/C<C>/days-<DAYS>/trial-0
                          (the first D = 15 probe used probe/C<C>/...; other D go under probe/g2-D/)
  milp                    MILPs with cuts at the three eps for every probe fit
  truth                   truth of the returned plans (cache data/case_b/g2/truth/g2-D) and a summary table
"""
import glob, json, sys
from pathlib import Path

import pandas as pd

from tpm_for_investment_planning.case_b import g2, garver

ROOT, EPS = Path("data/case_b/g2"), (0.01, 0.05, 0.10)

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "panel":
        for d in (5, 8, 11, 15):
            rows = g2.load_pool(ROOT / f"g2-{d}/panel-s20")
            corridors = list(garver.INSTANCES[f"g2-{d}"])
            risk = rows.groupby(corridors).failure.mean().reset_index()
            risk["cost"] = [garver.investment_cost(dict(zip(corridors, r))) for r in risk[corridors].to_numpy()]
            print(f"D={d}: panel risk quantiles {risk.failure.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist()}", flush=True)
            for eps in EPS:
                ok = risk[risk.failure <= eps]
                print(f"  eps={eps}: {len(ok)}/{len(risk)} panel plans meet it; cheapest {ok.cost.min() if len(ok) else None}", flush=True)
    elif stage == "fit":
        c, days, d = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 15
        out = ROOT / ("probe" if d == 15 else f"probe/g2-{d}") / f"C{c}/days-{days}/trial-0"
        if not (out / "fit.json").exists():
            meta = g2.fit_run(f"g2-{d}", ROOT / f"g2-{d}/train-s10", ROOT / f"g2-{d}/panel-s20", days, out, components=c)
            print(out, meta["selected"], round(meta["fit_seconds"]), flush=True)
    elif stage == "milp":
        from tpm_for_investment_planning.case_b.milp import solve
        for fit in sorted(glob.glob(str(ROOT / "probe/**/days-*/trial-0/fit.json"), recursive=True)):
            for eps in EPS:
                path = Path(fit).parent / f"milp-eps{eps:g}.json"
                if not path.exists():
                    r = solve(Path(fit).parent, eps, threads=4, cuts=True)
                    path.write_text(json.dumps(r, indent=1))
                    print(path, r["status"], round(r["solve_seconds"], 1), (r.get("milp") or {}).get("cost"), flush=True)
    elif stage == "truth":
        found = []
        for path in sorted(glob.glob(str(ROOT / "probe/**/days-*/trial-0/milp-eps*.json"), recursive=True)):
            r = json.loads(Path(path).read_text())
            plan = (r.get("milp") or {}).get("plan")
            instance = json.loads((Path(path).parent / "fit.json").read_text())["instance"]
            found.append(dict(instance=instance, fit=path.split("probe/")[1].rsplit("/", 1)[0], eps=r["eps"], status=r["status"], seconds=r["solve_seconds"],
                              binaries=r["size"]["binaries"], plan=plan and g2.code(plan), model_p=(r.get("milp") or {}).get("exact_p"),
                              cost=(r.get("milp") or {}).get("cost")))
        found = pd.DataFrame(found)
        truth = []
        for instance, group in found.groupby("instance"):
            plans = [dict(zip(garver.INSTANCES[instance], map(int, c))) for c in group.plan.dropna().unique()]
            truth.append(g2.truth(ROOT / f"truth/{instance}", plans, EPS).assign(instance=instance))
        truth = pd.concat(truth).set_index(["instance", "plan"])
        out = found.join(truth[["p", "lo", "hi"]], on=["instance", "plan"])
        out.to_csv(ROOT / "probe/summary.csv", index=False)
        print(out.round(4).to_string(), flush=True)
