"""Failure-threshold sensitivity of the RTS-24 DC campaign (9 Nov), the design of experiments/garver/robustness_tau.py:
tau = 0.5% and 2% instead of 1%, TPM trials 0-9 at K 10-1,000, SAA trials 0-9 at K 10-100, under the global protocol
(no group cuts, NumericFocus 3, 3,600 s, 8 threads). Usage (from the repo root): robustness_tau.py TAU STAGE [args]
  reference        reference summary at TAU from truth-s0 -> data/case_b/rts24-864/tau/tau-TAU/truth_summary.csv
  fit SHARD N      TPM fits, w = 10 -> tau-TAU/days-K/trial-T
  milps SHARD N    TPM MILPs at eps 0.01 / 0.05 / 0.10
  saa SHARD N      SAA at eps 0.01 / 0.05 / 0.10
  score            -> tau-TAU/scores.csv (three-way verdicts on the reference at TAU)
"""
import glob, importlib.util, json, sys
from pathlib import Path

from tpm_for_investment_planning.case_b import garver

TAU = float(sys.argv[1])
# shortcut: the threshold is a module constant read by load_pool, so it is set before the other modules run (as Garver's
# check); give the campaign a tau argument if this becomes canonical
garver.TAU = TAU

import pandas as pd  # noqa: E402

from tpm_for_investment_planning.case_b import model, rts24  # noqa: E402

ROOT = Path("data/case_b/rts24-864")
OUT, W = ROOT / f"tau/tau-{TAU:g}", 10.0
SIZES, TRIALS, EPS = (10, 20, 50, 100, 200, 500, 1000), range(10), (0.01, 0.05, 0.10)
PLANS = garver.configurations(rts24.CANDIDATES)


def fits(shard):
    for k, t in [(k, t) for k in SIZES for t in TRIALS][shard[0]::shard[1]]:
        out = OUT / f"days-{k}" / f"trial-{t}"
        if not (out / "fit.json").exists():
            meta = rts24.fit_run(ROOT / "train-s10", ROOT / "val-s20", k, out, trial=t, components=128, conditional_weight=W)
            print(out, meta["selected"], round(meta["fit_seconds"]), flush=True)


def milps(shard):
    from tpm_for_investment_planning.case_b.milp import solve
    for f in sorted(glob.glob(str(OUT / "days-*/trial-*/fit.json")))[shard[0]::shard[1]]:
        for eps in EPS:
            path = Path(f).parent / f"milp-eps{eps:g}.json"
            if not path.exists():
                r = solve(Path(f).parent, eps, threads=8, time_limit=3600.0, cuts=False, numeric_focus=3)
                path.write_text(json.dumps(r, indent=1))
                print(path, r["status"], round(r["solve_seconds"], 1), flush=True)


def saas(shard):
    from tpm_for_investment_planning.case_b import saa
    spec = importlib.util.spec_from_file_location("rts24_campaign", "experiments/rts24/campaign.py")
    c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
    net = rts24.transition()
    for k, t in [(k, t) for k in SIZES if k <= 100 for t in TRIALS][shard[0]::shard[1]]:
        loads, avail = c.inputs(c.training_days(k, t), 10)
        for eps in EPS:
            path = OUT / f"days-{k}" / f"trial-{t}" / f"saa-eps{eps:g}.json"
            if not path.exists():
                r = saa.solve(loads, None, eps, tau=TAU, net=net, availability=avail, threads=8, time_limit=3600.0)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(r, indent=1, default=str))
                print(path, r["status"], round(r["solve_seconds"]), flush=True)


def reference():
    from tpm_for_investment_planning.case_a.evaluate import wilson
    t = rts24.load_pool(ROOT / "truth-s0").groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(PLANS)))
    out = pd.DataFrame(PLANS).assign(config_index=range(len(PLANS)), p=t["sum"] / t["size"], days=t["size"],
                                     cost=[rts24.transition().cost(p) for p in PLANS])
    out[["lo", "hi"]] = [wilson(int(a), int(b)) for a, b in zip(t["sum"], t["size"])]
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "truth_summary.csv", index=False)
    print("optimum", {e: out[out.hi <= e].cost.min() for e in EPS}, "best", out.p.min(), flush=True)


def score():
    ref = pd.read_csv(OUT / "truth_summary.csv").set_index("config_index")
    opt = {e: ref[ref.hi <= e].cost.min() if (ref.hi <= e).any() else None for e in EPS}
    rows = []
    for method, name in (("tpm", "milp"), ("saa", "saa")):
        for f in glob.glob(str(OUT / f"days-*/trial-*/{name}-eps*.json")):
            path, r = Path(f), json.loads(Path(f).read_text())
            eps = float(path.stem.rsplit("-eps", 1)[1])
            plan = (r.get("milp") or {}).get("plan") if method == "tpm" else r.get("plan")
            i = PLANS.index(plan) if plan else None
            verdict = "no plan" if i is None else ("unsafe" if ref.lo[i] > eps else ("indistinguishable" if ref.hi[i] > eps else "safe"))
            rows.append(dict(tau=TAU, method=method, days=int(path.parent.parent.name[5:]), trial=int(path.parent.name[6:]), eps=eps, status=r.get("status"),
                             seconds=r.get("solve_seconds"), plan=i, cost=None if i is None else ref.cost[i], verdict=verdict, optimum_cost=opt[eps]))
    out = pd.DataFrame(rows)
    out["safe"] = out.verdict == "safe"
    out["cost_gap"] = out.cost / out.optimum_cost - 1
    out.to_csv(OUT / "scores.csv", index=False)
    print(out.pivot_table(index=["eps", "days"], columns="method", values="safe").round(2).to_string(), flush=True)


if __name__ == "__main__":
    stage = sys.argv[2]
    shard = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    {"reference": reference, "fit": lambda: fits(shard), "milps": lambda: milps(shard), "saa": lambda: saas(shard), "score": score}[stage]()
