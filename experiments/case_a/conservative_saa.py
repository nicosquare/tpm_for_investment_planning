"""Case A conservative SAA (decided 29 Oct; notes/experiments.md sections 0.0, 0.4), as Garver's
(experiments/garver/conservative_saa.py): Luedtke & Ahmed (2008), alpha chosen as in Pagnoncelli, Ahmed & Shapiro (2009).
For eps in {0.01, 0.05, 0.10}, SAA is solved at alpha in {eps/4, eps/2, eps} on the campaign's training days
(case_a.model.training_days, the days of the TPM and SAA); each candidate design's shortfall rate is measured on K
validation days (data/studies/val-s2001, every design labelled; numpy default_rng(1000 + trial), as experiments/margin),
and the cheapest design whose rate is <= eps is kept (ties: lower rate); none passes -> no plan.
SAA depends on alpha only through floor(alpha K), the shortfall days it allows, so each count is solved once: counts the
canonical campaign solved (saa-eps*.json) are reused, the rest go to CAMPAIGN/days-K/trial-t/saa-f<count>.json (Gurobi,
1 h, 9 threads, as the campaign's SAA).
  conservative_saa.py solve SHARD N [K T]   the missing counts (optionally one K and trial only)
  conservative_saa.py select                -> CAMPAIGN/conservative_saa.csv (one row per K, trial, eps: the design kept,
                                              its validation and reference rates, verdict, cost gap)
"""
import json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_a.study import option_cost

CAMPAIGN, TRAIN, VAL = Path("data/fits/sweep-6h-k128-pool10k"), "data/studies/train-s13-10k", "data/studies/val-s2001"
EPS, DAYS = (0.01, 0.05, 0.10), (10, 20, 50, 100, 200, 500, 1000)  # global protocol (8 Nov): K 10-1,000


def trials(k):
    return range(30) if k <= 100 else range(5)  # 30 trials up to K = 100, 5 beyond (global protocol)


def count(alpha, k):
    return math.floor(alpha * k + 1e-9)  # as saa_milp.build


def sources(k, t):
    """shortfall-day count -> result file: the campaign's saa-eps files first, then this run's."""
    folder = CAMPAIGN / f"days-{k}/trial-{t}"
    found = {count(e, k): folder / f"saa-eps{e:g}.json" for e in EPS}
    for e in EPS:
        for alpha in (e / 4, e / 2):
            found.setdefault(count(alpha, k), folder / f"saa-f{count(alpha, k)}.json")
    return found


def solve(jobs):
    from tpm_for_investment_planning.case_a import saa_milp
    from tpm_for_investment_planning.case_a.model import training_days
    inst = saa_milp.instance(TRAIN)
    for k, t in jobs:
        missing = {c: p for c, p in sources(k, t).items() if not p.exists()}
        if not missing:
            continue
        load, pv = saa_milp.scenario_inputs(TRAIN, training_days(TRAIN, k, t))
        for c, path in missing.items():
            result = saa_milp.solve(load, pv, (c + 0.5) / k, inst, threads=9)  # any alpha with floor(alpha k) = c
            path.write_text(json.dumps(dict(result, failure_days_allowed=c), indent=1))
            print(f"{path} status={result['status']} {result['solve_seconds']:.0f}s", flush=True)


def validation():
    """(validation day x design shortfall table, reference keyed by design, optimum cost per eps)."""
    import pyarrow.dataset as ds
    v = ds.dataset(f"{VAL}/shards", format="parquet").to_table(
        columns=["sample_id", "battery_option_id", "solar_option_id", "shortfall_ratio_exceeds_threshold"]).to_pandas()
    v["key"] = list(zip(v.battery_option_id, v.solar_option_id))
    fail = v.pivot_table(index="sample_id", columns="key", values="shortfall_ratio_exceeds_threshold").sort_index()
    ref = pd.read_csv("data/studies/reference_summary.csv")
    ref["cost"] = [option_cost(b) + option_cost(s) for b, s in zip(ref.battery_option_id, ref.solar_option_id)]  # current prices
    ref["key"] = list(zip(ref.battery_option_id, ref.solar_option_id))
    truth = ref.set_index("key")[["p", "lo", "hi", "cost"]]
    return fail, truth, {e: truth[truth.p <= e].cost.min() for e in EPS}  # optimum as experiments/margin (case a)


def select():
    fail, truth, optimum = validation()
    rows = []
    for k in DAYS:
        for t in trials(k):
            src = sources(k, t)
            days = np.random.default_rng(1000 + t).choice(len(fail), min(k, len(fail)), replace=False)
            for e in EPS:
                cands = []
                for alpha in (e / 4, e / 2, e):
                    r = json.loads(src[count(alpha, k)].read_text())
                    if r.get("battery_option_id"):  # incumbents at the time limit count, as for plain SAA
                        key = (r["battery_option_id"], r["solar_option_id"])
                        cands.append(dict(alpha=alpha, key=key, cost=truth.cost[key], val_p=fail[key].iloc[days].mean()))
                ok = sorted((c for c in cands if c["val_p"] <= e), key=lambda c: (c["cost"], c["val_p"]))
                best = ok[0] if ok else None
                row = dict(method="saa-c", days=k, trial=t, eps=e, candidates=len(cands), alpha=best and best["alpha"],
                           val_p=best and best["val_p"], plan=best and str(best["key"]))
                if best:
                    p, lo, hi, cost = truth.loc[[best["key"]]].iloc[0][["p", "lo", "hi", "cost"]]
                    row.update(true_p=p, verdict="unsafe" if lo > e else ("indist." if hi > e else "safe"), cost_gap=cost / optimum[e] - 1)
                else:
                    row.update(verdict="no plan")
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(CAMPAIGN / "conservative_saa.csv", index=False)
    out["safe"] = out.verdict == "safe"
    print(out.pivot_table(index="eps", columns="days", values="safe").round(2).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        shard, n = int(sys.argv[2]), int(sys.argv[3])
        jobs = [(int(sys.argv[4]), int(sys.argv[5]))] if len(sys.argv) > 4 else [(k, t) for k in DAYS for t in trials(k)][shard::n]
        solve(jobs)
    else:
        select()
