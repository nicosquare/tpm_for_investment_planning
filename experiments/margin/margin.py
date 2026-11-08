"""TPM safety margin (a), validated stricter level (28 Oct): the conservative-SAA recipe (Luedtke & Ahmed 2008; alpha chosen
as in Pagnoncelli, Ahmed & Shapiro 2009) applied to the TPM. For each campaign fit and eps, the exact-risk TPM MILP is solved
at alpha = f x eps, f in {1/4, 1/2, 1}; each resulting plan's failure rate is measured on K validation days (the same days as
conservative SAA: validation pool, seed 1000 + trial; Case A: all 1,000 when K > 1,000), and the cheapest plan whose rate is
<= eps is kept (ties: lower rate); none passes -> no plan. The validation pools label every plan on every day, so no new
simulation is needed. Fits: the canonical campaigns (Case A and Garver joint MLE, RTS-24 w = 10), all trials.
CASE rts24 is the 1,536-plan (DC-pre-screened) record; rts24-864 the paper's 864-plan instance (DC campaign, 2 Nov).
  milps CASE SHARD N   the extra MILPs (alpha = eps/4, eps/2) -> FIT/milp-alpha<alpha>.json
  score CASE           -> data/margin/CASE.csv (one row per K, trial, eps: the margin's plan, verdict, cost gap)
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT, EPS, FRACTIONS = Path("data/margin"), (0.01, 0.05, 0.10), (0.25, 0.5, 1.0)
FITS = {"a": "data/fits/sweep-6h-k128-pool10k", "b": "data/case_b/campaign", "rts24": "data/case_b/rts24/campaign-w10",
        "rts24-864": "data/case_b/rts24-864/campaign-w10"}
RTS24 = {"rts24": ("data/case_b/rts24", "CANDIDATES_DC"), "rts24-864": ("data/case_b/rts24-864", "CANDIDATES")}  # root, list


def folders(case):
    return sorted(glob.glob(f"{FITS[case]}/days-*/trial-*/fit.json"))


def solver(case):
    if case == "a":
        from tpm_for_investment_planning.case_a.milp import solve
    else:
        from tpm_for_investment_planning.case_b.milp import solve
    return solve


def candidate(case, folder, alpha):
    """The exact-risk MILP result at sample level alpha (eps = alpha reuses the canonical file)."""
    path = Path(folder) / (f"milp-eps{alpha:g}.json" if alpha in EPS else f"milp-alpha{alpha:g}.json")
    return json.loads(path.read_text()) if path.exists() else None


def plan_key(case, r):
    m = r.get("milp") if r else None
    if not m:
        return None
    if case == "a":
        return (m["battery_option_id"], m["solar_option_id"])
    from tpm_for_investment_planning.case_b import garver, rts24
    cands = garver.CANDIDATES if case == "b" else getattr(rts24, RTS24[case][1])
    return tuple(int(m["plan"][c]) for c in cands)


def validation(case):
    """(day x plan failure table, plan key -> column, truth table keyed by plan with p, lo, hi, cost, optimum per eps)."""
    from tpm_for_investment_planning.case_b import garver
    if case == "a":
        import pyarrow.dataset as ds
        t = ds.dataset("data/studies/val-s2001/shards", format="parquet").to_table(
            columns=["sample_id", "battery_option_id", "solar_option_id", "shortfall_ratio_exceeds_threshold"]).to_pandas()
        t["key"] = list(zip(t.battery_option_id, t.solar_option_id))
        fail = t.pivot_table(index="sample_id", columns="key", values="shortfall_ratio_exceeds_threshold").sort_index()
        ref = pd.read_csv("data/studies/reference_summary.csv")
        ref["key"] = list(zip(ref.battery_option_id, ref.solar_option_id))
        truth = ref.set_index("key")[["p", "lo", "hi", "cost"]]
        return fail, truth, {e: truth[truth.hi <= e].cost.min() for e in EPS}  # interval rule (global protocol; same optima)
    if case == "b":
        from tpm_for_investment_planning.case_b.model import load_pool
        val = load_pool("data/case_b/val-s20")
        cands, ref = garver.CANDIDATES, pd.read_csv("data/case_b/reference_summary.csv")
        rule = "p"
    else:
        from tpm_for_investment_planning.case_b import rts24
        root, name = RTS24[case]
        val = rts24.load_pool(f"{root}/val-s20")
        cands, ref = getattr(rts24, name), pd.read_csv(f"{root}/truth_summary.csv")
        rule = "hi"
    plans = garver.configurations(cands)
    fail = val.pivot_table(index="date", columns="config_index", values="failure").sort_index()
    fail.columns = [tuple(int(plans[i][c]) for c in cands) for i in fail.columns]
    ref["key"] = [tuple(int(v) for v in row) for row in ref[list(cands)].to_numpy()]
    truth = ref.set_index("key")[["p", "lo", "hi", "cost"]]
    return fail, truth, {e: truth[truth[rule] <= e].cost.min() if (truth[rule] <= e).any() else np.nan for e in EPS}


if __name__ == "__main__":
    stage, case = sys.argv[1], sys.argv[2]
    if stage == "milps":
        shard, n = int(sys.argv[3]), int(sys.argv[4])
        solve = solver(case)
        alphas = sorted({f * e for e in EPS for f in FRACTIONS} - set(EPS))
        for f in folders(case)[shard::n]:
            folder = Path(f).parent
            for alpha in alphas:
                path = folder / f"milp-alpha{alpha:g}.json"
                if not path.exists():
                    r = solve(folder, alpha, threads=8, time_limit=3600.0, cuts=False, numeric_focus=3)  # global protocol (8 Nov)
                    path.write_text(json.dumps(r, indent=1))
                    print(path, r["status"], round(r["solve_seconds"], 1), flush=True)
    elif stage == "score":
        fail, truth, optimum = validation(case)
        rows = []
        for f in folders(case):
            folder = Path(f).parent
            k, t = int(folder.parent.name[5:]), int(folder.name[6:])
            days = np.random.default_rng(1000 + t).choice(len(fail), min(k, len(fail)), replace=False)
            for eps in EPS:
                cands = []
                for frac in FRACTIONS:
                    key = plan_key(case, candidate(case, folder, round(frac * eps, 6)))
                    if key is not None:
                        cands.append(dict(alpha=frac * eps, key=key, cost=truth.loc[[key]].cost.iloc[0], val_p=fail[key].iloc[days].mean()))
                ok = sorted((c for c in cands if c["val_p"] <= eps), key=lambda c: (c["cost"], c["val_p"]))
                best = ok[0] if ok else None
                row = dict(case=case, days=k, trial=t, eps=eps, candidates=len(cands), alpha=best and best["alpha"],
                           val_p=best and best["val_p"], plan=best and str(best["key"]))
                if best:
                    p, lo, hi, cost = truth.loc[[best["key"]]].iloc[0][["p", "lo", "hi", "cost"]]
                    row.update(true_p=p, verdict="unsafe" if lo > eps else ("indist." if hi > eps else "safe"), cost_gap=cost / optimum[eps] - 1)
                else:
                    row.update(verdict="no plan")
                rows.append(row)
        out = pd.DataFrame(rows)
        OUT.mkdir(parents=True, exist_ok=True)
        out.to_csv(OUT / f"{case}.csv", index=False)
        out["safe"] = out.verdict == "safe"
        print(out.pivot_table(index="days", columns="eps", values="safe", aggfunc="mean").round(2).to_string())
