"""Score G1-AC over eps 0.01-0.10 (22-23 Oct): TPM-AC and TPM-DC with the canonical tie-break (tiebreak/{ac,dc}), and SAA-DC (DC campaign, 3 eps only) under AC truth (plans/*.csv, after the extension).
-> data/case_b/ac/eps_sweep_scores.csv, one row per (method, days, trial, eps)."""
import glob, json
from pathlib import Path
import pandas as pd

ROOT, TAU = Path("data/case_b/ac"), 0.01
CORR = ("4-6", "2-6", "3-5", "2-5", "5-6")


def decisions(pattern, method):
    rows = []
    for f in glob.glob(pattern):
        r = json.loads(Path(f).read_text()); plan = (r.get("milp") or {}).get("plan") or r.get("plan")  # SAA files: top-level plan
        rows.append(dict(method=method, days=int(f.split("days-")[1].split("/")[0]), trial=int(f.split("trial-")[1].split("/")[0]),
                         eps=round(r["eps"], 3), status=r["status"], plan="".join(str(plan[c]) for c in CORR) if plan else None))
    return rows


# TPM decisions with the canonical tie-break (tiebreak/run.py, 23 Oct); the earlier ones, solver-picked among equal-cost
# plans, are scored in eps_sweep_scores-notb.csv (full-campaign/, eps-sweep/ and the DC campaign's milp-notb-eps*.json).
rows = decisions(str(ROOT / "tiebreak/ac/days-*/trial-*/milp-eps*.json"), "tpm-ac") + decisions(str(ROOT / "tiebreak/dc/days-*/trial-*/milp-eps*.json"), "tpm-dc") \
     + decisions("data/case_b/campaign/days-*/trial-*/saa-eps*.json", "saa-dc")
out = pd.DataFrame(rows)
out = out[out.days <= 500]
ac = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob(str(ROOT / "plans/*.csv")))
plans = ac.groupby("plan").agg(ac_p=("ac_ratio", lambda x: (x > TAU).mean()), ac_days=("date", "size"))
ref = pd.read_csv("data/case_b/reference_summary.csv")
ref["plan"] = ref[list(CORR)].astype(int).astype(str).agg("".join, axis=1)
plans = plans.join(ref.set_index("plan")[["cost", "p"]].rename(columns={"p": "dc_p"}))
assert len(plans) == 96 and plans.cost.notna().all()
optimum = {e: plans[plans.ac_p <= e].cost.min() for e in out.eps.unique()}
out = out.merge(plans, left_on="plan", right_index=True, how="left")
assert not (out.plan.notna() & out.ac_p.isna()).any()
out["ac_optimum_cost"] = out.eps.map(optimum)
out["ac_safe"] = out.plan.notna() & (out.ac_p <= out.eps)
out["ac_cost_gap"] = out.cost / out.ac_optimum_cost - 1
out.sort_values(["eps", "days", "method", "trial"]).to_csv(ROOT / "eps_sweep_scores.csv", index=False)
print("AC optimum cost:", {k: optimum[k] for k in sorted(optimum)})
print(out.pivot_table(index=["eps", "method"], columns="days", values="ac_safe").round(2).to_string())
