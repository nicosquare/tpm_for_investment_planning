"""Score G1-AC over eps 0.01-0.10 (22-23 Oct): TPM-AC and TPM-DC with the canonical tie-break (tiebreak/{ac,dc}), and SAA-DC (DC campaign, 3 eps only) under AC truth (plans/*.csv, after the extension).
-> data/case_b/ac/eps_sweep_scores.csv, one row per (method, days, trial, eps)."""
import glob, json
from pathlib import Path
import pandas as pd

from tpm_for_investment_planning.case_a.evaluate import wilson

ROOT, TAU = Path("data/case_b/ac"), 0.01
CORR = ("4-6", "2-6", "3-5", "2-5", "5-6")


def decisions(pattern, method):
    rows = []
    for f in glob.glob(pattern):
        r = json.loads(Path(f).read_text()); plan = (r.get("milp") or {}).get("plan") or r.get("plan")  # SAA files: top-level plan
        rows.append(dict(method=method, days=int(f.split("days-")[1].split("/")[0]), trial=int(f.split("trial-")[1].split("/")[0]),
                         eps=round(float(f.rsplit("-eps", 1)[1][:-5]), 3), status=r["status"], plan="".join(str(plan[c]) for c in CORR) if plan else None))
    return rows


# Global protocol (9 Nov): TPM-AC and TPM-DC on the DC trial scenarios (protocol/{ac,dc}, K 10-1,000, the re-time's uncut
# solves), SAA-DC and conservative SAA-DC (the DC campaign's decisions), Wilson three-way verdicts on the AC reference;
# the optimum is the cheapest plan whose interval lies below eps. The earlier scorings are eps_sweep_scores-oct.csv.
rows = decisions(str(ROOT / "protocol/ac/days-*/trial-*/milp-eps*.json"), "tpm-ac") + decisions(str(ROOT / "protocol/dc/days-*/trial-*/milp-eps*.json"), "tpm-dc") \
     + decisions("data/case_b/campaign/days-*/trial-*/saa-eps*.json", "saa-dc")
for r in pd.read_csv("data/case_b/conservative_saa.csv", dtype={"plan": str}).to_dict("records"):
    rows.append(dict(method="saa-c-dc", days=int(r["days"]), trial=int(r["trial"]), eps=round(r["eps"], 3), status=None,
                     plan=r["plan"] if isinstance(r["plan"], str) else None))
out = pd.DataFrame(rows)
ac = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob(str(ROOT / "plans/*.csv")))
ac["failure"] = (ac.ac_ratio > TAU) | (ac.unresolved_hours > 0)
plans = ac.groupby("plan").agg(k=("failure", "sum"), ac_days=("date", "size"))
plans["ac_p"] = plans.k / plans.ac_days
plans["ac_lo"], plans["ac_hi"] = zip(*[wilson(int(a), int(b)) for a, b in zip(plans.k, plans.ac_days)])
ref = pd.read_csv("data/case_b/reference_summary.csv")
ref["plan"] = ref[list(CORR)].astype(int).astype(str).agg("".join, axis=1)
plans = plans.join(ref.set_index("plan")[["cost", "p"]].rename(columns={"p": "dc_p"}))
assert len(plans) == 96 and plans.cost.notna().all()
optimum = {e: plans[plans.ac_hi <= e].cost.min() for e in out.eps.unique()}
out = out.merge(plans.drop(columns="k"), left_on="plan", right_index=True, how="left")
assert not (out.plan.notna() & out.ac_p.isna()).any()
out["verdict"] = ["no plan" if pd.isna(lo) else ("unsafe" if lo > e else ("indistinguishable" if hi > e else "safe"))
                  for lo, hi, e in zip(out.ac_lo, out.ac_hi, out.eps)]
out["ac_optimum_cost"] = out.eps.map(optimum)
out["ac_safe"] = out.verdict == "safe"
out["ac_cost_gap"] = out.cost / out.ac_optimum_cost - 1
out.sort_values(["eps", "days", "method", "trial"]).to_csv(ROOT / "eps_sweep_scores.csv", index=False)
print("AC optimum cost:", {k: optimum[k] for k in sorted(optimum)})
print(out.pivot_table(index=["eps", "method"], columns="days", values="ac_safe").round(2).to_string())
