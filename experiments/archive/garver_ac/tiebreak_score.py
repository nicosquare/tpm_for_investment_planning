"""Score the tie-break sensitivity next to the canonical G1-AC decisions (eps_sweep_scores.csv), same AC truth.
-> data/case_b/ac/tiebreak/scores.csv (method tpm-ac-tb / tpm-dc-tb), and prints safe shares side by side."""
import glob, json
from pathlib import Path
import pandas as pd

ROOT, TAU, CORR = Path("data/case_b/ac"), 0.01, ("4-6", "2-6", "3-5", "2-5", "5-6")
ac = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob(str(ROOT / "plans/*.csv")))
plans = ac.groupby("plan").agg(ac_p=("ac_ratio", lambda x: (x > TAU).mean()))
canon = pd.read_csv(ROOT / "eps_sweep_scores.csv", dtype={"plan": str})
cost = canon.dropna(subset=["plan"]).drop_duplicates("plan").set_index("plan").cost
ref = pd.read_csv("data/case_b/reference_summary.csv")
ref["plan"] = ref[list(CORR)].astype(int).astype(str).agg("".join, axis=1)
plans = plans.join(ref.set_index("plan").cost)
rows = []
for tag in ("ac", "dc"):
    for f in glob.glob(str(ROOT / f"tiebreak/{tag}/days-*/trial-*/milp-eps*.json")):
        r = json.loads(Path(f).read_text()); plan = (r.get("milp") or {}).get("plan")
        rows.append(dict(method=f"tpm-{tag}-tb", days=int(f.split("days-")[1].split("/")[0]), trial=int(f.split("trial-")[1].split("/")[0]),
                         eps=round(r["eps"], 3), status=r["status"], plan="".join(str(plan[c]) for c in CORR) if plan else None,
                         tied=len((r.get("tiebreak") or {}).get("tied", []))))
out = pd.DataFrame(rows).merge(plans, left_on="plan", right_index=True, how="left")
assert not (out.plan.notna() & out.ac_p.isna()).any()
out["ac_safe"] = out.plan.notna() & (out.ac_p <= out.eps)
out["ac_optimum_cost"] = out.eps.map(canon.groupby("eps").ac_optimum_cost.first())
out["ac_cost_gap"] = out.cost / out.ac_optimum_cost - 1
out.to_csv(ROOT / "tiebreak/scores.csv", index=False)
both = pd.concat([canon[canon.method.str.startswith("tpm")], out])
print(both.pivot_table(index=["eps", "days"], columns="method", values="ac_safe").round(2).to_string())
print("decisions with >1 tied plan:", (out.tied > 1).groupby(out.method).mean().round(2).to_dict())
