"""RTS-24 capacity check (26 Oct): is the TPM's ~0.02 error floor at 1,000 days the price of C = 128?
Stages (run from the repo root):
  fit C T       TPM with C components on the campaign's 1,000-day trial T (same days, same 2,000-day validation)
                -> capacity/C<C>/trial-T
  milps         MILPs (cuts, tie-break) at the three eps for every capacity fit
  score         error against the exact truth (MAE over the 1,536 plans, and over plans with true risk <= 0.15) and
                verdicts, for C = 128 (campaign) and the capacity fits
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import garver, rts24

ROOT = Path("data/case_b/rts24")
OUT, EPS = ROOT / "capacity", (0.01, 0.05, 0.10)

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "fit":
        c, t = int(sys.argv[2]), int(sys.argv[3])
        out = OUT / f"C{c}/trial-{t}"
        if not (out / "fit.json").exists():
            meta = rts24.fit_run(ROOT / "train-s10", ROOT / "val-s20", 1000, out, trial=t, components=c, candidates=rts24.CANDIDATES_DC)
            print(out, meta["selected"], round(meta["fit_seconds"]), flush=True)
    elif stage == "milps":
        from tpm_for_investment_planning.case_b.milp import solve
        for fit in sorted(glob.glob(str(OUT / "C*/trial-*/fit.json"))):
            for eps in EPS:
                path = Path(fit).parent / f"milp-eps{eps:g}.json"
                if not path.exists():
                    r = solve(Path(fit).parent, eps, threads=3, cuts=True)
                    path.write_text(json.dumps(r, indent=1))
                    print(path, r["status"], round(r["solve_seconds"], 1), flush=True)
    elif stage == "score":
        from tpm_for_investment_planning.case_a.evaluate import wilson
        plans = garver.configurations(rts24.CANDIDATES_DC)
        truth = rts24.load_pool(ROOT / "truth-s0").groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(plans)))
        p = (truth["sum"] / truth["size"]).to_numpy()
        lohi = np.array([wilson(int(a), int(b)) for a, b in zip(truth["sum"], truth["size"])])
        cost = np.array([rts24.transition().cost(x) for x in plans])
        rows = []
        folders = [(128, f) for f in sorted(glob.glob(str(ROOT / "campaign/days-1000/trial-[0-4]")))]
        folders += [(int(f.split("/C")[1].split("/")[0]), f) for f in sorted(glob.glob(str(OUT / "C*/trial-*")))]
        for c, folder in folders:
            if not Path(folder, "fit.json").exists():
                continue
            model_p = pd.read_csv(Path(folder, "risk.csv")).sort_values("config_index").tpm_p.to_numpy()
            low = p <= 0.15
            row = dict(C=c, trial=int(folder.rsplit("-", 1)[1]), mae=np.abs(model_p - p).mean(), mae_low=np.abs(model_p - p)[low].mean(),
                       min_model_p=model_p.min(), fit_seconds=json.loads(Path(folder, "fit.json").read_text())["fit_seconds"])
            for eps in EPS:
                path = Path(folder, f"milp-eps{eps:g}.json")
                if path.exists():
                    r = json.loads(path.read_text())
                    plan = (r.get("milp") or {}).get("plan")
                    i = plans.index(plan) if plan else None
                    row[f"eps{eps:g}"] = "no plan" if i is None else ("unsafe" if lohi[i, 0] > eps else ("indist." if lohi[i, 1] > eps else "safe"))
                    row[f"s{eps:g}"] = round(r["solve_seconds"], 1)
            rows.append(row)
        out = pd.DataFrame(rows)
        out.to_csv(OUT / "scores.csv", index=False)
        print(out.round(4).to_string(), flush=True)
        print(out.groupby("C")[["mae", "mae_low", "min_model_p", "fit_seconds"]].median().round(4).to_string(), flush=True)
