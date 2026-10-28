"""Case A design choice: how finely to resolve the day's uncertainty (notes/case_a_instance.md, "6-hour blocks").
One-level C = 128 TPMs with the day's GHI and load in blocks of 24 / 6 / 4 / 2 / 1 hours, scored by enumerating each
fit's exact risk over the 225 designs against the reference (risk error rises with the number of values per day).

  fit RES[,RES...]   500 and 2,000 days x trials 0-2, plus 5,000 days (trials 0-2) and the whole 10,000-day pool
                     (trial 0) -> data/fits/explore-resolution/<res>/days-d/trial-t   (RES: daily, 6h, 4h, 2h, hourly)
  score              -> data/fits/explore-resolution/scores.csv
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/fits/explore-resolution")
RUNS = [(d, t) for d in (500, 2000, 5000) for t in range(3)] + [(10000, 0)]

if __name__ == "__main__":
    if sys.argv[1] == "fit":
        from tpm_for_investment_planning.case_a.model import fit_run
        for res in sys.argv[2].split(","):
            for days, trial in RUNS:
                out = ROOT / res / f"days-{days}" / f"trial-{trial}"
                if not (out / "fit.json").exists():
                    fit_run("data/studies/train-s13-10k", "data/studies/val-s2001", days, out, trial, 128, res)
                    print("done", res, days, trial, flush=True)
    elif sys.argv[1] == "score":
        ref = pd.read_csv("data/studies/reference_summary.csv").set_index(["battery_option_id", "solar_option_id"])
        rows = []
        for path in sorted(glob.glob(str(ROOT / "*/days-*/trial-*/risk.csv"))):
            folder = Path(path).parent
            r = pd.read_csv(path).set_index(["battery_option_id", "solar_option_id"]).join(ref)
            row = dict(resolution=folder.parts[-3], days=int(folder.parent.name[5:]), trial=int(folder.name[6:]),
                       mae=(r.tpm_p - r.p).abs().mean(), fit_s=json.loads((folder / "fit.json").read_text()).get("fit_seconds", np.nan))
            for eps in (0.10, 0.05, 0.01):
                ok = r[r.tpm_p <= eps]
                opt = ref[ref.p <= eps].cost.min()
                c = ok.sort_values("cost").iloc[0] if len(ok) else None
                row.update({f"feas{eps:g}": c is not None and c.p <= eps, f"gap{eps:g}": np.nan if c is None else c.cost / opt - 1})
            rows.append(row)
        t = pd.DataFrame(rows)
        t.to_csv(ROOT / "scores.csv", index=False)
        print(t.groupby(["resolution", "days"]).agg(n=("trial", "size"), mae=("mae", "mean"), feas05=("feas0.05", "mean")).round(3).to_string())
