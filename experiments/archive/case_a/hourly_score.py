"""Score the hourly screen and its baselines by enumerating each fit's exact risk over the 225 designs."""
import glob, json
import numpy as np, pandas as pd

ref = pd.read_csv("data/studies/reference_summary.csv").set_index(["battery_option_id", "solar_option_id"])
sources = {"daily K128": "data/fits/sweep-k128-pool10k", "hourly K128": "data/fits/ablation-hourly",
           **{name: f"data/fits/explore-hourly/{name}" for name in ("H512", "H1024", "H256-t", "H256-t25", "H256-a0")},
           **{root.split("/")[-1]: root for root in sorted(glob.glob("data/fits/explore-structure/S*"))},
           **{"R " + root.split("/")[-1]: root for root in sorted(glob.glob("data/fits/explore-resolution/*"))}}
rows = []
for name, root in sources.items():
    for d in (100, 500, 2000):
        for t in range(3):
            path = f"{root}/days-{d}/trial-{t}/risk.csv"
            if not glob.glob(path.replace("risk.csv", "fit.json")):
                continue
            r = pd.read_csv(path).set_index(["battery_option_id", "solar_option_id"]).join(ref)
            meta = json.load(open(f"{root}/days-{d}/trial-{t}/fit.json"))
            row = dict(variant=name, days=d, trial=t, mae=(r.tpm_p - r.p).abs().mean(), fit_s=meta.get("fit_seconds", np.nan))
            for eps in (0.10, 0.05, 0.01):
                ok = r[r.tpm_p <= eps]
                opt = ref[ref.p <= eps].cost.min()
                if ok.empty:
                    row.update({f"feas{eps:g}": False, f"gap{eps:g}": np.nan})
                else:
                    c = ok.sort_values("cost").iloc[0]
                    row.update({f"feas{eps:g}": c.p <= eps, f"gap{eps:g}": c.cost / opt - 1})
            rows.append(row)
t = pd.DataFrame(rows)
t.to_csv("data/fits/explore-hourly/scores.csv", index=False)
pd.set_option("display.width", 250)
print(t.groupby(["variant", "days"]).agg(n=("trial", "size"), mae=("mae", "mean"), fit_s=("fit_s", "median"),
      feas10=("feas0.1", "mean"), feas05=("feas0.05", "mean"), feas01=("feas0.01", "mean"),
      gap05=("gap0.05", "mean"), gap01=("gap0.01", "mean")).round(3).to_string())
