"""Per-plan exact truth of RTS-24 (truth-s0: 6,938 days, load draw 0) with Wilson 95% intervals and cost
-> data/case_b/rts24-864/truth_summary.csv (config_index, the corridor counts, p, lo, hi, cost)."""
from pathlib import Path

import pandas as pd

from tpm_for_investment_planning.case_a.evaluate import wilson
from tpm_for_investment_planning.case_b import garver, rts24

ROOT = Path("data/case_b/rts24-864")
plans = garver.configurations(rts24.CANDIDATES)
truth = rts24.load_pool(ROOT / "truth-s0").groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(plans)))
net = rts24.transition()
out = pd.DataFrame([{**p, "config_index": i} for i, p in enumerate(plans)])
out["p"] = truth["sum"].to_numpy() / truth["size"].to_numpy()
out[["lo", "hi"]] = [wilson(int(a), int(b)) for a, b in zip(truth["sum"], truth["size"])]
out["days"] = truth["size"].to_numpy()
out["cost"] = [net.cost(p) for p in plans]
out.to_csv(ROOT / "truth_summary.csv", index=False)
print(out.describe().round(3).to_string())
