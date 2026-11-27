"""Largest over-estimate of the inadequacy probability by the nine-knot encoding (26 Nov, for Reviewer 4, comment 4.1).

The relaxed limit uses a fixed delta = 0.25 (encoding.PWL_MARGIN). It excludes no plan that is feasible under the
native SPN if delta >= max over plans of log(pwl9 risk / exact risk). This script re-measures that maximum on every
candidate plan of every fit the paper's results use: the three DC campaigns and the two AC campaigns (TPM-AC), K in
10..1,000, 30 fits each. One encoding.risk_table per fit set; no solver.

    python experiments/encoding/remeasure.py run       # writes data/experiments/encoding/remeasure/<name>_risks.csv
    python experiments/encoding/remeasure.py summary   # writes data/experiments/encoding/remeasure/summary.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.encoding import PWL_MARGIN, risk_table

GRID = (10, 20, 50, 100, 200, 500, 1000)
OUT = Path("data/experiments/encoding/remeasure")
FITS = {  # name: (encoding case, fit folder), the folders of experiments/paper_assets/results.py and experiments/margin/margin.py
    "gep_dc": ("a", "data/fits/sweep-6h-k128-pool10k"),
    "garver_dc": ("b", "data/case_b/campaign"),
    "rts24_dc": ("rts24", "data/case_b/rts24-864/campaign-w10"),
    "garver_ac": ("b", "data/case_b/ac/protocol/ac"),
    "rts24_ac": ("rts24", "data/case_b/rts24-864/ac/campaign"),
}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (case, folder) in FITS.items():
        target = OUT / f"{name}_risks.csv"
        if not target.exists():  # resumable: one finished table per fit set
            print(name, flush=True)
            risk_table(case, folder, target)


def summary():
    rows = []
    for name in FITS:
        t = pd.read_csv(OUT / f"{name}_risks.csv")
        t = t[t.days.isin(GRID)]
        assert t.groupby("days").trial.nunique().eq(30).all() and t.days.nunique() == len(GRID), name
        r = np.log(t.pwl9 / t.exact)
        rows.append(dict(fits=name, plans_x_fits=len(t), max_overestimate=r.max(), max_underestimate=-r.min(),
                         below_delta=bool(r.max() < PWL_MARGIN)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "summary.csv", index=False)
    print(out.round(4).to_string(index=False))
    print(f"largest over-estimate over all fit sets: {out.max_overestimate.max():.4f} (delta = {PWL_MARGIN})")


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
