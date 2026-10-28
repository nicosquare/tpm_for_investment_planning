import logging, warnings
logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
import numpy as np
from pypower.api import ppoption, runopf
from tpm_for_investment_planning.case_b import acopf, garver, model
dates, cf, loads = model.day_hours(0, 3)
diffs = []
for code in ("02100", "20100", "01100"):
    plan = dict(zip(garver.CANDIDATES, map(int, code)))
    for k in range(0, 500, 25):
        for h in (8, 18):
            ppc = acopf.case(plan, {b: loads[b][k, h] for b in loads}, garver.WIND_MW6 * cf[k, h])
            a, b = runopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0)), runopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0, **acopf.RETRIES[1]))
            if a["success"] and b["success"]:
                shed = lambda r: -r["gen"][:, 1][r["gen"][:, 9] < 0].sum()
                diffs.append(abs(shed(a) - shed(b)))
print(f"hours where both converge: {len(diffs)}; max |shed difference| {max(diffs):.4f} MW; mean {np.mean(diffs):.5f} MW")
