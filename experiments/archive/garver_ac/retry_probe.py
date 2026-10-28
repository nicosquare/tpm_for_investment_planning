"""Find non-converged hours of the weak plan on a few calibration days and try PIPS variants on them."""
import logging, warnings
logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pypower.api import ppoption, runopf
from tpm_for_investment_planning.case_b import acopf, garver, model

cal = pd.read_csv("data/case_b/ac/calibration.csv", dtype={"plan": str})
plan = dict(zip(garver.CANDIDATES, map(int, "01100")))
days = cal[(cal.plan == "01100") & (cal.nonconverged_hours > 0)].date.head(4).tolist()
weather_index = model._weather()["temperature"].index
variants = {"default": dict(), "max_it 500": dict(PDIPM_MAX_IT=500), "max_it 500 + step control": dict(PDIPM_MAX_IT=500, PDIPM_STEP_CONTROL=1),
            "tol 1e-5 + step control": dict(PDIPM_MAX_IT=500, PDIPM_STEP_CONTROL=1, PDIPM_GRADTOL=1e-5, PDIPM_COMPTOL=1e-5, PDIPM_COSTTOL=1e-5)}
counts = {v: 0 for v in variants}; total = 0
for date in days:
    pos = weather_index.get_loc(pd.Timestamp(date)); dates, cf, loads = model.day_hours(0, pos // 500); k = pos % 500
    for h in range(24):
        ppc = acopf.case(plan, {b: loads[b][k, h] for b in loads}, garver.WIND_MW6 * cf[k, h])
        if runopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0))["success"]:
            continue
        total += 1
        for name, opts in variants.items():
            try:
                counts[name] += bool(runopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0, **opts))["success"])
            except Exception as error:
                print(name, "error", error)
print("non-converged hours tried:", total, {k: v for k, v in counts.items()})
