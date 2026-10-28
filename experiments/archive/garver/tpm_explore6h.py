"""Case B TPM at block resolutions, scored against the reference. Usage: tpm_explore6h.py RUN[,RUN...] with
RUN = K:selection:uncertainty:days:trial. Writes data/case_b/tpm-explore/<K-selection-uncertainty>/days-d/trial-t."""
import json, sys
import numpy as np, pandas as pd
from tpm_for_investment_planning.case_b import garver, model as m

ref = pd.read_csv("data/case_b/reference_summary.csv").sort_values("config_index").p.to_numpy()
cfg = garver.configurations(); plan = ["".join(str(v) for v in c.values()) for c in cfg]
cost = np.array([garver.investment_cost(c) for c in cfg])
optimum = {e: cost[ref <= e].min() for e in (0.10, 0.05, 0.01)}
for run in sys.argv[1].split(","):
    k, selection, uncertainty, days, trial = run.split(":")
    out = f"data/case_b/tpm-explore/K{k}-{selection}-{uncertainty}/days-{days}/trial-{trial}"
    meta = m.fit_run("data/case_b/train-s10", "data/case_b/val-s20", int(days), out, int(trial), int(k),
                     selection=selection, uncertainty=uncertainty)
    risk = pd.read_csv(f"{out}/risk.csv").tpm_p.to_numpy()
    row = dict(run=run, fit_s=round(meta["fit_seconds"]), upd=meta["selected"]["update"], mae=round(float(np.abs(risk - ref).mean()), 4))
    for e in (0.10, 0.05, 0.01):
        ok = risk <= e
        c = int(np.flatnonzero(ok)[np.argmin(cost[ok])]) if ok.any() else None
        row[f"eps{e:g}"] = "none" if c is None else f"{plan[c]} cost {cost[c]:g} (opt {optimum[e]:g}) true {ref[c]:.4f}"
    print(json.dumps(row), flush=True)
