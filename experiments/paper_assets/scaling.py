"""Solve time and model size of the TPM MILP and of SAA against the number of training scenarios K, per case.

Reads the frozen solve results of the canonical campaigns (milp-eps*.json: TPM with cuts and verification;
saa-eps*.json: SAA with its tie-break), pools the three epsilon levels and the trials, and writes
paper/assets/data/scaling.csv. No model is built or solved. Run from the repository root:

  python3 experiments/paper_assets/scaling.py
"""
import csv
import glob
import json
import re
import statistics as st
from collections import defaultdict

# case -> (TPM folder, SAA folder)
CASES = {
    "A": ("data/fits/sweep-6h-k128-pool10k", "data/fits/sweep-6h-k128-pool10k"),
    "Garver": ("data/case_b/campaign", "data/case_b/campaign"),
    "RTS-24": ("data/case_b/rts24-864/campaign-w10", "data/case_b/rts24-864/campaign"),  # the 864-plan instance
}
TIME_LIMIT = 9  # Gurobi status

rows = []
for case, (tpm_dir, saa_dir) in CASES.items():
    for method, folder, name in (("TPM", tpm_dir, "milp"), ("SAA", saa_dir, "saa")):
        by_k = defaultdict(list)
        for path in glob.glob(f"{folder}/days-*/trial-*/{name}-eps*.json"):
            if not any(path.endswith(f"-eps{e}.json") for e in ("0.01", "0.05", "0.1")):  # Fig. 5 sweep files at other levels
                continue
            k = int(re.search(r"days-(\d+)", path).group(1))
            trial = int(re.search(r"trial-(\d+)", path).group(1))
            if k > 1000 or (name == "saa" and k > 100 and trial >= 5):  # outside the global protocol
                continue
            d = json.load(open(path))
            by_k[k].append((d["solve_seconds"], d["status"] == TIME_LIMIT, d["size"]["variables"], d["size"]["constraints"]))
        for k, v in sorted(by_k.items()):
            sec = [x[0] for x in v]
            rows.append(dict(case=case, method=method, K=k, n=len(v), seconds_median=round(st.median(sec), 2),
                             seconds_min=round(min(sec), 2), seconds_max=round(max(sec), 2),
                             at_limit=round(sum(x[1] for x in v) / len(v), 3),
                             variables=int(st.median(x[2] for x in v)), constraints=int(st.median(x[3] for x in v))))
with open("paper/assets/data/scaling.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
