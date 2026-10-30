"""Case A cost ties: would the canonical tie-break (lowest model risk for the TPM; fewest failure days, then least
unmet energy, for SAA) have changed any decision? Reads frozen outputs only (no model fit, no solve).

A tie-break acts only when a plan of equal cost is also accepted by the method: for the TPM, a twin whose model risk is
at most epsilon and below the returned plan's; for SAA, a twin with at most floor(eps K) failures on the trial's days and
fewer failures (or equal and less unmet energy). Prints the summary and writes one row per decision it would change.

  uv run --all-groups python experiments/case_a/ties.py [--sweep data/fits/sweep-6h-k128-pool10k]
"""
import argparse
import csv
import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
import pyarrow.dataset as ds

TRAIN, REFERENCE = "data/studies/train-s13-10k", "data/studies/reference_summary.csv"
COLUMNS = ["sample_id", "battery_option_id", "solar_option_id", "installed_cost", "shortfall_ratio_exceeds_threshold", "unmet_energy_kwh"]


def design(battery, solar):
    return f"{battery}|{solar}"


def main(sweep):
    table = ds.dataset(f"{TRAIN}/shards", format="parquet").to_table(columns=COLUMNS).to_pandas()
    table["d"] = table.battery_option_id + "|" + table.solar_option_id
    failed = table.pivot(index="sample_id", columns="d", values="shortfall_ratio_exceeds_threshold").astype(int)
    unmet = table.pivot(index="sample_id", columns="d", values="unmet_energy_kwh")
    cost = table.groupby("d").installed_cost.first()
    pool = np.unique(table.sample_id.values)  # same rule as case_a.model.training_days
    by_cost = defaultdict(list)
    for d, c in cost.items():
        by_cost[c].append(d)
    reference = {design(r["battery_option_id"], r["solar_option_id"]): float(r["p"]) for r in csv.DictReader(open(REFERENCE))}
    print(f"{len(cost)} designs; cost levels with ties: {sum(len(v) > 1 for v in by_cost.values())} of {len(by_cost)}")

    counts, rows = defaultdict(Counter), []
    for f in sorted(glob.glob(f"{sweep}/days-*/trial-*/milp-eps*.json")):
        decision = json.load(open(f)).get("milp")
        if not decision or "battery_option_id" not in decision:
            continue
        eps = float(os.path.basename(f)[8:-5])
        risk = {design(r["battery_option_id"], r["solar_option_id"]): float(r["tpm_p"]) for r in csv.DictReader(open(os.path.dirname(f) + "/risk.csv"))}
        d = design(decision["battery_option_id"], decision["solar_option_id"])
        twins = [t for t in by_cost[cost[d]] if t != d and risk[t] <= eps and risk[t] < decision["exact_p"] - 1e-12]
        counts["tpm", eps]["decisions"] += 1
        if twins:
            counts["tpm", eps]["changed"] += 1
            new = min(twins, key=risk.get)
            rows.append(("tpm", eps, f, d, new, reference[d], reference[new]))
    for f in sorted(glob.glob(f"{sweep}/days-*/trial-*/saa-eps*.json")):
        j = json.load(open(f))
        if "battery_option_id" not in j:
            continue
        k, trial = j["days"], int(f.split("trial-")[1].split("/")[0])
        eps = float(os.path.basename(f)[7:-5])
        ids = pool[:k] if trial == 0 else np.random.default_rng(trial).choice(pool, k, replace=False)
        fails, shed = failed.loc[ids].sum(), unmet.loc[ids].sum()
        d = design(j["battery_option_id"], j["solar_option_id"])
        limit = math.floor(eps * k + 1e-9)
        assert fails[d] <= min(j["failures"], limit), f  # the saved count is the sum of the binaries, an upper bound
        twins = [t for t in by_cost[cost[d]] if t != d and fails[t] <= limit
                 and (fails[t] < fails[d] or (fails[t] == fails[d] and shed[t] < shed[d] - 1e-9))]
        counts["saa", eps]["decisions"] += 1
        if twins:
            counts["saa", eps]["changed"] += 1
            new = min(twins, key=lambda t: (fails[t], shed[t]))
            rows.append(("saa", eps, f, d, new, reference[d], reference[new]))
    for key, c in sorted(counts.items()):
        print(key, dict(c))
    out = f"{sweep}/ties.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "eps", "file", "returned", "tie_break", "reference_p_returned", "reference_p_tie_break"])
        w.writerows(rows)
    print(f"{len(rows)} decisions would change; written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", default="data/fits/sweep-6h-k128-pool10k")
    main(p.parse_args().sweep)
