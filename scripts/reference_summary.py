"""Per-configuration shortfall probability with Wilson 95% intervals.

Usage: reference_summary.py STUDY_DIR[,STUDY_DIR...] OUTPUT_CSV. Several
studies (independent seeds) are pooled per configuration. Prints, for each eps, the
designs whose interval contains eps and the cheapest design with p <= eps.
"""

import json
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

EPSILONS = (0.01, 0.05, 0.10)
Z = 1.96


def main() -> None:
    study_dirs, output_csv = sys.argv[1].split(","), sys.argv[2]
    manifests = [json.load(open(f"{d}/manifest.json"))["metadata"] for d in study_dirs]
    event = manifests[0]["active_event_target"]
    seeds = [m["study_request"]["random_seed"] for m in manifests]
    assert len(set(seeds)) == len(seeds), f"pooled studies must use distinct seeds: {seeds}"
    assert all(m["active_event_target"] == event for m in manifests)
    rows = pd.concat(
        ds.dataset(f"{d}/shards", format="parquet").to_table(
            columns=["battery_option_id", "solar_option_id", "installed_cost", event]
        ).to_pandas()
        for d in study_dirs
    )
    g = rows.groupby(["battery_option_id", "solar_option_id"]).agg(
        n=(event, "size"), k=(event, "sum"), cost=("installed_cost", "first")
    ).reset_index()
    p = g.k / g.n
    denominator = 1 + Z**2 / g.n
    center = (p + Z**2 / (2 * g.n)) / denominator
    half = Z * np.sqrt(p * (1 - p) / g.n + Z**2 / (4 * g.n**2)) / denominator
    g["p"], g["lo"], g["hi"] = p, center - half, center + half
    g.sort_values("cost").to_csv(output_csv, index=False)
    for eps in EPSILONS:
        ambiguous = g[(g.lo <= eps) & (g.hi >= eps)]
        best = g[g.p <= eps].sort_values("cost").head(1)
        print(f"eps={eps}: ambiguous={len(ambiguous)} {list(zip(ambiguous.battery_option_id, ambiguous.solar_option_id))}")
        print(f"  cheapest: {best[['battery_option_id', 'solar_option_id', 'cost', 'p', 'lo', 'hi']].to_dict('records')}")


if __name__ == "__main__":
    main()
