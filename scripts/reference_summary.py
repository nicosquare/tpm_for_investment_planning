"""Per-configuration shortfall probability with Wilson 95% intervals.

Usage: reference_summary.py STUDY_DIR OUTPUT_CSV. Prints, for each eps, the
designs whose interval contains eps and the cheapest design with p <= eps.
"""

import json
import sys

import numpy as np
import pyarrow.dataset as ds

EPSILONS = (0.01, 0.05, 0.10)
Z = 1.96


def main() -> None:
    study_dir, output_csv = sys.argv[1], sys.argv[2]
    event = json.load(open(f"{study_dir}/manifest.json"))["metadata"]["active_event_target"]
    rows = ds.dataset(f"{study_dir}/shards", format="parquet").to_table(
        columns=["battery_option_id", "solar_option_id", "installed_cost", event]
    ).to_pandas()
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
