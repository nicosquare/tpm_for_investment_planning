"""Score a sweep against the frozen reference: TPM (via its MILP, milp-eps*.json) and SAA (via its MILP with the
controller in the constraints, saa-eps*.json) on the same days. The exact SAA solution by enumeration is kept only as
a check column (``saa_exact_cost``).

One row per (days, trial, eps, method) with the chosen design, its reference
risk, whether it truly meets eps, and its cost gap to the reference optimum
(cheapest design with reference p <= eps). TPM rows also carry the risk error
over all designs. Writes ``evaluation.csv`` in the sweep folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .model import training_days
from .saa import EventTable

KEY = ["battery_option_id", "solar_option_id"]


def evaluate(sweep_dir, train_dir, reference_csv, epsilons) -> pd.DataFrame:
    reference = pd.read_csv(reference_csv).set_index(KEY)
    optimum = {eps: reference[reference.p <= eps].cost.min() for eps in epsilons}
    events = EventTable(train_dir)
    rows = []
    for fit in sorted(Path(sweep_dir).glob("days-*/trial-*/fit.json")):
        folder, meta = fit.parent, json.loads(fit.read_text())
        days, trial = meta["days"], meta["trial"]
        risk = pd.read_csv(folder / "risk.csv").set_index(KEY).join(reference)
        error = (risk.tpm_p - risk.p).abs()
        sample = training_days(train_dir, days, trial)
        decisions, solved = {"tpm": {}, "saa": {}}, {"tpm": {}, "saa": {}}
        for eps in epsilons:
            for method, name in (("tpm", "milp"), ("saa", "saa")):
                path = folder / f"{name}-eps{eps:g}.json"
                if path.exists():
                    result = json.loads(path.read_text())
                    solved[method][eps] = result
                    decisions[method][eps] = result.get("milp") if method == "tpm" else (result if "cost" in result else None)
        for method, chosen in decisions.items():
            for eps, choice in chosen.items():
                row = dict(days=days, trial=trial, eps=eps, method=method, ref_mae=error.mean() if method == "tpm" else None,
                           false_safe=int(((risk.tpm_p <= eps) & (risk.p > eps)).sum()) if method == "tpm" else None,
                           false_infeasible=int(((risk.tpm_p > eps) & (risk.p <= eps)).sum()) if method == "tpm" else None)
                result = solved[method][eps]
                row.update(milp_status=result["status"], solve_seconds=result["solve_seconds"], mip_gap=result.get("gap"))
                if method == "saa":  # check: the SAA MILP against the exact SAA solution by enumeration on the same days
                    exact = events.decide(sample, eps)
                    row["saa_exact_cost"] = None if exact is None else exact["cost"]
                if choice is None:
                    row.update(status="no feasible design")
                else:
                    design = (choice["battery_option_id"], choice["solar_option_id"])
                    p = reference.loc[design].p
                    row.update(status="ok", design=f"{design[0][4:]}+{design[1][3:]}", cost=choice["cost"], ref_p=p,
                               feasible=bool(p <= eps), excess=max(0.0, p - eps), cost_gap=choice["cost"] / optimum[eps] - 1)
                rows.append(row)
    table = pd.DataFrame(rows).sort_values(["eps", "method", "days", "trial"])
    table.to_csv(Path(sweep_dir) / "evaluation.csv", index=False)
    return table


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return center - half, center + half


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per (eps, method, days): trials, share with a design, truly feasible share with its
    Wilson interval (no design counts as not feasible), mean excess over eps of the
    infeasible choices, mean cost gap, mean risk error."""

    def row(group):
        feasible = group.feasible.fillna(False).astype(bool)
        lo, hi = wilson(int(feasible.sum()), len(group))
        infeasible = group[(group.status == "ok") & ~feasible]
        return pd.Series(dict(
            trials=group.trial.nunique(), decided=(group.status == "ok").mean(), feasible=feasible.mean(),
            feasible_lo=lo, feasible_hi=hi, excess_if_infeasible=infeasible.excess.mean() if len(infeasible) else 0.0,
            mean_gap=group.cost_gap.mean(), ref_mae=group.ref_mae.mean(),
        ))

    return table.groupby(["eps", "method", "days"]).apply(row, include_groups=False).round(4)
