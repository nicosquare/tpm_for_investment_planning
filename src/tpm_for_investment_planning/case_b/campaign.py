"""Case B campaign: TPM fits and MILPs vs SAA solves on the same training days, scored against the reference.

Layout: OUT/days-K/trial-t/ holds the TPM fit (fit.json, model.pt, risk.csv), its MILPs (milp-eps*.json, from
``case-b milp-batch``) and the SAA solves (saa-eps*.json). Every job is skipped when its file exists, so batches
resume; ``shard`` = (i, n) runs every n-th job starting at i, to split a batch across processes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import garver, saa
from .model import fit_run, load_pool, saa_inputs, training_days


def _jobs(days, trials, shard):
    jobs = [(k, t) for k in sorted(days) for t in trials]
    return jobs[shard[0]::shard[1]]


def fit_batch(train_dir, val_dir, out, days, trials, *, components=128, uncertainty="6h", selection="mae", shard=(0, 1)):
    for k, t in _jobs(days, trials, shard):
        job = Path(out) / f"days-{k}" / f"trial-{t}"
        if not (job / "fit.json").exists():
            fit_run(train_dir, val_dir, k, job, t, components, selection=selection, uncertainty=uncertainty)
            print(f"fit {job}", flush=True)


def saa_batch(train_dir, out, days, trials, epsilons, *, time_limit=3600.0, threads=9, shard=(0, 1)):
    pool = load_pool(train_dir)
    for k, t in _jobs(days, trials, shard):
        job = Path(out) / f"days-{k}" / f"trial-{t}"
        for eps in epsilons:
            path = job / f"saa-eps{eps:g}.json"
            if path.exists():
                continue
            loads, cf = saa_inputs(training_days(pool, k, t))
            result = saa.solve(loads, cf, eps, time_limit=time_limit, threads=threads)
            job.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=1))
            print(f"saa {path} status={result['status']} {result['solve_seconds']:.0f}s", flush=True)


def evaluate(out, reference_csv) -> pd.DataFrame:
    """One row per (days, trial, eps, method): returned plan, cost, true risk, feasibility, solve time, gap."""
    reference = pd.read_csv(reference_csv).set_index("config_index").p
    plans = garver.configurations()
    rows = []
    for path in sorted(p for name in ("milp", "saa") for p in Path(out).glob(f"days-*/trial-*/{name}-eps*.json")):  # not milpcuts-*
        method = "tpm" if path.name.startswith("milp") else "saa"
        r = json.loads(path.read_text())
        plan = r.get("milp", {}).get("plan") if method == "tpm" else r.get("plan")
        p = float(reference[plans.index(plan)]) if plan else None
        eps = float(path.stem.rsplit("-eps", 1)[1])  # SAA files solved per failure-day count store the solver's alpha = (count + 0.5) / K as eps
        rows.append(dict(days=int(path.parent.parent.name[5:]), trial=int(path.parent.name[6:]), eps=eps, method=method,
                         status=r["status"], solve_seconds=r["solve_seconds"], gap=r.get("gap"),
                         plan="".join(str(plan[c]) for c in garver.CANDIDATES) if plan else None,
                         cost=garver.investment_cost(plan) if plan else None, true_p=p,
                         feasible=None if p is None else p <= eps))
    table = pd.DataFrame(rows)
    table.to_csv(Path(out) / "evaluation.csv", index=False)
    return table
