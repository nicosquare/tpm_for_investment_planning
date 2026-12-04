"""Garver (DC) conservative SAA (Luedtke & Ahmed 2008; alpha chosen as in Pagnoncelli, Ahmed & Shapiro 2009). For eps
in every percent from 0.01 to 0.10, SAA is solved at alpha in {eps/4, eps/2, eps}; each candidate plan is checked on an
independent validation sample of the same size K (validation pool, load draw 20, numpy default_rng(1000 + trial)), and
the cheapest candidate whose validation inadequacy rate is <= eps is kept (ties: lower rate); none passes -> no plan.
SAA depends on alpha only through floor(alpha K), so each count is one MILP, solved by experiments/solve/solve.py
(data/case_b/campaign/days-K/trial-t/saa-eps<eps>.json where the count is some eps's own, else
data/case_b/conservative-saa/days-K/trial-t/saa-f<count>.json).
  conservative_saa.py select   -> data/case_b/conservative_saa.csv
"""
import json, math
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import garver

OUT, CAMPAIGN = Path("data/case_b/conservative-saa"), Path("data/case_b/campaign")
EPS, DAYS = tuple(round(0.01 * i, 2) for i in range(1, 11)), (10, 20, 50, 100, 200, 500, 1000)  # every percent (Fig. 5)


def trials(k):
    return range(30) if k <= 100 else range(5)  # as the campaign's SAA (hour-long solves from 200 days)


CORR = ("4-6", "2-6", "3-5", "2-5", "5-6")


def count(alpha, k):
    return math.floor(alpha * k + 1e-9)  # as saa.build


def sources(k, t):
    """failure-day count -> result file: an existing file if any (canonical saa-eps, then saa-f), else where to write
    it (saa-eps<eps> when the count is some eps's own SAA, so plain SAA-DC has a file at every eps; else saa-f<count>)."""
    options = {}
    for e in EPS:
        options.setdefault(count(e, k), []).append(CAMPAIGN / f"days-{k}/trial-{t}/saa-eps{e:g}.json")
    for e in EPS:
        for alpha in (e / 4, e / 2):
            options.setdefault(count(alpha, k), [])
    found = {}
    for c, paths in options.items():
        paths = paths + [OUT / f"days-{k}/trial-{t}/saa-f{c}.json"]
        found[c] = next((p for p in paths if p.exists()), paths[0])
    return found


def select():
    from tpm_for_investment_planning.case_b.model import load_pool
    val = load_pool("data/case_b/val-s20")
    plans = garver.configurations()
    code = ["".join(str(p[c]) for c in CORR) for p in plans]
    fail = val.pivot_table(index="date", columns="config_index", values="failure").sort_index()
    ref = pd.read_csv("data/case_b/reference_summary.csv")
    ref["plan"] = ref[list(CORR)].astype(int).astype(str).agg("".join, axis=1)
    ref = ref.set_index("plan")
    rows = []
    for k in DAYS:
        for t in trials(k):
            src = sources(k, t)
            days = np.random.default_rng(1000 + t).choice(len(fail), k, replace=False)
            for e in EPS:
                cands = []
                for alpha in (e / 4, e / 2, e):
                    r = json.loads(src[count(alpha, k)].read_text())
                    if r.get("plan"):  # incumbents at the time limit count, as for plain SAA
                        c = code[plans.index(r["plan"])]
                        cands.append(dict(alpha=alpha, plan=c, cost=garver.investment_cost(r["plan"]),
                                          val_p=fail.iloc[days, plans.index(r["plan"])].mean()))
                ok = sorted((c for c in cands if c["val_p"] <= e), key=lambda c: (c["cost"], c["val_p"]))
                best = ok[0] if ok else None
                rows.append(dict(method="saa-c", days=k, trial=t, eps=e, plan=best and best["plan"],
                                 alpha=best and best["alpha"], cost=best and best["cost"], val_p=best and best["val_p"],
                                 true_p=best and float(ref.loc[best["plan"], "p"]), candidates=len(cands)))
    out = pd.DataFrame(rows)
    out["feasible"] = out.true_p <= out.eps
    out.to_csv("data/case_b/conservative_saa.csv", index=False)
    print(out.assign(safe=out.feasible.fillna(False)).pivot_table(index="eps", columns="days", values="safe").round(2).to_string())


if __name__ == "__main__":
    select()
