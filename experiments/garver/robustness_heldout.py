"""Plan checks A and B (24 Oct; 9 Nov under the global protocol): every Garver decision re-scored on truth days outside
its own training days, with a three-way verdict from the truth's Wilson 95% interval: safe (hi <= eps), unsafe (lo > eps),
else indistinguishable.
  DC: TPM, TPM with margin, SAA, conservative SAA against the DC reference (load seed 0, all weather days), minus the
  trial's training days.
  AC: the six AC methods (eps 0.01-0.10) against the AC truth, minus the trial's training days, the same for every method.
  (The validation pools span every weather day with another load draw, so they cannot be excluded.)
-> data/case_b/robustness/heldout_dc.csv, heldout_ac.csv
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_a.evaluate import wilson
from tpm_for_investment_planning.case_b import garver

OUT, TAU, CORR = Path("data/case_b/robustness"), garver.TAU, ("4-6", "2-6", "3-5", "2-5", "5-6")
PLANS = garver.configurations()
CODE = ["".join(str(p[c]) for c in CORR) for p in PLANS]


def dc_training_dates(days, trial, all_dates):
    """model.training_days on the DC pool (one row per weather day): trial 0 the first days, trial t a seed-t draw."""
    if trial == 0:
        return set(all_dates[:days])
    return set(all_dates[np.sort(np.random.default_rng(trial).choice(len(all_dates), days, replace=False))])


def plan_code(plan):
    """Plan code from the score files' formats (code or level tuple); NaN stays NaN (no plan)."""
    return "".join(c for c in plan if c.isdigit()) if isinstance(plan, str) else plan


def verdict(k, n, eps):
    lo, hi = wilson(int(k), int(n))
    return "safe" if hi <= eps else ("unsafe" if lo > eps else "indistinguishable")


def score(rows, daily, train_dates):
    """rows: decisions with plan, eps, days, trial; daily: plan code -> (dates, failure array)."""
    out = []
    for r in rows.itertuples(index=False):
        if not isinstance(r.plan, str):
            out.append(dict(r._asdict(), n_out=np.nan, p_out=np.nan, verdict_out="no plan", verdict_all="no plan"))
            continue
        dates, fail = daily[r.plan]
        keep = ~pd.Series(dates).isin(train_dates(r)).to_numpy()  # np.isin on object arrays is quadratic
        k, n = fail[keep].sum(), keep.sum()
        out.append(dict(r._asdict(), n_out=n, p_out=k / n, verdict_out=verdict(k, n, r.eps),
                        verdict_all=verdict(fail.sum(), len(fail), r.eps)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    all_dates = np.array(sorted(pd.concat(pd.read_parquet(f, columns=["date"]) for f in glob.glob("data/case_b/train-s10/seed-10/chunk-*/config-000.parquet")).date))
    assert len(all_dates) == len(set(all_dates)) == 6938  # one row per weather day, as model.training_days sees the pool
    # DC campaign against the DC reference
    dc_daily = {}
    for k, code in enumerate(CODE):
        ref = pd.concat(pd.read_parquet(f, columns=["date", "shed_ratio"]) for f in sorted(glob.glob(f"data/case_b/reference/seed-0/chunk-*/config-{k:03d}.parquet")))
        dc_daily[code] = (ref.date.to_numpy(), (ref.shed_ratio > TAU).to_numpy())
    cols = ["method", "days", "trial", "eps", "plan"]
    ev = pd.concat([pd.read_csv("data/case_b/campaign/evaluation.csv", dtype={"plan": str})[cols], pd.read_csv("data/case_b/conservative_saa.csv", dtype={"plan": str})[cols],
                    pd.read_csv("data/margin/b.csv", dtype={"plan": str}).assign(method="tpm-m")[cols]])
    ev["plan"] = [plan_code(p) for p in ev.plan]
    dc = score(ev, dc_daily, lambda r: dc_training_dates(r.days, r.trial, all_dates))
    dc.to_csv(OUT / "heldout_dc.csv", index=False)
    # G1-AC against the AC truth
    ac_daily = {}
    for f in glob.glob("data/case_b/ac/plans/*.csv"):
        d = pd.read_csv(f, dtype={"plan": str})
        ac_daily[d.plan[0]] = (pd.to_datetime(d.date, format="ISO8601").to_numpy(), ((d.ac_ratio > TAU) | (d.unresolved_hours > 0)).to_numpy())
    sc = pd.concat([pd.read_csv("data/case_b/ac/eps_sweep_scores.csv", dtype={"plan": str})[cols], pd.read_csv("data/margin/b-ac.csv", dtype={"plan": str}).assign(method="tpm-ac-m")[cols],
                    pd.read_csv("data/margin/b-dc-ac.csv", dtype={"plan": str}).assign(method="tpm-dc-m")[cols]])
    sc["plan"] = [plan_code(p) for p in sc.plan]
    ac = score(sc, ac_daily, lambda r: dc_training_dates(r.days, r.trial, all_dates))
    assert ac[ac.days == 1000].n_out.max() < len(all_dates)  # the training days really left the reference
    ac.to_csv(OUT / "heldout_ac.csv", index=False)
    for name, t in (("DC", dc), ("AC", ac)):
        flip = t[(t.verdict_all != t.verdict_out)]
        print(name, len(t), "decisions;", len(flip), "verdicts change when training days are removed; smallest n_out", t.n_out.min())
        print(t.groupby(["method", "verdict_out"]).size().unstack(fill_value=0).to_string())
        if len(flip):
            print(flip.groupby(["method", "eps", "verdict_all", "verdict_out"]).size().to_string())
