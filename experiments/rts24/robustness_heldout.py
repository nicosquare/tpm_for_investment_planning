"""Plan checks on RTS-24 (9 Nov), as experiments/garver/robustness_heldout.py: every decision re-scored on reference days
outside its own training days, with the three-way Wilson verdict at eps.
  DC: TPM, TPM with margin, SAA, conservative SAA against the DC reference (truth-s0, every weather day), minus the trial's
      training dates.
  AC: the six AC methods against the AC reference, minus the trial's training dates. The validation pools use another load
      draw, as in Garver, so they are not removed.
-> data/case_b/rts24-864/robustness/heldout_{dc,ac}.csv
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_a.evaluate import wilson
from tpm_for_investment_planning.case_b import garver, model, rts24

ROOT, OUT, TAU = Path("data/case_b/rts24-864"), Path("data/case_b/rts24-864/robustness"), garver.TAU
PLANS = [tuple(int(p[c]) for c in rts24.CANDIDATES) for p in garver.configurations(rts24.CANDIDATES)]
INDEX = {p: i for i, p in enumerate(PLANS)}


def plan_index(v):
    """Config index from the formats of the score files (index, or level tuple in candidate order); None when no plan."""
    if pd.isna(v):
        return None
    s = str(v)
    return INDEX[tuple(int(x) for x in s.strip("()").split(","))] if s.startswith("(") else int(float(s))


def verdict(k, n, eps):
    lo, hi = wilson(int(k), int(n))
    return "safe" if hi <= eps else ("unsafe" if lo > eps else "indistinguishable")


def score(rows, daily, removed):
    """rows: method, days, trial, eps, plan; daily: index -> (dates, failures); removed(row) -> dates off the reference."""
    out = []
    for r in rows.itertuples(index=False):
        i = plan_index(r.plan)
        if i is None:
            out.append(dict(r._asdict(), n_out=np.nan, p_out=np.nan, verdict_out="no plan", verdict_all="no plan"))
            continue
        dates, fail = daily[i]
        keep = ~np.isin(dates, list(removed(r)))
        k, n = fail[keep].sum(), keep.sum()
        out.append(dict(r._asdict(), n_out=n, p_out=k / n, verdict_out=verdict(k, n, r.eps), verdict_all=verdict(fail.sum(), len(fail), r.eps)))
    return pd.DataFrame(out)


def report(name, t):
    flip = t[t.verdict_all != t.verdict_out]
    print(name, len(t), "decisions;", len(flip), "verdicts change without the training days; smallest n_out", t.n_out.min())
    print(t.groupby(["method", "verdict_out"]).size().unstack(fill_value=0).to_string())
    if len(flip):
        print(flip.groupby(["method", "eps", "verdict_all", "verdict_out"]).size().to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    days = sorted({(10, d) for c in range(4) for d in rts24.day_summaries(10, c).index})
    assert len(days) == 2000
    pool = pd.DataFrame(dict(day=days))
    train = lambda r: {str(pd.Timestamp(d).date()) for _, d in model.training_days(pool, int(r.days), int(r.trial))}
    # DC
    truth = rts24.load_pool(ROOT / "truth-s0")
    truth["date"] = pd.to_datetime(truth.date).dt.strftime("%Y-%m-%d")
    dc_daily = {i: (g.date.to_numpy(), g.failure.to_numpy() > 0) for i, g in truth.groupby("config_index")}
    assert len(dc_daily) == 864 and all(len(v[0]) == 6938 for v in dc_daily.values())
    cols = ["method", "days", "trial", "eps", "plan"]
    dc = pd.concat([pd.read_csv(ROOT / "campaign-w10/scores.csv")[cols], pd.read_csv("data/margin/rts24-864.csv", dtype={"plan": str}).assign(method="tpm-m")[cols]])
    dc = score(dc, dc_daily, train)
    dc.to_csv(OUT / "heldout_dc.csv", index=False)
    report("DC", dc)
    # AC
    t = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "ac/truth/shard-*.csv"))).drop_duplicates(["position", "config_index"])
    t["failure"] = (t.ac_ratio > TAU) | (t.unresolved_hours > 0)
    ac_daily = {i: (g.date.to_numpy(), g.failure.to_numpy()) for i, g in t.groupby("config_index")}
    ac = pd.concat([pd.read_csv(ROOT / "ac/scores.csv")[cols], pd.read_csv("data/margin/rts24-ac.csv", dtype={"plan": str}).assign(method="tpm-ac-m")[cols],
                    pd.read_csv("data/margin/rts24-864-dc-ac.csv", dtype={"plan": str}).assign(method="tpm-dc-m")[cols]])
    ac = score(ac, ac_daily, train)
    ac.to_csv(OUT / "heldout_ac.csv", index=False)
    report("AC", ac)
