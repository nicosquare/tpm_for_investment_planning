"""Decision quality, model error, encoding error, AC results and effort for the Case Studies, from the frozen outputs.

Reads the canonical campaigns of the three test systems (the same files the notebooks in notebooks/ read), scores every
decision with the paper's three-way verdict (Wilson 95% interval of the large-sample reference estimate below, above or
containing eps; the optimum is the cheapest plan whose interval lies below eps) and writes paper/assets/data/*.csv.
No model is fitted or solved. Run from the repository root:

  uv run python experiments/paper_assets/results.py
"""
import ast
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_a.evaluate import wilson

OUT = Path("paper/assets/data")
EPS, GRID = (0.01, 0.05, 0.10), (50, 100, 200, 500, 1000)
A, G, R = Path("data/fits/sweep-6h-k128-pool10k"), Path("data/case_b"), Path("data/case_b/rts24-864")
GARVER = ["4-6", "2-6", "3-5", "2-5", "5-6"]
RTS = ["4-9", "6-10", "7-8", "9-12", "10-11", "14-16", "16-17", "17-18"]


def verdict(lo, hi, eps):
    return "infeasible" if lo > eps else ("undetermined" if hi > eps else "feasible")


def reference(system):
    """Plan key -> p, lo, hi, cost of the large-sample reference estimate."""
    if system == "A":
        r = pd.read_csv("data/studies/reference_summary.csv")
        r["key"] = r.battery_option_id.str[4:] + "+" + r.solar_option_id.str[3:]
    elif system == "G":
        r = pd.read_csv(G / "reference_summary.csv")
        r["key"] = r[GARVER].astype(int).astype(str).agg("".join, axis=1)
    else:
        r = pd.read_csv(R / "truth_summary.csv")
        r["key"] = r.config_index.astype(int).astype(str)
    return r.set_index("key")[["p", "lo", "hi", "cost"]]


def key_of(system, plan):
    """Normalizes the plan formats of the different outputs to the reference key."""
    if plan is None or (isinstance(plan, float) and np.isnan(plan)):
        return None
    s = str(plan)
    if system == "A":
        if s.startswith("("):
            b, p = ast.literal_eval(s)
            return f"{b[4:]}+{p[3:]}"
        return s
    if system == "G":
        return "".join(str(v) for v in ast.literal_eval(s)) if s.startswith("(") else s.zfill(5)
    if s.startswith("("):  # level tuple in RTS order -> config index
        levels = ast.literal_eval(s)
        t = pd.read_csv(R / "truth_summary.csv")
        hit = t[(t[RTS] == list(levels)).all(axis=1)]
        return str(int(hit.config_index.iloc[0]))
    return str(int(float(s)))


def decisions():
    rows = []

    def add(system, method, frame, plan_col):
        for r in frame.itertuples(index=False):
            rows.append(dict(system=system, method=method, K=int(r.days), trial=int(r.trial), eps=round(float(r.eps), 4),
                             key=key_of(system, getattr(r, plan_col))))

    e = pd.read_csv(A / "evaluation.csv")
    for m in ("tpm", "saa"):
        add("A", m, e[e.method == m], "design")
    add("A", "saa-c", pd.read_csv(A / "conservative_saa.csv"), "plan")
    add("A", "tpm-m", pd.read_csv("data/margin/a.csv"), "plan")
    e = pd.read_csv(G / "campaign/evaluation.csv", dtype={"plan": str})
    for m in ("tpm", "saa"):
        add("G", m, e[e.method == m], "plan")
    add("G", "saa-c", pd.read_csv(G / "conservative_saa.csv", dtype={"plan": str}), "plan")
    add("G", "tpm-m", pd.read_csv("data/margin/b.csv"), "plan")
    s = pd.read_csv(R / "campaign-w10/scores.csv")
    for m in ("tpm", "saa", "saa-c"):
        add("R", m, s[s.method == m], "plan")
    if Path("data/margin/rts24-864.csv").exists():
        add("R", "tpm-m", pd.read_csv("data/margin/rts24-864.csv"), "plan")
    d = pd.DataFrame(rows)
    out = []
    for system, g in d.groupby("system"):
        ref = reference(system)
        opt = {e: ref[ref.hi <= e].cost.min() if (ref.hi <= e).any() else np.nan for e in EPS}
        g = g.join(ref, on="key")
        g["verdict"] = [("no plan" if pd.isna(k) else verdict(lo, hi, e)) for k, lo, hi, e in zip(g.key, g.lo, g.hi, g.eps)]
        g["optimum"] = g.eps.map(opt)
        g["premium"] = g.cost / g.optimum - 1
        out.append(g)
    d = pd.concat(out)
    d.to_csv(OUT / "decisions.csv", index=False)
    return d


def summarize(d, by=("system", "method", "eps", "K")):
    g = d.groupby(list(by))
    s = pd.DataFrame({"n": g.size(),
                      "feasible": g.verdict.apply(lambda v: (v == "feasible").mean()),
                      "undetermined": g.verdict.apply(lambda v: (v == "undetermined").mean()),
                      "infeasible": g.verdict.apply(lambda v: (v == "infeasible").mean()),
                      "no_plan": g.verdict.apply(lambda v: (v == "no plan").mean())})
    s["optimal"] = d.assign(o=(d.verdict == "feasible") & (d.premium <= 1e-9)).groupby(list(by)).o.mean()  # feasible at the optimal cost
    s["near_optimal"] = d.assign(o=(d.verdict == "feasible") & (d.premium > 1e-9) & (d.premium <= 0.05 + 1e-9)).groupby(list(by)).o.mean()  # within 5%; tolerance: cost/optimum - 1 is 0.05000000000000004 for plans exactly 5% above
    s["premium_feasible"] = d[d.verdict == "feasible"].groupby(list(by)).premium.median()
    s["feasible_lo"], s["feasible_hi"] = zip(*[wilson(int(round(f * n)), int(n)) for f, n in zip(s.feasible, s.n)])
    return s.reset_index()


def paired(d, pairs=(("tpm", "saa"), ("tpm-m", "saa-c"))):
    """Exact McNemar test on the trials both methods ran (same training scenarios), no plan counted as not feasible."""
    from scipy.stats import binomtest
    rows = []
    for (system, eps), g in d[d.K.isin(GRID)].groupby(["system", "eps"]):
        f = g.assign(ok=g.verdict == "feasible").pivot_table(index=["K", "trial"], columns="method", values="ok", aggfunc="first")
        for a, b in pairs:
            if a not in f or b not in f:
                continue
            p = f[[a, b]].dropna().astype(bool)
            only_a, only_b = int((p[a] & ~p[b]).sum()), int((~p[a] & p[b]).sum())
            rows.append(dict(system=system, eps=eps, a=a, b=b, trials=len(p), only_a=only_a, only_b=only_b,
                             p_value=binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "paired.csv", index=False)
    return out


def model_error():
    rows = []
    ev = pd.read_csv(A / "evaluation.csv")
    t = ev[(ev.method == "tpm") & (ev.eps == 0.05)]
    rows += [dict(system="A", K=k, trial=tr, mae=m) for k, tr, m in zip(t.days, t.trial, t.ref_mae)]
    for system, folder, ref in (("G", G / "campaign", pd.read_csv(G / "reference_summary.csv")),
                                ("R", R / "campaign-w10", pd.read_csv(R / "truth_summary.csv"))):
        p = ref.set_index("config_index").p
        for path in glob.glob(str(folder / "days-*/trial-*/risk.csv")):
            r = pd.read_csv(path).set_index("config_index").tpm_p
            k, tr = map(int, re.search(r"days-(\d+)/trial-(\d+)", path).groups())
            rows.append(dict(system=system, K=k, trial=tr, mae=float((r - p.reindex(r.index)).abs().mean())))
    e = pd.DataFrame(rows)
    s = e.groupby(["system", "K"]).mae.agg(["mean", "std", "min", "max", "size"]).reset_index()
    s.to_csv(OUT / "model_error.csv", index=False)
    return s


def encoding():
    """Encoding study (notebooks/approximation_and_effort.ipynb, sections 1 and 4): solar-storage and Garver fits."""
    enc = ["max", "pwl3", "pwl5", "pwl9", "pwl17"]
    rows = []
    for system, name, folder in (("A", "case_a", "case_a"), ("G", "case_b", "case_b")):
        t = pd.read_csv(f"data/experiments/encoding/{name}_risks.csv")
        milps = []
        for path in glob.glob(f"data/experiments/encoding/{folder}/days-*/trial-*/*.json"):
            r = json.load(open(path))
            milps.append(dict(enc=r["encoding"] + (str(r["points"]) if r["encoding"] == "pwl" else ""), s=r["solve_seconds"],
                              binaries=r["size"]["binaries"], constraints=r["size"]["constraints"], variables=r["size"]["variables"]))
        milps = pd.DataFrame(milps).groupby("enc").median()
        for e in enc:
            near = t[(t.exact >= 0.005) & (t.exact <= 0.2)]  # around the three levels of eps
            rows.append(dict(system=system, encoding=e, abs_error=(t[e] - t.exact).abs().mean(),
                             rel_error_near_eps=((near[e] - near.exact).abs() / near.exact).mean(),
                             log_ratio=float(np.log(t[e] / t.exact).mean()), evaluations=len(t),
                             variables=milps.loc[e, "variables"], binaries=milps.loc[e, "binaries"],
                             constraints=milps.loc[e, "constraints"], solve_median_s=milps.loc[e, "s"]))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "encoding.csv", index=False)
    return out


def garver_ac():
    """Garver under AC: per-plan AC rates (frontier) and the three-way AC verdicts of TPM-AC, TPM-DC and SAA-DC."""
    days = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob(str(G / "ac/plans/*.csv")))
    plans = days.groupby("plan").agg(n=("date", "size"), k=("ac_ratio", lambda x: int((x > 0.01).sum())))
    plans["ac_p"] = plans.k / plans.n
    plans["ac_lo"], plans["ac_hi"] = zip(*[wilson(int(k), int(n)) for k, n in zip(plans.k, plans.n)])
    ref = reference("G")
    plans = plans.join(ref.rename(columns={"p": "dc_p", "lo": "dc_lo", "hi": "dc_hi"}))
    plans.reset_index().to_csv(OUT / "garver_ac_plans.csv", index=False)
    s = pd.read_csv(G / "ac/eps_sweep_scores.csv", dtype={"plan": str})
    s = s.join(plans[["ac_lo", "ac_hi"]], on="plan")
    s["verdict"] = [("no plan" if pd.isna(p) else verdict(lo, hi, e)) for p, lo, hi, e in zip(s.plan, s.ac_lo, s.ac_hi, s.eps)]
    opt = {e: plans[plans.ac_hi <= e].cost.min() for e in sorted(s.eps.unique())}
    s["premium"] = s.cost / s.eps.map(opt) - 1
    s.to_csv(OUT / "garver_ac_decisions.csv", index=False)
    pd.Series(opt, name="ac_optimum").rename_axis("eps").to_csv(OUT / "garver_ac_optima.csv")
    return s


def rts_ac():
    s = pd.read_csv(R / "ac/scores.csv")
    s["verdict"] = s.verdict.fillna("no plan").replace({"safe": "feasible", "unsafe": "infeasible", "indistinguishable": "undetermined"})
    s["premium"] = s.cost_gap
    s.to_csv(OUT / "rts_ac_decisions.csv", index=False)
    return s


def effort():
    """Median times per solve from the frozen solve files; simulation from the measured rates (see the summary note)."""
    rows = []
    for system, tpm_dir, saa_dir in (("A", A, A), ("G", G / "campaign", G / "campaign"), ("R", R / "campaign-w10", R / "campaign")):
        for k in GRID:
            fit = [json.load(open(f))["fit_seconds"] for f in glob.glob(str(tpm_dir / f"days-{k}/trial-*/fit.json"))]
            milp = [(lambda d: d["solve_seconds"] + d.get("compile_seconds", 0))(json.load(open(f)))
                    for f in glob.glob(str(tpm_dir / f"days-{k}/trial-*/milp-eps*.json"))]
            saa = [json.load(open(f)) for f in glob.glob(str(saa_dir / f"days-{k}/trial-*/saa-eps*.json"))]
            rows.append(dict(system=system, K=k, fit_s=np.median(fit), tpm_milp_s=np.median(milp), tpm_milp_max_s=max(milp),
                             saa_s=np.median([d.get("build_seconds", 0) + d["solve_seconds"] for d in saa]),
                             saa_at_limit=np.mean([d["status"] == 9 for d in saa]), saa_solves=len(saa), tpm_solves=len(milp)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "effort.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    d = decisions()
    s = summarize(d)
    s.to_csv(OUT / "decision_summary.csv", index=False)
    pooled = summarize(d[d.K.isin(GRID)], by=("system", "method", "eps"))
    pooled.to_csv(OUT / "decision_pooled.csv", index=False)
    print(pooled.round(3).to_string())
    print(model_error().round(4).to_string())
    print(encoding().round(4).to_string())
    print(paired(d).round(4).to_string())
    for name, frame, ks in (("garver_ac", garver_ac().rename(columns={"days": "K"}), (50, 100, 200, 500)),
                            ("rts_ac", rts_ac().rename(columns={"days": "K"}), GRID)):
        frame = frame.assign(system=name)
        summarize(frame).to_csv(OUT / f"{name}_summary.csv", index=False)
        pooled = summarize(frame[frame.K.isin(ks)], by=("system", "method", "eps"))
        pooled.to_csv(OUT / f"{name}_pooled.csv", index=False)
        print(pooled.round(3).to_string())
    print(effort().round(1).to_string())
