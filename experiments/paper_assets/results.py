"""Decision quality, model error, encoding error, AC results and effort for the Case Studies, from the frozen outputs.

Reads the canonical campaigns of the three test systems (the same files the notebooks in notebooks/ read), scores every
decision with the paper's three-way verdict (Wilson 95% interval of the large-sample reference estimate below, above or
containing eps; the optimum is the cheapest plan whose interval lies below eps) and writes results/data/*.csv (with copies of the
simulation timings and the GEP reference that build.py also reads).
No model is fitted or solved. Run from the repository root:

  uv run python experiments/paper_assets/results.py
"""
import ast
import shutil
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_a.evaluate import wilson

from tpm_for_investment_planning.case_a.study import option_cost

OUT = Path("results/data")
EPS, GRID = (0.01, 0.05, 0.10), (10, 20, 50, 100, 200, 500, 1000)  # the global protocol's K (notes/experiments.md 0.0)
A, G, R = Path("data/fits/sweep-6h-k128-pool10k"), Path("data/case_b"), Path("data/case_b/rts24-864")
TO_PAPER = {"safe": "feasible", "unsafe": "infeasible", "indistinguishable": "undetermined", "indist.": "undetermined"}
GARVER = ["4-6", "2-6", "3-5", "2-5", "5-6"]
RTS = ["4-9", "6-10", "7-8", "9-12", "10-11", "14-16", "16-17", "17-18"]


def verdict(lo, hi, eps):
    return "infeasible" if lo > eps else ("undetermined" if hi > eps else "feasible")


def reference(system):
    """Plan key -> p, lo, hi, cost of the large-sample reference estimate."""
    if system == "A":
        r = pd.read_csv("data/studies/reference_summary.csv")
        r["cost"] = [option_cost(b) + option_cost(s) for b, s in zip(r.battery_option_id, r.solar_option_id)]  # current prices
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


def check_trials(d):
    """The protocol's trial counts per method, K and eps: TPM 30; SAA and conservative SAA 30 up to K = 100, 5 from 200."""
    n = d.groupby(["method", "K", "eps"]).trial.nunique() if "system" not in d else d.groupby(["system", "method", "K", "eps"]).trial.nunique()
    for key, count in n.items():
        method, k = (key[-3], key[-2])
        assert count == (30 if method.startswith("tpm") or k <= 100 else 5), (key, count)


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
    d = d[d.eps.isin(EPS)]  # the Garver margin and SAA files also hold every percent (Fig. 5 sweep)
    d = d[d.K.isin(GRID) & (d.method.str.startswith("tpm") | (d.K <= 100) | (d.trial < 5))]  # Case A's older SAA trials 5-29 at K >= 200 are outside the protocol
    check_trials(d)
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


def paired(d, pairs=(("tpm", "saa"), ("tpm-m", "saa-c")), name="paired"):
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
    out.to_csv(OUT / f"{name}.csv", index=False)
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
    """Encoding error of every encoding on every system (K in GRID, 30 fits each; encoding.risk_table through
    experiments/encoding/remeasure.py, no solver). Size and solve time: Garver's encoding sweep under the protocol (experiments/garver/encoding_protocol.py,
    K = 1,000, 10 fits, three eps), the one system the study covers; PWL9 of the other two from their protocol solves."""
    enc = ["max", "pwl3", "pwl5", "pwl9", "pwl17"]
    sweep = pd.DataFrame([dict(enc=Path(f).stem.split("-eps")[0], s=r["solve_seconds"], status=r["status"], **r["size"])
                          for f in glob.glob("data/experiments/encoding/case_b-protocol-epyc/days-1000/trial-*/*.json") for r in [json.load(open(f))]])
    assert sweep.groupby("enc").size().eq(30).all() and set(sweep.enc) == set(enc) and (sweep.status != 9).all()
    sweep = sweep.groupby("enc").median(numeric_only=True)
    rows = []
    for system, name, root in (("A", "gep_dc", A), ("G", "garver_dc", G / "campaign"), ("R", "rts24_dc", R / "campaign-w10")):
        t = pd.read_csv(f"data/experiments/encoding/remeasure/{name}_risks.csv")  # experiments/encoding/remeasure.py run
        t = t[t.days.isin(GRID)]
        assert t.groupby("days").trial.nunique().eq(30).all() and t.days.nunique() == len(GRID)
        pwl9 = [json.load(open(f)) for trial in range(10) for f in glob.glob(str(root / f"days-1000/trial-{trial}/milp-eps*.json"))]
        assert len(pwl9) == 30
        near = t[(t.exact >= 0.005) & (t.exact <= 0.2)]  # around the three levels of eps
        for e in enc:
            if system == "G":
                size = {c: sweep.loc[e, c] for c in ("variables", "binaries", "constraints")} | {"solve_median_s": sweep.loc[e, "s"]}
            elif e == "pwl9":
                size = {c: np.median([r["size"][c] for r in pwl9]) for c in ("variables", "binaries", "constraints")} | {"solve_median_s": np.median([r["solve_seconds"] for r in pwl9])}
            else:
                size = dict(variables=np.nan, binaries=np.nan, constraints=np.nan, solve_median_s=np.nan)
            rows.append(dict(system=system, encoding=e, abs_error=(t[e] - t.exact).abs().mean(), rel_error_near_eps=((near[e] - near.exact).abs() / near.exact).mean(),
                             log_ratio=float(np.log(t[e] / t.exact).mean()), evaluations=len(t), **size))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "encoding.csv", index=False)
    return out


def ac_decisions(scores, margin_ac, margin_dc):
    """The six AC methods: the campaign's score file and the two margins' (experiments/margin/margin.py score-ac), which
    carry the verdicts on the AC reference; the margin's validation stays on the files' own terms."""
    frames = [scores, pd.read_csv(margin_ac, dtype={"plan": str}).assign(method="tpm-ac-m"), pd.read_csv(margin_dc, dtype={"plan": str}).assign(method="tpm-dc-m")]
    s = pd.concat(frames, ignore_index=True)
    s = s[s.days.isin(GRID)]
    s["verdict"] = s.verdict.fillna("no plan").replace(TO_PAPER)
    s["premium"] = s.cost_gap
    check_trials(s.rename(columns={"days": "K"}))
    assert set(s.verdict) <= {"feasible", "infeasible", "undetermined", "no plan"}
    return s


def check_ac(s, plans, optimum):
    """Every verdict and premium in the score files must follow from the reference intervals (plans: lo, hi, cost by key)."""
    j = s.join(plans[["lo", "hi", "cost"]].rename(columns={"lo": "ref_lo", "hi": "ref_hi", "cost": "plan_cost"}), on="plan")
    assert not (j.plan.notna() & j.ref_lo.isna()).any()
    assert ([("no plan" if pd.isna(a) else verdict(a, b, e)) for a, b, e in zip(j.ref_lo, j.ref_hi, j.eps)] == j.verdict).all()
    kept = j.plan.notna() & j.eps.map(optimum).notna()
    assert np.allclose(j.plan_cost[kept] / j.eps[kept].map(optimum) - 1, j.premium[kept])


def garver_ac():
    """Garver under AC: per-plan AC rates (frontier) and the three-way AC verdicts of the six methods."""
    days = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob(str(G / "ac/plans/*.csv")))
    days["failure"] = (days.ac_ratio > 0.01) | (days.unresolved_hours > 0)
    plans = days.groupby("plan").agg(n=("date", "size"), k=("failure", "sum"))
    plans["ac_p"] = plans.k / plans.n
    plans["ac_lo"], plans["ac_hi"] = zip(*[wilson(int(k), int(n)) for k, n in zip(plans.k, plans.n)])
    ref = reference("G")
    plans = plans.join(ref.rename(columns={"p": "dc_p", "lo": "dc_lo", "hi": "dc_hi"}))
    plans.reset_index().to_csv(OUT / "garver_ac_plans.csv", index=False)
    s = pd.read_csv(G / "ac/eps_sweep_scores.csv", dtype={"plan": str}).rename(columns={"ac_cost_gap": "cost_gap"})
    s = ac_decisions(s, "data/margin/b-ac.csv", "data/margin/b-dc-ac.csv")
    opt = {e: plans[plans.ac_hi <= e].cost.min() for e in sorted(s.eps.unique())}
    s["plan"] = [key_of("G", k) if isinstance(k, str) else None for k in s.plan]
    check_ac(s, plans.rename(columns={"ac_lo": "lo", "ac_hi": "hi"})[["lo", "hi", "cost"]], opt)
    s.to_csv(OUT / "garver_ac_decisions.csv", index=False)
    pd.Series(opt, name="ac_optimum").rename_axis("eps").to_csv(OUT / "garver_ac_optima.csv")
    return s


def rts_ac():
    s = ac_decisions(pd.read_csv(R / "ac/scores.csv"), "data/margin/rts24-ac.csv", "data/margin/rts24-864-dc-ac.csv")
    s["plan"] = [key_of("R", k) if not pd.isna(k) else None for k in s.plan]
    t = pd.concat(pd.read_csv(f) for f in glob.glob(str(R / "ac/truth/shard-*.csv"))).drop_duplicates(["position", "config_index"])
    t["failure"] = (t.ac_ratio > 0.01) | (t.unresolved_hours > 0)
    per = t.groupby("config_index").failure.agg(["sum", "size"])
    plans = pd.DataFrame([wilson(int(a), int(b)) for a, b in zip(per["sum"], per["size"])], columns=["lo", "hi"], index=per.index.astype(str))
    plans["cost"] = pd.read_csv(R / "truth_summary.csv").assign(key=lambda r: r.config_index.astype(str)).set_index("key").cost
    check_ac(s, plans, {e: plans[plans.hi <= e].cost.min() for e in EPS})
    s.to_csv(OUT / "rts_ac_decisions.csv", index=False)
    return s


def in_eps(path):
    """A solve file at one of the reported levels (the Garver files also hold the every-percent sweep of Fig. 5)."""
    return any(path.endswith(f"-eps{e:g}.json") for e in EPS)


def effort():
    """Median times per solve from the frozen solve files; simulation from the measured rates (see the summary note)."""
    rows = []
    for system, tpm_dir, saa_dir in (("A", A, A), ("G", G / "campaign", G / "campaign"), ("R", R / "campaign-w10", R / "campaign")):
        for k in GRID:
            fit = [json.load(open(f))["fit_seconds"] for f in glob.glob(str(tpm_dir / f"days-{k}/trial-*/fit.json"))]
            milp = [(lambda d: d["solve_seconds"] + d.get("compile_seconds", 0))(json.load(open(f)))
                    for f in glob.glob(str(tpm_dir / f"days-{k}/trial-*/milp-eps*.json")) if in_eps(f)]
            saa = [json.load(open(f)) for t in range(30 if k <= 100 else 5) for f in glob.glob(str(saa_dir / f"days-{k}/trial-{t}/saa-eps*.json")) if in_eps(f)]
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
    for name, frame in (("garver_ac", garver_ac().rename(columns={"days": "K"})), ("rts_ac", rts_ac().rename(columns={"days": "K"}))):
        frame = frame.assign(system=name)
        summarize(frame).to_csv(OUT / f"{name}_summary.csv", index=False)
        pooled = summarize(frame[frame.K.isin(GRID)], by=("system", "method", "eps"))
        pooled.to_csv(OUT / f"{name}_pooled.csv", index=False)
        print(pooled.round(3).to_string())
        pairs = (("tpm-ac", "tpm-dc"), ("tpm-ac", "saa-dc"), ("tpm-ac-m", "saa-c-dc"), ("tpm-ac-m", "tpm-dc-m"))
        print(paired(frame[frame.eps.isin(EPS)], pairs, f"{name}_paired").round(4).to_string())
    print(effort().round(1).to_string())
    for src, name in (("data/experiments/dc_simulation_timing.json", "dc_simulation_timing.json"),
                      ("data/case_b/rts24-864/simulation_timing.json", "rts24_simulation_timing.json"),
                      ("data/studies/reference_summary.csv", "gep_reference_summary.csv")):
        shutil.copy(src, OUT / name)
