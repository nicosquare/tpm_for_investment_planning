"""Shift test (27 Oct): plan for stress days. Chance constraint P(failure | plan, day in S) <= eps for a subset S of days
defined on the uncertainty the TPM models: "demand" (total demand >= its 75th percentile), "wind" (mean wind <= its
25th percentile), "both". Thresholds from the truth days.

Methods (same K training days per trial as the campaigns; Garver K 100 / 500, RTS-24 K 100 / 1,000; trials 0-9):
  tpm-cond     the campaign's TPM conditioned on S: each component's weight times its probability of S (a sum of
               independent Gaussian leaves is Gaussian), same MILP (exact-risk check); no refit, no new labels
  tpm-naive    the campaign's TPM, unconditioned
  count-all, mlp-all       plan-only, all K days (no notion of S)
  count-sub, mlp-sub, logistic-sub   plan-only, retrained on the training days in S (about K/4, K/16 for "both")
  mlp-ctx      MLP on (plan, the day's uncertainty) on all K days, its risk averaged over the training days in S
               (a MILP would need one copy per such day, like SAA)
Classifier decisions by enumeration (= their exact MILP). Truth: the truth days in S, Wilson 95%.
  prep CASE    thresholds, truth per (shift, plan) -> data/shift/CASE/{thresholds.json, truth.csv}
  run CASE SHIFT -> data/shift/CASE/scores-SHIFT.csv; conditioned TPM folders under data/shift/CASE/tpm-cond/
"""
import json, os, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifier import LAMBDAS, decide, features, fit  # plan-only classifiers of the classifier probe

from tpm_for_investment_planning.case_a.evaluate import wilson

ROOT, EPS, SHIFTS = Path("data/shift"), (0.05, 0.10), ("demand", "wind", "both")
TRIALS = range(int(os.environ.get("TRIALS", 10)))  # RTS-24: 5 (27 Oct)
FITS, TAG = os.environ.get("FITS"), os.environ.get("TAG", "")  # FITS: other TPM fits (folder with days-K/trial-t); TAG: output suffix; then TPM only  # eps 0.01: no plan meets it under some shifts


def setup(case):
    from tpm_for_investment_planning.case_b import garver, model, rts24
    if case == "b":
        cands = garver.CANDIDATES
        load = lambda p: model.load_pool(p, uncertainty="6h")
        return dict(cands=cands, wind=[0, 1, 2, 3], demand=[4, 5, 6, 7], load=load, train="data/case_b/train-s10",
                    val="data/case_b/val-s20", truth=["data/case_b/reference"], sizes=(100, 500),
                    fits=lambda k, t: Path(FITS or "data/case_b/campaign") / f"days-{k}" / f"trial-{t}", hi_rule=False)
    return dict(cands=rts24.CANDIDATES_DC, wind=[0, 1, 2, 3], demand=[8, 9, 10, 11], load=rts24.load_pool,
                train="data/case_b/rts24/train-s10", val="data/case_b/rts24/val-s20", truth=["data/case_b/rts24/truth-s0"],
                sizes=(100, 1000), fits=lambda k, t: Path(FITS or "data/case_b/rts24/campaign-w10") / f"days-{k}" / f"trial-{t}", hi_rule=True)


def in_shift(frame, cfg, th, shift):
    """Boolean per row: the row's day is in S."""
    d = frame[[f"u{i}" for i in cfg["demand"]]].sum(axis=1) >= th["demand"]
    w = frame[[f"u{i}" for i in cfg["wind"]]].mean(axis=1) <= th["wind"]
    return {"demand": d, "wind": w, "both": d & w}[shift].to_numpy()


def per_plan(frame, n_plans):
    g = frame.groupby("config_index").failure.agg(["sum", "size"]).reindex(range(n_plans), fill_value=0)
    return g["sum"].to_numpy(float), g["size"].to_numpy(float)


def conditioned(model, cfg, th, shift):
    """Copy of the mixture with mixture logits + log P(S | component); and the model's P(S)."""
    import copy
    from tpm import assign_categorical_mixture_parameters, categorical_mixture_parameters
    m = copy.deepcopy(model)
    with torch.no_grad():
        p = categorical_mixture_parameters(m)
        loc, scale = p["gaussian_location"].detach().double(), p["gaussian_log_scale"].detach().double().exp()
        g0 = len(cfg["cands"]) + 1  # Gaussian columns follow the decisions and the failure label: u_i is Gaussian column i
        col = lambda idx: (loc[:, idx].sum(1).numpy(), np.sqrt((scale[:, idx] ** 2).sum(1).numpy()))
        dm, ds = col(cfg["demand"]); wm, ws = col(cfg["wind"])
        mass = {"demand": norm.sf(th["demand"], dm, ds), "wind": norm.cdf(4 * th["wind"], wm, ws)}
        mass["both"] = mass["demand"] * mass["wind"]
        logits = p["mixture_logits"].detach().double()
        prior = torch.softmax(logits, 0).numpy()
        # floor at e^-20 of the largest mass: negligible weight, keeps the MILP's exp curves in range
        log_mass = np.log(np.maximum(mass[shift], mass[shift].max() * np.exp(-20)))
        assign_categorical_mixture_parameters(m, mixture_logits=logits + torch.tensor(log_mass))
    return m, float((prior * mass[shift]).sum())


def ctx_fit(rows, x_plan, u_cols, val_rows, val_target, steps, device):
    """MLP on (one-hot plan, standardized uncertainty); returns a function plan-risk averaged over given days' u."""
    torch.manual_seed(0)
    u = rows[u_cols].to_numpy(); mu, sd = u.mean(0), u.std(0) + 1e-9
    plan_idx = torch.tensor(rows.config_index.to_numpy(), device=device)
    xu = torch.tensor((u - mu) / sd, device=device)
    xp = x_plan.to(device)
    y = torch.tensor(rows.failure.to_numpy(), device=device)
    net = torch.nn.Sequential(torch.nn.Linear(xp.shape[1] + xu.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                              torch.nn.ReLU(), torch.nn.Linear(64, 1)).double().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)

    def risk(days_u):
        z = torch.tensor((days_u - mu) / sd, device=device)
        out = torch.zeros(len(xp), dtype=torch.float64, device=device)
        with torch.no_grad():
            for chunk in z.split(64):
                inp = torch.cat([xp.repeat(len(chunk), 1), chunk.repeat_interleave(len(xp), 0)], 1)
                out += torch.sigmoid(net(inp).squeeze(1)).view(len(chunk), len(xp)).sum(0)
        return (out / len(z)).cpu().numpy()

    best, best_state = None, None
    for step in range(1, steps + 1):
        pick = torch.randint(len(y), (16384,), device=device)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(torch.cat([xp[plan_idx[pick]], xu[pick]], 1)).squeeze(1), y[pick])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:  # checkpoint on the validation days in S, as the TPM's validation selection
            err = np.abs(risk(val_rows) - val_target).mean()
            if best is None or err < best:
                best, best_state = err, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return risk


if __name__ == "__main__":
    stage, case = sys.argv[1], sys.argv[2]
    cfg = setup(case)
    from tpm_for_investment_planning.case_b import garver
    plans_list = garver.configurations(cfg["cands"])
    n_plans = len(plans_list)
    out = ROOT / case
    out.mkdir(parents=True, exist_ok=True)
    if stage == "prep":
        truth_rows = pd.concat(cfg["load"](p) for p in cfg["truth"])
        days = truth_rows.drop_duplicates("day")
        th = dict(demand=float(days[[f"u{i}" for i in cfg["demand"]]].sum(axis=1).quantile(0.75)),
                  wind=float(days[[f"u{i}" for i in cfg["wind"]]].mean(axis=1).quantile(0.25)))
        (out / "thresholds.json").write_text(json.dumps(th))
        net_cost = None
        if case == "rts24":
            from tpm_for_investment_planning.case_b import rts24
            net = rts24.transition(); cost = [net.cost(p) for p in plans_list]
        else:
            cost = [garver.investment_cost(p) for p in plans_list]
        frames = []
        for shift in ("all",) + SHIFTS:
            sub = truth_rows if shift == "all" else truth_rows[in_shift(truth_rows, cfg, th, shift)]
            k, n = per_plan(sub, n_plans)
            lohi = np.array([wilson(int(a), int(b)) for a, b in zip(k, n)])
            frames.append(pd.DataFrame(dict(shift=shift, config_index=range(n_plans), p=k / n, lo=lohi[:, 0], hi=lohi[:, 1], n=n, cost=cost)))
            print(shift, "days", int(n[0]), "risk quantiles", np.quantile(k / n, [0.1, 0.5, 0.9]).round(3), flush=True)
        pd.concat(frames).to_csv(out / "truth.csv", index=False)
    elif stage == "run":
        from tpm_for_investment_planning.case_b import milp, model as mixture
        th = json.loads((out / "thresholds.json").read_text())
        truth = pd.read_csv(out / "truth.csv")
        train, val = cfg["load"](cfg["train"]), cfg["load"](cfg["val"])
        u_cols = [c for c in train.columns if c.startswith("u") and c[1:].isdigit()]
        levels = [m + 1 for m in cfg["cands"].values()]
        plans = np.array([[p[c] for c in cfg["cands"]] for p in plans_list])
        xs = {"logistic": features(plans, levels, True), "mlp": features(plans, levels, False)}
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rows = []
        for shift in [sys.argv[3]]:
            t_s = truth[truth["shift"] == shift].sort_values("config_index")
            p_true, lohi, cost = t_s.p.to_numpy(), t_s[["lo", "hi"]].to_numpy(), t_s.cost.to_numpy()
            optimum = {e: cost[(lohi[:, 1] if cfg["hi_rule"] else p_true) <= e].min() for e in EPS}
            val_s = val[in_shift(val, cfg, th, shift)]
            vk, vn = per_plan(val_s, n_plans); val_target = vk / vn
            val_u = val_s.drop_duplicates("day")[u_cols].to_numpy()
            for size in cfg["sizes"]:
                for t in TRIALS:
                    days = set(mixture.training_days(train, size, t))
                    tr = train[train.day.isin(days)]
                    tr_s = tr[in_shift(tr, cfg, th, shift)]
                    risks, extra = {}, {}
                    # TPM, conditioned and naive
                    folder = cfg["fits"](size, t)
                    tpm = milp.load_fit(folder)
                    risks["tpm-naive"] = mixture.conditional_risk(tpm, None, cfg["cands"])
                    cond, p_s = conditioned(tpm, cfg, th, shift)
                    risks["tpm-cond"] = mixture.conditional_risk(cond, None, cfg["cands"])
                    cdir = out / f"tpm-cond{TAG}" / shift / f"days-{size}" / f"trial-{t}"
                    cdir.mkdir(parents=True, exist_ok=True)
                    shutil.copy(folder / "fit.json", cdir / "fit.json")
                    torch.save(cond.state_dict(), cdir / "model.pt")
                    milp_s = {}
                    for eps in EPS:
                        path = cdir / f"milp-eps{eps:g}.json"
                        if not path.exists():
                            path.write_text(json.dumps(milp.solve(cdir, eps, threads=3, cuts=True), indent=1))
                        milp_s[eps] = json.loads(path.read_text())
                    extra["tpm-cond"] = dict(model_share=p_s, empirical_share=tr_s.day.nunique() / tr.day.nunique())
                    # plan-only classifiers on all days and on the days in S
                    for tag, frame in (() if FITS else (("all", tr), ("sub", tr_s))):
                        k, n = per_plan(frame, n_plans)
                        risks[f"count-{tag}"] = np.where(n > 0, k / np.maximum(n, 1), 1.0)
                        for kind in (("mlp",) if tag == "all" else ("mlp", "logistic")):
                            fits = {lam: fit(xs[kind], k, np.maximum(n, 1e-9), kind, lam) for lam in LAMBDAS}
                            target = val_target if tag == "sub" else per_plan(val, n_plans)[0] / per_plan(val, n_plans)[1]
                            risks[f"{kind}-{tag}"] = fits[min(fits, key=lambda l: np.abs(fits[l] - target).mean())]
                    # contextual classifier averaged over the training days in S
                    ctx = None if FITS else ctx_fit(tr, xs["mlp"], u_cols, val_u, val_target, steps=3000 if case == "rts24" else 2000, device=device)
                    if ctx:
                        risks["mlp-ctx"] = ctx(tr_s.drop_duplicates("day")[u_cols].to_numpy())
                    extra["mlp-ctx"] = dict(copies=tr_s.day.nunique())
                    for name, risk in risks.items():
                        for eps in EPS:
                            if name == "tpm-cond":
                                plan = (milp_s[eps].get("milp") or {}).get("plan")
                                i = plans_list.index(plan) if plan else None
                                seconds = milp_s[eps]["solve_seconds"]
                            else:
                                i, seconds = decide(risk, cost, eps), None
                            verdict = "no plan" if i is None else ("unsafe" if lohi[i, 0] > eps else ("indist." if lohi[i, 1] > eps else "safe"))
                            rows.append(dict(case=case, shift=shift, model=name, days=size, trial=t, eps=eps, error=np.abs(risk - p_true).mean(),
                                             verdict=verdict, cost_gap=np.nan if i is None else cost[i] / optimum[eps] - 1, seconds=seconds,
                                             stress_days=tr_s.day.nunique(), **extra.get(name, {})))
                    print(case, shift, size, t, {m: round(float(np.abs(r - p_true).mean()), 4) for m, r in risks.items()}, flush=True)
                    pd.DataFrame(rows).to_csv(out / f"scores-{shift}{TAG}.csv", index=False)
