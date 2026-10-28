"""TPM-AC: the Case B TPM fitted on AC failure labels, against TPM-DC fitted on the same days with DC labels.

Stages (run from the repo root, after label_train.py):
  fit    TPM-AC on {100 (3 trials), 200 (3 trials), 400 (1)} of the 400 labelled training days (8 sampled plans per day,
         AC labels; checkpoint chosen on the 100 held-out labelled days), and TPM-DC on the same days (all 96 plans, DC
         labels from the training pool; checkpoint on the DC validation pool, as in the campaign). GPU if available.
  milp   their MILPs at eps 0.01 / 0.05 / 0.10.
  truth  AC risk of returned plans not yet in data/case_b/ac/plans (200 reference days, as the rare plans).
  score  data/case_b/ac/tpm_ac_scores.csv: every decision with its DC reference risk and AC risk.
Outputs under data/case_b/ac/tpm/<physics>-<days>/trial-<t>/ (fit.json, model.pt, risk.csv, milp-eps*.json)."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path("data/case_b/ac")
TAU, SEED, DAYS, HELD_OUT = 0.01, 7, 500, 100
SIZES = {100: (0, 1, 2), 200: (0, 1, 2), 400: (0,)}


def labelled_days():
    """Permutation order of the 500 labelled days (positions in the weather record): first 400 train, last 100 validate."""
    order = np.random.default_rng(SEED).permutation(6938)[:DAYS]
    return order[: DAYS - HELD_OUT], order[DAYS - HELD_OUT:]


def subset(train, days, trial):
    return train[:days] if trial == 0 else np.sort(np.random.default_rng(trial).choice(train, days, replace=False))


def ac_frame(model, garver):
    labels = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "train/shard-*.csv")))
    assert labels.unresolved_hours.sum() == 0, "unresolved AC hours in the training labels"
    plans = garver.configurations()
    rows = []
    for position, group in labels.groupby("position"):
        summaries = model._day_summaries(10, position // 500, 500, "6h")
        u = summaries.iloc[position % 500]
        for _, r in group.iterrows():
            rows.append(dict(position=position, config_index=r.config_index, **plans[int(r.config_index)],
                             failure=float(r.ac_ratio > TAU), **u.to_dict()))
    return pd.DataFrame(rows)


def save(model_obj, risk, out, meta, garver):
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model_obj.state_dict(), out / "model.pt")
    configs = garver.configurations()
    pd.DataFrame([{**c, "config_index": k, "tpm_p": p} for k, (c, p) in enumerate(zip(configs, risk))]).to_csv(out / "risk.csv", index=False)
    (out / "fit.json").write_text(json.dumps(meta, indent=1))


def fit_all():
    from tpm_for_investment_planning.case_b import garver, model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, valid = labelled_days()
    ac = ac_frame(model, garver)
    by_config = ac[ac.position.isin(valid)].groupby("config_index").failure.mean()
    ac_val = by_config.reindex(range(len(garver.configurations()))).fillna(by_config.mean()).to_numpy()
    dc_pool = model.load_pool("data/case_b/train-s10", uncertainty="6h")
    dc_val = model.empirical_risk(model.load_pool("data/case_b/val-s20", uncertainty="6h"))
    dates = model._weather()["temperature"].index
    for days, trials in SIZES.items():
        for trial in trials:
            chosen = subset(train, days, trial)
            for physics in ("ac", "dc"):
                out = ROOT / "tpm" / f"{physics}-{days}" / f"trial-{trial}"
                if (out / "fit.json").exists():
                    continue
                if physics == "ac":
                    rows = model.rows_tensor(ac[ac.position.isin(chosen)])
                    validation = ac_val
                else:
                    rows = model.rows_tensor(dc_pool, [(10, dates[p]) for p in chosen])
                    validation = dc_val
                fitted, best, history = model.fit(rows.to(device), validation, components=128, uncertainty="6h")
                meta = dict(physics=physics, days=days, trial=trial, rows=len(rows), components=128, features="base",
                            uncertainty="6h", selection="mae", selected=best)
                save(fitted, model.conditional_risk(fitted), out, meta, garver)
                print(f"fit {out}: {len(rows)} rows, selected {best}", flush=True)


def milps():
    """MILPs of every fit folder (tpm/<physics>-<days>/trial-t), 3 at a time."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from tpm_for_investment_planning.case_a.milp import _solve_and_save
    from tpm_for_investment_planning.case_b.milp import solve
    tasks = [(str(Path(f).parent), eps) for f in sorted(glob.glob(str(ROOT / "tpm/*/trial-*/fit.json")))
             for eps in (0.01, 0.05, 0.10) if not (Path(f).parent / f"milp-eps{eps:g}.json").exists()]
    print(f"{len(tasks)} MILPs", flush=True)
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
        for done in as_completed([pool.submit(_solve_and_save, f, e, 3, solve, True) for f, e in tasks]):
            print(done.result(), flush=True)


def returned_plans():
    rows = []
    for path in glob.glob(str(ROOT / "tpm/*/trial-*/milp-eps*.json")):
        r = json.loads(Path(path).read_text())
        plan = (r.get("milp") or {}).get("plan")
        folder = Path(path).parent
        rows.append(dict(physics=folder.parent.name.split("-")[0], days=int(folder.parent.name.split("-")[1]),
                         trial=int(folder.name[6:]), eps=r["eps"], status=r["status"],
                         plan="".join(str(plan[c]) for c in ("4-6", "2-6", "3-5", "2-5", "5-6")) if plan else None))
    return pd.DataFrame(rows)


def truth():
    import importlib.util, multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    spec = importlib.util.spec_from_file_location("evaluate_plans", ROOT / "evaluate_plans.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    from tpm_for_investment_planning.case_b import garver
    days = np.random.default_rng(0).permutation(6938)[:200]
    configs = garver.configurations()
    new = sorted(set(returned_plans().plan.dropna()) - {Path(f).stem for f in glob.glob(str(ROOT / "plans/*.csv"))})
    print(f"{len(new)} new plans to evaluate under AC", flush=True)
    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("spawn")) as pool:
        for code in new:
            acr = pd.DataFrame(pool.map(ev.day_job, [(code, int(d)) for d in days], chunksize=4))
            k = configs.index(dict(zip(garver.CANDIDATES, map(int, code))))
            dc = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"data/case_b/reference/seed-0/chunk-*/config-{k:03d}.parquet")))
            acr.merge(dc[["date", "shed_ratio"]].rename(columns={"shed_ratio": "dc_ratio"}), on="date").assign(plan=code).to_csv(ROOT / f"plans/{code}.csv", index=False)
            print(f"{code}: AC fail {np.mean(acr.ac_ratio > TAU):.3f}", flush=True)


def score():
    decisions = returned_plans()
    ac = pd.concat(pd.read_csv(f, dtype={"plan": str}) for f in glob.glob(str(ROOT / "plans/*.csv")))
    ac_p = ac.groupby("plan").ac_ratio.apply(lambda x: (x > TAU).mean()).rename("ac_p")
    ref = pd.read_csv("data/case_b/reference_summary.csv")
    ref["plan"] = ref[["4-6", "2-6", "3-5", "2-5", "5-6"]].astype(int).astype(str).agg("".join, axis=1)
    out = decisions.merge(ac_p, left_on="plan", right_index=True, how="left").merge(
        ref[["plan", "p", "cost"]].rename(columns={"p": "dc_p"}), on="plan", how="left")
    out["ac_safe"], out["dc_safe"] = out.ac_p <= out.eps, out.dc_p <= out.eps
    out.to_csv(ROOT / "tpm_ac_scores.csv", index=False)
    print(out.groupby(["eps", "physics", "days"]).agg(n=("trial", "size"), ac_safe=("ac_safe", "mean"), dc_safe=("dc_safe", "mean"),
                                                      cost=("cost", "mean")).round(3).to_string())


if __name__ == "__main__":
    {"fit": fit_all, "milp": milps, "truth": truth, "score": score}[sys.argv[1]]()
