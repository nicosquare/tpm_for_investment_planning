"""Failure-weighted training probe on Case A and Garver (27 Oct): does joint NLL + w x conditional NLL (w = 10, the
RTS-24 choice) change the TPM's decisions where joint MLE was used? Same pools, settings and trials as the canonical
campaigns; paired with their w = 0 fits (exact-risk MILPs since 26 Oct).
  fit CASE K T     CASE a (Case A) or b (Garver) -> data/probe-w/CASE/w10/days-K/trial-T
  milps            exact-risk MILPs with cuts (and the Garver tie-break) at eps 0.01 / 0.05 / 0.10
  score            truth verdicts (Wilson 95%), cost gap and validation error, w = 10 vs the campaign's w = 0 -> scores.csv
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, W, EPS = Path("data/probe-w"), 10.0, (0.01, 0.05, 0.10)
SIZES = {"a": (100, 500, 2000), "b": (20, 100, 500)}
CAMPAIGN = {"a": Path("data/fits/sweep-6h-k128-pool10k"), "b": Path("data/case_b/campaign")}


def fit(case, k, t):
    out = ROOT / case / f"w{W:g}" / f"days-{k}" / f"trial-{t}"
    if (out / "fit.json").exists():
        return
    if case == "a":
        from tpm_for_investment_planning.case_a.model import fit_run
        fit_run("data/studies/train-s13-10k", "data/studies/val-s2001", k, out, t, components=128, uncertainty="6h", conditional_weight=W)
    else:
        from tpm_for_investment_planning.case_b.model import fit_run
        fit_run("data/case_b/train-s10", "data/case_b/val-s20", k, out, t, components=128, uncertainty="6h", conditional_weight=W)


def truth(case):
    """(key -> (cost, lo, hi)) and the optimum's cost per eps, from the frozen reference."""
    from tpm_for_investment_planning.case_b import garver
    if case == "a":
        r = pd.read_csv("data/studies/reference_summary.csv")
        r["key"] = list(zip(r.battery_option_id, r.solar_option_id))
    else:
        r = pd.read_csv("data/case_b/reference_summary.csv")
        r["key"] = [tuple(int(v) for v in row) for row in r[list(garver.CANDIDATES)].to_numpy()]
    return r.set_index("key")[["cost", "p", "lo", "hi"]], {e: r[r.p <= e].cost.min() for e in EPS}


def key(case, r):
    m = r.get("milp")
    if not m:
        return None
    if case == "a":
        return (m["battery_option_id"], m["solar_option_id"])
    from tpm_for_investment_planning.case_b import garver
    return tuple(int(m["plan"][c]) for c in garver.CANDIDATES)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "fit":
        fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif stage == "milps":
        from tpm_for_investment_planning.case_a.milp import solve as solve_a
        from tpm_for_investment_planning.case_b.milp import solve as solve_b
        for f in sorted(glob.glob(str(ROOT / "*/w*/days-*/trial-*/fit.json"))):
            folder, case = Path(f).parent, Path(f).parts[2]
            for eps in EPS:
                path = folder / f"milp-eps{eps:g}.json"
                if not path.exists():
                    r = (solve_a if case == "a" else solve_b)(folder, eps, threads=3, cuts=True)
                    path.write_text(json.dumps(r, indent=1))
                    print(path, r["status"], round(r["solve_seconds"], 1), flush=True)
    elif stage == "score":
        rows = []
        for case in ("a", "b"):
            ref, optimum = truth(case)
            for w, base in ((W, ROOT / case / f"w{W:g}"), (0.0, CAMPAIGN[case])):
                for k in SIZES[case]:
                    for t in range(10):
                        folder = base / f"days-{k}" / f"trial-{t}"
                        if not (folder / "fit.json").exists():
                            continue
                        selected = json.loads((folder / "fit.json").read_text())["selected"]
                        for eps in EPS:
                            path = folder / f"milp-eps{eps:g}.json"
                            if not path.exists():
                                continue
                            plan = key(case, json.loads(path.read_text()))
                            row = dict(case=case, w=w, days=k, trial=t, eps=eps, error=selected.get("validation_mae", selected.get("validation_error")),
                                       update=selected["update"], verdict="no plan", cost_gap=np.nan)
                            if plan is not None:
                                c, p, lo, hi = ref.loc[[plan]].iloc[0]
                                row.update(verdict="unsafe" if lo > eps else ("indist." if hi > eps else "safe"), cost_gap=c / optimum[eps] - 1)
                            rows.append(row)
        out = pd.DataFrame(rows)
        out.to_csv(ROOT / "scores.csv", index=False)
        out["safe"] = out.verdict == "safe"
        print(out.groupby(["case", "days", "w"]).error.median().unstack().round(4).to_string())
        print(out.pivot_table(index=["case", "eps", "days"], columns="w", values="safe", aggfunc="mean").round(2).to_string())
        print(out[out.safe].pivot_table(index=["case", "eps"], columns="w", values="cost_gap", aggfunc="median").round(3).to_string())
