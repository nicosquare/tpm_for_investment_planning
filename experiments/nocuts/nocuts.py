"""TPM MILP without the group cuts, every canonical campaign (4 Nov, assessment): are the group no-good cuts needed at the
TPM's own budget? Every campaign fit re-solved at eps 0.01 / 0.05 / 0.10 with cuts=False and the exact-risk check kept
(600 s, 3 threads, as the campaigns); compared with the campaign's solve (with cuts) on decision and time. Outputs in
data/nocuts/, the campaign files are not touched.
  solve SHARD N   -> data/nocuts/<campaign>/days-K/trial-T/milp-eps<eps>.json
  compare         -> data/nocuts/compare.csv
"""
import glob, json, sys
from pathlib import Path

import pandas as pd

OUT, EPS = Path("data/nocuts"), (0.01, 0.05, 0.10)
CAMPAIGNS = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/campaign",
             "garver-ac": "data/case_b/ac/tiebreak/ac", "rts24-dc": "data/case_b/rts24-864/campaign-w10",
             "rts24-ac": "data/case_b/rts24-864/ac/campaign"}
# garver-ac: the tie-break re-solve (27 Oct, exact-risk check) of the full-campaign fits (same model.pt); its K <= 500
JOBS = [(c, Path(f).parent) for c in CAMPAIGNS for f in sorted(glob.glob(f"{CAMPAIGNS[c]}/days-*/trial-*/fit.json"))]
JOBS.sort(key=lambda j: (int(j[1].parent.name[5:]) != 1000, j[0]))  # K = 1,000 first, as the RTS-24 check started


def out_path(case, folder, eps):
    return OUT / case / folder.parent.name / folder.name / f"milp-eps{eps:g}.json"


def solve(shard, shards):
    from tpm_for_investment_planning.case_a.milp import solve as solve_a
    from tpm_for_investment_planning.case_b.milp import solve as solve_b
    for case, folder in JOBS[shard::shards]:
        for eps in EPS:
            path = out_path(case, folder, eps)
            if not path.exists():
                r = (solve_a if case == "case-a" else solve_b)(folder, eps, threads=3, cuts=False)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(r, indent=1))
                print(path, r["status"], round(r["solve_seconds"], 1), flush=True)


def plan(r):
    m = r.get("milp") or {}
    return json.dumps(m.get("plan") or [m.get("battery_option_id"), m.get("solar_option_id")], sort_keys=True)


def compare():
    rows = []
    for case, folder in JOBS:
        for eps in EPS:
            b = out_path(case, folder, eps)
            if not b.exists():
                continue
            cut, plain = json.loads((folder / f"milp-eps{eps:g}.json").read_text()), json.loads(b.read_text())
            rows.append(dict(campaign=case, days=int(folder.parent.name[5:]), trial=folder.name, eps=eps,
                             cuts_status=cut["status"], plain_status=plain["status"], cuts_seconds=cut["solve_seconds"],
                             plain_seconds=plain["solve_seconds"], same_plan=plan(cut) == plan(plain)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "compare.csv", index=False)
    print(out.groupby(["campaign", "eps"]).agg(n=("trial", "size"), same=("same_plan", "mean"),
                                               plain_limit=("plain_status", lambda s: (s == 9).sum()),
                                               cuts_median=("cuts_seconds", "median"), plain_median=("plain_seconds", "median"),
                                               plain_max=("plain_seconds", "max")).round(2).to_string())


if __name__ == "__main__":
    solve(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "solve" else compare()
