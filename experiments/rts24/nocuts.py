"""RTS-24 MILP without the group cuts (4 Nov, assessment): are the group no-good cuts needed at the TPM's own budget?
The K = 1,000 fits of the DC (campaign-w10) and AC (ac/campaign) campaigns, 30 trials each, re-solved at eps 0.01 / 0.05 /
0.10 with cuts=False and the exact-risk check kept (600 s, 3 threads, as the campaign); compared with the campaign's
solve (with cuts) on decision and time. Outputs in nocuts/, the campaign files are not touched.
  solve SHARD N   -> data/case_b/rts24-864/nocuts/<dc|ac>/trial-T/milp-eps<eps>.json
  compare         -> data/case_b/rts24-864/nocuts/compare.csv
"""
import glob, json, sys
from pathlib import Path

import pandas as pd

ROOT = Path("data/case_b/rts24-864")
OUT, EPS = ROOT / "nocuts", (0.01, 0.05, 0.10)
FITS = {"dc": ROOT / "campaign-w10/days-1000", "ac": ROOT / "ac/campaign/days-1000"}
JOBS = [(c, Path(f).parent) for c in FITS for f in sorted(glob.glob(str(FITS[c] / "trial-*/fit.json")))]


def solve(shard, shards):
    from tpm_for_investment_planning.case_b.milp import solve as milp
    for case, folder in JOBS[shard::shards]:
        for eps in EPS:
            path = OUT / case / folder.name / f"milp-eps{eps:g}.json"
            if not path.exists():
                r = milp(folder, eps, threads=3, cuts=False)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(r, indent=1))
                print(path, r["status"], round(r["solve_seconds"], 1), flush=True)


def compare():
    rows = []
    for case, folder in JOBS:
        for eps in EPS:
            a, b = folder / f"milp-eps{eps:g}.json", OUT / case / folder.name / f"milp-eps{eps:g}.json"
            if not b.exists():
                continue
            cut, plain = json.loads(a.read_text()), json.loads(b.read_text())
            plan = lambda r: (r.get("milp") or {}).get("plan")
            rows.append(dict(case=case, trial=folder.name, eps=eps, cuts_status=cut["status"], plain_status=plain["status"],
                             cuts_seconds=cut["solve_seconds"], plain_seconds=plain["solve_seconds"],
                             same_plan=plan(cut) == plan(plain)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "compare.csv", index=False)
    print(out.groupby(["case", "eps"]).agg(n=("trial", "size"), same=("same_plan", "mean"),
                                           plain_limit=("plain_status", lambda s: (s == 9).sum()),
                                           cuts_median=("cuts_seconds", "median"), plain_median=("plain_seconds", "median"),
                                           plain_max=("plain_seconds", "max")).round(2).to_string())


if __name__ == "__main__":
    solve(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "solve" else compare()
