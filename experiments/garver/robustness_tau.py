"""Failure-threshold sensitivity of the DC campaign (24 Oct, plan check D): tau = 0.5% and 2% instead of 1%.
Usage (from the repo root): robustness_tau.py TAU STAGE [args]
  reference           -> data/case_b/tau/tau-TAU/reference_summary.csv (P(failure day) per plan at TAU)
  fit SHARD N         TPM fits, trials 0-9 x days 10-1,000 (GPU from CUDA_VISIBLE_DEVICES)
  saa                 SAA, trials 0-9 x days 10-100 x eps 0.01/0.05/0.10 (9 threads; tie-break on)
  evaluate            -> evaluation.csv (MILPs come from `case-b milp-batch data/case_b/tau/tau-TAU --cuts`)
  protocol SHARD N    10 Nov: re-solve every MILP and SAA of the check under the global protocol (no group cuts,
                      NumericFocus 3, 3,600 s, 8 threads), on the same fits; replaced files move to <folder>/pre-protocol/
"""
import json, shutil, sys
from pathlib import Path

from tpm_for_investment_planning.case_b import garver

TAU = float(sys.argv[1])
# shortcut: the threshold is a module constant read by load_pool and bound as saa.build's default at import, so it is
# set here before the other modules load; give the campaign functions a tau argument if this becomes canonical
garver.TAU = TAU

from tpm_for_investment_planning.case_b import campaign, study  # noqa: E402

OUT = f"data/case_b/tau/tau-{TAU:g}"
TRAIN, VAL, DAYS, TRIALS = "data/case_b/train-s10", "data/case_b/val-s20", [10, 20, 50, 100, 200, 500, 1000], list(range(10))
stage = sys.argv[2]
if stage == "reference":
    study.summarize(["data/case_b/reference"], f"{OUT}/reference_summary.csv")
elif stage == "fit":
    campaign.fit_batch(TRAIN, VAL, OUT, DAYS, TRIALS, shard=(int(sys.argv[3]), int(sys.argv[4])))
elif stage == "saa":
    campaign.saa_batch(TRAIN, OUT, [10, 20, 50, 100], TRIALS, [0.01, 0.05, 0.10])
elif stage == "evaluate":
    campaign.evaluate(OUT, f"{OUT}/reference_summary.csv")
elif stage == "protocol":
    from tpm_for_investment_planning.case_b import milp, saa
    from tpm_for_investment_planning.case_b.model import load_pool, saa_inputs, training_days
    pool = None
    jobs = [(k, t) for k in DAYS for t in TRIALS][int(sys.argv[3])::int(sys.argv[4])]
    for k, t in jobs:
        folder = Path(OUT) / f"days-{k}" / f"trial-{t}"
        for eps in (0.01, 0.05, 0.10):
            for name in ("milp", "saa") if k <= 100 else ("milp",):
                path = folder / f"{name}-eps{eps:g}.json"
                if path.exists() and json.loads(path.read_text()).get("protocol"):
                    continue
                if path.exists():
                    (folder / "pre-protocol").mkdir(exist_ok=True)
                    shutil.move(path, folder / "pre-protocol" / path.name)
                if name == "milp":
                    r = milp.solve(folder, eps, threads=8, time_limit=3600.0, cuts=False, numeric_focus=3)
                else:
                    pool = pool if pool is not None else load_pool(TRAIN)
                    loads, cf = saa_inputs(training_days(pool, k, t))
                    r = saa.solve(loads, cf, eps, time_limit=3600.0, threads=8)
                r["protocol"] = True
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(r, indent=1, default=str))
                tmp.replace(path)
                print(path, r["status"], round(r["solve_seconds"], 1), flush=True)
