"""Failure-threshold sensitivity of the DC campaign (24 Oct, plan check D): tau = 0.5% and 2% instead of 1%.
Usage (from the repo root): robustness_tau.py TAU STAGE [args]
  reference           -> data/case_b/tau/tau-TAU/reference_summary.csv (P(failure day) per plan at TAU)
  fit SHARD N         TPM fits, trials 0-9 x days 10-1,000 (GPU from CUDA_VISIBLE_DEVICES)
  saa                 SAA, trials 0-9 x days 10-100 x eps 0.01/0.05/0.10 (9 threads; tie-break on)
  evaluate            -> evaluation.csv (MILPs come from `case-b milp-batch data/case_b/tau/tau-TAU --cuts`)
"""
import sys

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
