"""Garver (DC), stage by stage (run from the repo root; outputs under data/case_b/):

  pools        training pool (all 6,938 weather days, load draw 10) and validation pool (load draw 20), all 96 plans
  truth        reference: all days x load draws 0, 1, 2 -> data/case_b/reference_summary.csv
  fits         TPM C = 128, 6-hour blocks, K in 10-1,000 days x trials 0-29; --workers GPU shards (each waits for a GPU)
  (solve)      every TPM and SAA MILP under the protocol: experiments/solve/solve.py
  csaa-select  conservative SAA's plan per K, trial and eps (conservative_saa.py)
  evaluate     every TPM and SAA decision against the reference -> data/case_b/campaign/evaluation.csv

  uv run --all-groups python experiments/garver/pipeline.py STAGE [--cores 70-79] [--workers 3]
Encoding sizes and errors (Table V): encoding_protocol.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

from tpm_for_investment_planning.resources import cores, run, uv, wait_for_gpu

TRAIN, VAL, OUT = "data/case_b/train-s10", "data/case_b/val-s20", "data/case_b/campaign"
DAYS, TRIALS = "10,20,50,100,200,500,1000", ",".join(map(str, range(30)))


def fit_shard(i, a):
    pinned = cores(a.cores)
    share = pinned and pinned[i::a.workers]  # disjoint cores per shard
    run(uv("case-b", "fit-batch", TRAIN, VAL, OUT, "--days", DAYS, "--trials", TRIALS, "--shard", f"{i}/{a.workers}"),
        cores_spec=",".join(map(str, share)) if share else None, gpu=wait_for_gpu(allow_cpu=True), log=f"{OUT}-fit-{i}.log")


def stage(name, a):
    if name == "pools":
        for pool, seed in ((TRAIN, "10"), (VAL, "20")):
            run(uv("case-b", "study", pool, "--load-seeds", seed, "--chunk-days", "500", "--workers", str(a.workers)),
                cores_spec=a.cores, log=f"{pool}.log")
    elif name == "truth":
        run(uv("case-b", "study", "data/case_b/reference", "--load-seeds", "0,1,2", "--chunk-days", "500", "--workers", str(a.workers)),
            cores_spec=a.cores, log="data/case_b/reference.log")
        run(uv("case-b", "reference", "data/case_b/reference", "--output", "data/case_b/reference_summary.csv"), cores_spec=a.cores,
            log="data/case_b/reference_summary.log")
    elif name == "fits":
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(lambda i: fit_shard(i, a), range(a.workers)))
    elif name == "csaa-select":
        run(uv("experiments/garver/conservative_saa.py", "select"), cores_spec=a.cores, log="data/case_b/conservative_saa-select.log")
    elif name == "evaluate":
        run(uv("case-b", "evaluate", OUT), cores_spec=a.cores, log=f"{OUT}-evaluation.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("pools", "truth", "fits", "csaa-select", "evaluate"))
    p.add_argument("--cores", help="cores to pin to, e.g. 70-79 (default: unpinned)")
    p.add_argument("--workers", type=int, default=3, help="simulation workers / GPU fit shards")
    a = p.parse_args()
    stage(a.stage, a)
