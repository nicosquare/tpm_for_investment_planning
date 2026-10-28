"""Case B (Garver G1, DC) canonical campaign, stage by stage (run from the repo root; outputs under data/case_b/):

  pools      training pool (all 6,938 weather days, load draw 10) and validation pool (load draw 20), all 96 plans
  truth      reference: all days x load draws 0, 1, 2 -> data/case_b/reference_summary.csv
  fits       TPM C = 128, 6-hour blocks, K in 10-1,000 days x trials 0-29; --workers GPU shards (each waits for a GPU)
  milps      exact-risk TPM MILPs with group cuts and the tie-break at eps 0.01 / 0.05 / 0.10
  saa        SAA (with its tie-break) on the same days: 30 trials up to 100 days, 5 from 200; 1 h, 9 threads; --shard I/N
  csaa       conservative SAA (conservative_saa.py): solves (--shard I/N, reusing the SAA counts), then `csaa-select`
  evaluate   every TPM and SAA decision against the reference -> data/case_b/campaign/evaluation.csv

  uv run --all-groups python experiments/garver/pipeline.py STAGE [--cores 70-79] [--workers 3] [--shard 0/2]
Robustness checks: robustness_heldout.py (A, B) and robustness_tau.py (D); see experiments/README.md.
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
    elif name == "milps":
        run(uv("case-b", "milp-batch", OUT, "--workers", str(a.workers), "--threads", "3", "--cuts"), cores_spec=a.cores, log=f"{OUT}-milp.log")
    elif name == "saa":
        for days, trials in (("10,20,50,100", TRIALS), ("200,500,1000", "0,1,2,3,4")):
            run(uv("case-b", "saa-batch", TRAIN, OUT, "--days", days, "--trials", trials, "--shard", a.shard), cores_spec=a.cores,
                log=f"{OUT}-saa-{a.shard.replace('/', 'of')}.log")
    elif name == "csaa":
        i, n = a.shard.split("/")
        run(uv("experiments/garver/conservative_saa.py", "solve", i, n), cores_spec=a.cores, log=f"data/case_b/conservative_saa-{i}.log")
    elif name == "csaa-select":
        run(uv("experiments/garver/conservative_saa.py", "select"), cores_spec=a.cores, log="data/case_b/conservative_saa-select.log")
    elif name == "evaluate":
        run(uv("case-b", "evaluate", OUT), cores_spec=a.cores, log=f"{OUT}-evaluation.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("pools", "truth", "fits", "milps", "saa", "csaa", "csaa-select", "evaluate"))
    p.add_argument("--cores", help="cores to pin to, e.g. 70-79 (default: unpinned)")
    p.add_argument("--workers", type=int, default=3, help="simulation workers / MILP workers / GPU fit shards")
    p.add_argument("--shard", default="0/1", help="SAA and conservative SAA: I/N runs every N-th job from I")
    a = p.parse_args()
    stage(a.stage, a)
