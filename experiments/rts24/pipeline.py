"""RTS-24 (DC and AC), stage by stage (run from the repo root; outputs under data/case_b/rts24-864/). The instance
(transition scenario and the 864-plan candidate list) is case_b.rts24; the candidate corridors come from the AC
backward elimination of ac/backward_ac.py.

  pools      full-coverage pools, every one of the 864 plans on every day: train-s10 (2,000 days, load draw 10),
             val-s20 (2,000 days, load draw 20), truth-s0 (all 6,938 days, load draw 0); --shard I/N, --workers per shard
  truth      per-plan reference with Wilson intervals -> data/case_b/rts24-864/truth_summary.csv
  fits       TPM C = 128, 6-hour blocks, loss joint NLL + w x NLL(failure | plan) (--w, 10 in the paper),
             K 10-1,000 x trials 0-29; --workers GPU shards -> campaign-w<w>/
  ac-fits    TPM-AC on the AC labels (ac/labels.py) -> ac/campaign/
  (solve)    every TPM and SAA MILP under the protocol: experiments/solve/solve.py
  score      every DC decision against the reference -> campaign-w<w>/scores.csv
  ac-score   every AC decision against the AC reference (ac/truth.py; longer references: ac/reference_extensions.py)

  uv run --all-groups python experiments/rts24/pipeline.py STAGE [--w 10] [--cores 60-69] [--workers 3] [--shard 0/2]
"""
import argparse, os
from concurrent.futures import ThreadPoolExecutor

from tpm_for_investment_planning.resources import cores, run, uv, wait_for_gpu

HERE, ROOT = "experiments/rts24", "data/case_b/rts24-864"


def fit_shard(i, a, script="campaign.py", log=None):
    pinned = cores(a.cores)
    share = ",".join(map(str, pinned[i::a.workers])) if pinned else None
    run(uv(f"{HERE}/{script}", "fits", str(i), str(a.workers)), cores_spec=share, gpu=wait_for_gpu(allow_cpu=True),
        log=log or f"{ROOT}/campaign-w{a.w:g}-fits-{i}.log")


def stage(name, a):
    os.environ["W"] = f"{a.w:g}"
    i, n = a.shard.split("/")
    if name == "pools":
        run(uv("-c", f"from tpm_for_investment_planning.case_b import rts24\n"
                     f"for pool, seed, chunks in (('train-s10', 10, range(4)), ('val-s20', 20, range(4)), ('truth-s0', 0, range(14))):\n"
                     f"    rts24.run_pool(f'{ROOT}/' + pool, seed, chunks, workers={a.workers}, shard=({i}, {n}))"),
            cores_spec=a.cores, log=f"{ROOT}/pools-{i}.log")
    elif name == "truth":
        run(uv(f"{HERE}/truth_summary.py"), cores_spec=a.cores, log=f"{ROOT}/truth_summary.log")
    elif name == "fits":
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(lambda k: fit_shard(k, a), range(a.workers)))
    elif name == "ac-fits":
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(lambda k: fit_shard(k, a, "ac/campaign.py", f"{ROOT}/ac/campaign-fits-{k}.log"), range(a.workers)))
    elif name == "score":
        run(uv(f"{HERE}/campaign.py", "score"), cores_spec=a.cores, log=f"{ROOT}/campaign-w{a.w:g}-score.log")
    elif name == "ac-score":
        run(uv(f"{HERE}/ac/campaign.py", "score"), cores_spec=a.cores, log=f"{ROOT}/ac/score.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("pools", "truth", "fits", "ac-fits", "score", "ac-score"))
    p.add_argument("--w", type=float, default=10.0, help="weight of the failure term in the TPM loss (0: joint MLE)")
    p.add_argument("--cores", help="cores to pin to, e.g. 60-69 (default: unpinned)")
    p.add_argument("--workers", type=int, default=3, help="GPU fit shards / simulation workers")
    p.add_argument("--shard", default="0/1", help="pools: I/N runs every N-th job from I")
    a = p.parse_args()
    stage(a.stage, a)
