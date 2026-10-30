"""Case B at scale (IEEE RTS-24, DC) canonical campaign, stage by stage (run from the repo root; outputs under
data/case_b/rts24-864/). The instance (transition scenario, candidate list) is case_b.rts24; its construction is in
scenario/ (scenario) and ac/backward_ac.py (the 864-plan candidate list, 29 Oct). The DC-pre-screened campaign
(1,536 plans, rts24.CANDIDATES_DC, data/case_b/rts24/) ran this pipeline at commit 7d06c2b.

  pools      full-coverage pools, every one of the 864 plans on every day: train-s10 (2,000 days, load draw 10),
             val-s20 (2,000 days, load draw 20), truth-s0 (all 6,938 days, load draw 0); --shard I/N, --workers per shard
  truth      per-plan truth with Wilson intervals -> data/case_b/rts24-864/truth_summary.csv
  fits       TPM C = 128, 6-hour blocks, loss joint NLL + w x NLL(failure | plan) (--w, canonical 10; 0 = joint MLE),
             K 10-1,000 x trials 0-29; --workers GPU shards -> campaign-w<w>/ (w = 0: campaign/)
  milps      exact-risk TPM MILPs with group cuts and the tie-break at eps 0.01 / 0.05 / 0.10; --shard I/N
  saa        plain and conservative SAA on the same days (always in campaign/); --shard I/N
  score      every decision against the truth -> campaign-w<w>/scores.csv (with the SAA of campaign/)
  ac-fits, ac-milps, ac-score   the AC campaign (ac/campaign.py) on the AC labels and truth (ac/labels.py, ac/truth.py)

  uv run --all-groups python experiments/rts24/pipeline.py STAGE [--w 10] [--cores 60-69] [--workers 3] [--shard 0/2]
Studies: scenario/ (scenario calibration and candidate pre-screen), loss/ (why the weighted loss: capacity, LearnSPN,
loss weight, joint NLL); see experiments/README.md.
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
    elif name in ("milps", "saa"):
        run(uv(f"{HERE}/campaign.py", name, i, n), cores_spec=a.cores, log=f"{ROOT}/campaign-w{a.w:g}-{name}-{i}.log")
    elif name == "ac-fits":
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(lambda k: fit_shard(k, a, "ac/campaign.py", f"{ROOT}/ac/campaign-fits-{k}.log"), range(a.workers)))
    elif name == "ac-milps":
        run(uv(f"{HERE}/ac/campaign.py", "milps", i, n), cores_spec=a.cores, log=f"{ROOT}/ac/campaign-milps-{i}.log")
    elif name == "ac-score":
        run(uv(f"{HERE}/ac/campaign.py", "score"), cores_spec=a.cores, log=f"{ROOT}/ac/score.log")
    elif name == "score":
        run(uv(f"{HERE}/campaign.py", "score"), cores_spec=a.cores, log=f"{ROOT}/campaign-w{a.w:g}-score.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("pools", "truth", "fits", "milps", "saa", "score", "ac-fits", "ac-milps", "ac-score"))
    p.add_argument("--w", type=float, default=10.0, help="weight of the failure term in the TPM loss (0: joint MLE)")
    p.add_argument("--cores", help="cores to pin to, e.g. 60-69 (default: unpinned)")
    p.add_argument("--workers", type=int, default=3, help="GPU fit shards / simulation workers")
    p.add_argument("--shard", default="0/1", help="pools, milps, saa: I/N runs every N-th job from I")
    a = p.parse_args()
    stage(a.stage, a)
