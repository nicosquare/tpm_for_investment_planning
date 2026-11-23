"""Case B under AC (Garver G1-AC), stage by stage (run from the repo root; outputs under data/case_b/ac/):

  labels     AC labels of all 96 plans on the first 1,000 training days and 100 validation days (labels.py; --shard I/N)
  fits       TPM-AC: trial 0 at K 10-1,000, trials 1-30 at K 10-500 (draws from the 1,000 labelled days), C = 128,
             6-hour blocks, checkpoint on the AC validation days (campaign.py fit); --workers GPU shards
  link       decision folders data/case_b/ac/protocol/{ac,dc}/days-K/trial-T (K 10-1,000) linking the TPM-AC fits and
             the DC campaign's fits (experiments/garver), so both are solved and scored on the same eps grid
  milps      exact-risk TPM MILPs with group cuts and the tie-break at eps 0.01-0.10 (0.09 added 6 Nov), in those folders
  truth      AC truth per plan on the nested reference days of truth_days.csv (truth.py; --shard I/N)
  score      every TPM-AC, TPM-DC and SAA-DC decision under the AC truth -> data/case_b/ac/eps_sweep_scores.csv

  uv run --all-groups python experiments/garver_ac/pipeline.py STAGE [--cores 20-29] [--workers 3] [--shard 0/3]
Design choice: calibration.py (switched capacitor size of the AC model).
"""
import argparse, glob, json, multiprocessing, os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from tpm_for_investment_planning.resources import cores, run, uv, wait_for_gpu

AC = Path("data/case_b/ac")
EPS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)
JOBS = [(k, t) for t in range(30) for k in (10, 20, 50, 100, 200, 500, 1000)]  # global protocol: 30 trials, K 10-1,000
HERE = "experiments/garver_ac"


def fit_shard(i, a):
    pinned = cores(a.cores)
    share = ",".join(map(str, pinned[i::a.workers])) if pinned else None
    for k, t in JOBS[i::a.workers]:
        if not (AC / f"protocol-fits/days-{k}/trial-{t}/fit.json").exists():
            run(uv(f"{HERE}/campaign.py", "fit", str(k), str(t)), cores_spec=share, gpu=wait_for_gpu(allow_cpu=True), log=AC / f"full_campaign-fit-{i}.log")


def milp(folder, eps):
    from tpm_for_investment_planning.case_b.milp import solve
    r = solve(folder, eps, threads=8, time_limit=3600.0, cuts=False, numeric_focus=3)  # global protocol (8 Nov)
    (Path(folder) / f"milp-eps{eps:g}.json").write_text(json.dumps(r, indent=1))
    return f"{folder} eps={eps:g} status={r['status']} {r['solve_seconds']:.1f}s"


def stage(name, a):
    if name == "labels":
        i, n = a.shard.split("/")
        run(uv(f"{HERE}/labels.py", i, n), cores_spec=a.cores, log=AC / f"label_full-{i}.log")
    elif name == "fits":
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(lambda i: fit_shard(i, a), range(a.workers)))
    elif name == "link":
        for tag, source, trials in (("ac", AC / "protocol-fits", range(30)), ("dc", Path("data/case_b/campaign"), range(30))):
            for k in (10, 20, 50, 100, 200, 500, 1000):
                for t in trials:
                    fit = source / f"days-{k}/trial-{t}"
                    target = AC / f"protocol/{tag}/days-{k}/trial-{t}"  # decision folders (MILPs: experiments/retime)
                    target.mkdir(parents=True, exist_ok=True)
                    for f in ("fit.json", "model.pt", "risk.csv"):
                        if (fit / f).exists() and not (target / f).exists():
                            (target / f).symlink_to((fit / f).resolve())
    elif name == "milps":
        if a.cores:
            os.sched_setaffinity(0, cores(a.cores))
        tasks = [(str(Path(f).parent), e) for f in sorted(glob.glob(str(AC / "protocol/*/days-*/trial-*/fit.json")))
                 for e in EPS if not (Path(f).parent / f"milp-eps{e:g}.json").exists()]
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for done in as_completed([pool.submit(milp, *t) for t in tasks]):
                print(done.result(), flush=True)
    elif name == "truth":
        i, n = a.shard.split("/")
        run(uv(f"{HERE}/truth.py", i, n), cores_spec=a.cores, log=AC / f"truth-{i}.log")
    elif name == "score":
        run(uv(f"{HERE}/score.py"), cores_spec=a.cores, log=AC / "score.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("labels", "fits", "link", "milps", "truth", "score"))
    p.add_argument("--cores", help="cores to pin to, e.g. 20-29 (default: unpinned)")
    p.add_argument("--workers", type=int, default=3, help="GPU fit shards / parallel MILPs")
    p.add_argument("--shard", default="0/1", help="labels and truth: I/N runs every N-th job from I")
    a = p.parse_args()
    stage(a.stage, a)
