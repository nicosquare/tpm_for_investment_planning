"""Case A (solar-storage) canonical campaign, stage by stage (run from the repo root; outputs under data/):

  pools      training pool (10,000 days, seed 13) and validation pool (1,000 days, seed 2001), every design
  truth      reference: 20,000 days (seed 1001) + 80,000 for the 13 designs deciding the eps 0.01 / 0.10 optima
             (seeds 1002, 1003) + 80,000 for the 39 designs deciding the optima at the NREL ATB 2024 prices (24 Nov,
             seeds 1004-1009, disjoint grids), pooled into data/studies/reference_summary.csv
  fits       TPM C = 128, 6-hour blocks, K in 50-2,000 days x trials 0-29, one GPU per worker (case-a sweep)
  milps      exact-risk TPM MILPs with group cuts at eps 0.01 / 0.05 / 0.10 (case-a milp-batch --cuts)
  saa        SAA MILPs on the same days: 30 trials up to 1,000 days, 5 at 2,000; 1 h, 9 threads; --shard I/N
  csaa       conservative SAA (conservative_saa.py; K 50-1,000, trials 0-9): solves (--shard I/N, reusing the SAA counts),
             then `csaa-select` -> OUT/conservative_saa.csv
  evaluate   every decision against the reference -> OUT/evaluation.csv
  copy-saa   reuse the SAA results of another campaign on the same days (--saa-from), e.g. for a sensitivity run

Defaults are the canonical campaign (data/fits/sweep-6h-k128-pool10k). Sensitivity: C = 512, --components 512 --out
data/fits/sweep-6h-c512-pool10k (fits, milps, copy-saa, evaluate).

  uv run --all-groups python experiments/case_a/pipeline.py STAGE [--cores 70-79] [--workers 3] [--shard 0/2]
"""
import argparse

from tpm_for_investment_planning.resources import cores, run, uv

TRAIN, VAL = "data/studies/train-s13-10k", "data/studies/val-s2001"
DAYS, TRIALS = "50,100,200,500,1000,2000", ",".join(map(str, range(30)))


def stage(name, a):
    if name == "pools":
        run(uv("case-a", "study", "10000", TRAIN, "--seed", "13"), cores_spec=a.cores, log=f"{TRAIN}.log")
        run(uv("case-a", "study", "1000", VAL, "--seed", "2001"), cores_spec=a.cores, log=f"{VAL}.log")
    elif name == "truth":
        run(uv("case-a", "study", "20000", "data/studies/reference", "--seed", "1001"), cores_spec=a.cores, log="data/studies/reference.log")
        run(uv("case-a", "study", "80000", "data/studies/reference-ext-1002", "--seed", "1002", "--batteries", "20,22",
               "--panels", "65,70,75,80,85"), cores_spec=a.cores, log="data/studies/reference-ext-1002.log")
        run(uv("case-a", "study", "80000", "data/studies/reference-ext-1003", "--seed", "1003", "--batteries", "10",
               "--panels", "65,70,75"), cores_spec=a.cores, log="data/studies/reference-ext-1003.log")
        # GEP repricing (24 Nov): the plans that decide the new optima, as six grids that share no design
        for seed, b, p in ((1004, "10,12,14,16", "45,50,55,60"), (1005, "12,14", "65,70,75"), (1006, "14", "40"),
                           (1007, "18", "45,85,90"), (1008, "24,26,28", "50,55,60,65"), (1009, "22", "60")):
            run(uv("case-a", "study", "80000", f"data/studies/reference-ext-{seed}", "--seed", str(seed), "--batteries", b,
                   "--panels", p), cores_spec=a.cores, log=f"data/studies/reference-ext-{seed}.log")
        run(uv("case-a", "reference", "data/studies/reference", *(f"data/studies/reference-ext-{s}" for s in range(1002, 1010)),
               "--output", "data/studies/reference_summary.csv"), cores_spec=a.cores, log="data/studies/reference_summary.log")
    elif name == "fits":
        run(uv("case-a", "sweep", TRAIN, VAL, a.out, "--days", DAYS, "--trials", TRIALS, "--components", str(a.components), "--uncertainty", "6h",
               "--max-gpus", str(a.workers), *(("--cores", a.cores_list) if a.cores else ())), log=f"{a.out}.log")
    elif name == "milps":
        run(uv("case-a", "milp-batch", a.out, "--workers", str(a.workers), "--threads", "3", "--cuts"), cores_spec=a.cores, log=f"{a.out}-milp.log")
    elif name == "saa":
        for days, trials in (("50,100,200,500,1000", TRIALS), ("2000", "0,1,2,3,4")):
            run(uv("case-a", "saa-batch", TRAIN, a.out, "--days", days, "--trials", trials, "--shard", a.shard), cores_spec=a.cores,
                log=f"{a.out}-saa-{a.shard.replace('/', 'of')}.log")
    elif name == "csaa":
        i, n = a.shard.split("/")
        run(uv("experiments/case_a/conservative_saa.py", "solve", i, n), cores_spec=a.cores, log=f"{a.out}-csaa-{i}.log")
    elif name == "csaa-select":
        run(uv("experiments/case_a/conservative_saa.py", "select"), cores_spec=a.cores, log=f"{a.out}-csaa-select.log")
    elif name == "copy-saa":
        import shutil
        from pathlib import Path
        for f in Path(a.saa_from).glob("days-*/trial-*/saa-eps*.json"):
            target = Path(a.out) / f.relative_to(a.saa_from)
            if target.parent.exists() and not target.exists():
                shutil.copy(f, target)
    elif name == "evaluate":
        run(uv("case-a", "evaluate", a.out, TRAIN), cores_spec=a.cores, log=f"{a.out}-evaluation.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("pools", "truth", "fits", "milps", "saa", "csaa", "csaa-select", "evaluate", "copy-saa"))
    p.add_argument("--out", default="data/fits/sweep-6h-k128-pool10k", help="campaign folder")
    p.add_argument("--components", type=int, default=128)
    p.add_argument("--saa-from", default="data/fits/sweep-6h-k128-pool10k", help="copy-saa: campaign whose SAA results to reuse")
    p.add_argument("--cores", help="cores to pin to, e.g. 70-79 (default: unpinned)")
    p.add_argument("--workers", type=int, default=3, help="parallel MILP workers / GPUs for the fits")
    p.add_argument("--shard", default="0/1", help="SAA, csaa: I/N runs every N-th job from I")
    a = p.parse_args()
    a.cores_list = ",".join(str(c) for c in cores(a.cores) or [])
    stage(a.stage, a)
