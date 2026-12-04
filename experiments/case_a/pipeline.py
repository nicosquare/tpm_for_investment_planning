"""GEP (solar-storage generation expansion), stage by stage (run from the repo root; outputs under data/):

  pools        training pool (10,000 days, seed 13) and validation pool (1,000 days, seed 2001), every plan
  truth        reference: 20,000 days (seed 1001), and 80,000 more for the plans nearest the limits (seeds 1002-1009,
               disjoint grids), pooled into data/studies/reference_summary.csv
  fits         TPM C = 128, 6-hour blocks, K in 10-1,000 days x trials 0-29, one GPU per worker (case-a sweep)
  (solve)      every TPM and SAA MILP under the protocol: experiments/solve/solve.py
  csaa-select  conservative SAA's plan per K, trial and eps (conservative_saa.py) -> OUT/conservative_saa.csv
  evaluate     every decision against the reference -> OUT/evaluation.csv

  uv run --all-groups python experiments/case_a/pipeline.py STAGE [--cores 70-79] [--workers 3]
"""
import argparse

from tpm_for_investment_planning.resources import cores, run, uv

TRAIN, VAL = "data/studies/train-s13-10k", "data/studies/val-s2001"
DAYS, TRIALS = "10,20,50,100,200,500,1000", ",".join(map(str, range(30)))


def stage(name, a):
    if name == "pools":
        run(uv("case-a", "study", "10000", TRAIN, "--seed", "13"), cores_spec=a.cores, log=f"{TRAIN}.log")
        run(uv("case-a", "study", "1000", VAL, "--seed", "2001"), cores_spec=a.cores, log=f"{VAL}.log")
    elif name == "truth":
        run(uv("case-a", "study", "20000", "data/studies/reference", "--seed", "1001"), cores_spec=a.cores, log="data/studies/reference.log")
        # 80,000 more scenarios for the plans that decide the optima, as grids that share no plan
        for seed, b, p in ((1002, "20,22", "65,70,75,80,85"), (1003, "10", "65,70,75"),
                           (1004, "10,12,14,16", "45,50,55,60"), (1005, "12,14", "65,70,75"), (1006, "14", "40"),
                           (1007, "18", "45,85,90"), (1008, "24,26,28", "50,55,60,65"), (1009, "22", "60")):
            run(uv("case-a", "study", "80000", f"data/studies/reference-ext-{seed}", "--seed", str(seed), "--batteries", b,
                   "--panels", p), cores_spec=a.cores, log=f"data/studies/reference-ext-{seed}.log")
        run(uv("case-a", "reference", "data/studies/reference", *(f"data/studies/reference-ext-{s}" for s in range(1002, 1010)),
               "--output", "data/studies/reference_summary.csv"), cores_spec=a.cores, log="data/studies/reference_summary.log")
    elif name == "fits":
        run(uv("case-a", "sweep", TRAIN, VAL, a.out, "--days", DAYS, "--trials", TRIALS, "--components", "128", "--uncertainty", "6h",
               "--max-gpus", str(a.workers), *(("--cores", a.cores_list) if a.cores else ())), log=f"{a.out}.log")
    elif name == "csaa-select":
        run(uv("experiments/case_a/conservative_saa.py", "select"), cores_spec=a.cores, log=f"{a.out}-csaa-select.log")
    elif name == "evaluate":
        run(uv("case-a", "evaluate", a.out, TRAIN), cores_spec=a.cores, log=f"{a.out}-evaluation.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("pools", "truth", "fits", "csaa-select", "evaluate"))
    p.add_argument("--out", default="data/fits/sweep-6h-k128-pool10k", help="campaign folder")
    p.add_argument("--cores", help="cores to pin to, e.g. 70-79 (default: unpinned)")
    p.add_argument("--workers", type=int, default=3, help="GPUs for the fits")
    a = p.parse_args()
    a.cores_list = ",".join(str(c) for c in cores(a.cores) or [])
    stage(a.stage, a)
