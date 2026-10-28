"""Three-level screen: run_s3.py JOB[;JOB...] with JOB = K:groups:subgroups:inner:leaves:days:trial
-> data/fits/explore-structure/S3-K..-G..-S..-J..-L../days-d/trial-t."""
import sys
from pathlib import Path
from tpm_for_investment_planning.case_a.hierarchical import fit_run_three
from tpm_for_investment_planning.case_a.model import TRAINING

policy = dict(TRAINING, microbatch=1024)  # the leaf level multiplies memory by leaves x sub-groups
for job in sys.argv[1].split(";"):
    k, g, s, j, l, days, trial = map(int, job.split(":"))
    out = Path(f"data/fits/explore-structure/S3-K{k}-G{g}-S{s}-J{j}-L{l}/days-{days}/trial-{trial}")
    if (out / "fit.json").exists():
        continue
    meta = fit_run_three("data/studies/train-s13-10k", "data/studies/val-s2001", days, out, trial, k, g, s, j, l, policy)
    print("done", job, round(meta["fit_seconds"]), meta["selected"], flush=True)
