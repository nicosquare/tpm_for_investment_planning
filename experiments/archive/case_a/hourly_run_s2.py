"""S2 smoke/screen: run.py JOB[;JOB...] with JOB = K:groups:inner:days:trial -> data/fits/explore-structure/S2-K..-G..-J../days-d/trial-t."""
import sys
from pathlib import Path
from tpm_for_investment_planning.case_a.hierarchical import fit_run
from tpm_for_investment_planning.case_a.model import TRAINING

policy = dict(TRAINING, microbatch=4096)  # 16384 ran out of memory at K 256 or J 8 on shared GPUs
for job in sys.argv[1].split(";"):
    k, g, j, days, trial = map(int, job.split(":"))
    out = Path(f"data/fits/explore-structure/S2-K{k}-G{g}-J{j}/days-{days}/trial-{trial}")
    if (out / "fit.json").exists():
        continue
    meta = fit_run("data/studies/train-s13-10k", "data/studies/val-s2001", days, out, trial, k, g, j, policy)
    print("done", job, round(meta["fit_seconds"]), meta["selected"], flush=True)
