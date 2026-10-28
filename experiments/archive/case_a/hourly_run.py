"""Screen hourly-uncertainty TPM variants (Case A, 10,000-day pool). Usage: run.py JOB[;JOB...] with
JOB = name:K:weight:days:trial. Each fit goes to data/fits/explore-hourly/<name>/days-<d>/trial-<t>."""
import sys
from pathlib import Path
from tpm_for_investment_planning.case_a.model import fit_run

for job in sys.argv[1].split(";"):
    name, k, weight, days, trial = job.split(":")
    out = Path(f"data/fits/explore-hourly/{name}/days-{days}/trial-{trial}")
    if (out / "fit.json").exists():
        continue
    fit_run("data/studies/train-s13-10k", "data/studies/val-s2001", int(days), out, int(trial), int(k), "hourly", float(weight))
    print("done", job, flush=True)
