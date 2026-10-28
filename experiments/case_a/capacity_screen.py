"""Case A capacity and selection screen (6-hour TPM; design choice of C = 128, and the C = 512 sensitivity of
notebooks/case_a_results.ipynb): capacity_screen.py JOB[;JOB...] with JOB = C:selection:days:trial
-> data/fits/explore-capacity/C<C>-<selection>/days-d/trial-t. The screen ran C 128 / 256 / 512 / 1,024 with "mae"
at 2,000 days (trials 0-2) and 10,000 days (trial 0), and "log" / "boundary" selection at C = 128 (500 and
2,000 days, trials 0-2).
The C = 512 campaign itself is pipeline.py with --components 512 --out data/fits/sweep-6h-c512-pool10k."""
import sys
from pathlib import Path
from tpm_for_investment_planning.case_a.model import fit_run

for job in sys.argv[1].split(";"):
    c, selection, days, trial = job.split(":")
    out = Path(f"data/fits/explore-capacity/C{c}-{selection}/days-{days}/trial-{trial}")
    if not (out / "fit.json").exists():
        fit_run("data/studies/train-s13-10k", "data/studies/val-s2001", int(days), out, int(trial), int(c), "6h", selection=selection)
        print("done", job, flush=True)
