"""S1 run: LearnSPN (shallow settings) + joint-MLE refinement. Usage: run_s1.py NAME FRACTION THRESHOLD DAYS TRIAL."""
import sys
from tpm_for_investment_planning.case_a.learned import fit_run
name, fraction, threshold, days, trial = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
out = f"data/fits/explore-structure/S1-{name}/days-{days}/trial-{trial}"
meta = fit_run("data/studies/train-s13-10k", "data/studies/val-s2001", days, out, trial,
               min_instances_fraction=fraction, threshold=threshold)
print("done", name, {k: meta.get(k) for k in ("selected",)}, flush=True)
