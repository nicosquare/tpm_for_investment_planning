"""Size-matched LearnSPN: run_s1b.py RES DAYS TRIAL [SLICES CLUSTERS SUBSAMPLE]; structure on SUBSAMPLE rows (default all),
slices stop at rows/SLICES (default 256, the fixed model's component count), CLUSTERS-way row clustering (default 4)."""
import sys
import os
from tpm_for_investment_planning.case_a.learned import fit_run
from tpm_for_investment_planning.case_a.model import TRAINING
res, days, trial = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
slices, clusters, subsample = (int(a) for a in (sys.argv[4:] + ["256", "4", "1000000000"][len(sys.argv[4:]):]))
# hourly refinement ran out of GPU memory at the default 65,536-row batch; UPDATES env extends training
policy = dict(TRAINING, batch_size=16384 if res == "hourly" else TRAINING["batch_size"], updates=int(os.environ.get("UPDATES", TRAINING["updates"])))
tag = "" if policy["updates"] == TRAINING["updates"] else f"-u{policy['updates']}"
out = f"data/fits/explore-structure/S1b-{res}-n{slices}-c{clusters}-s{min(subsample, 999999)}{tag}/days-{days}/trial-{trial}"
meta = fit_run("data/studies/train-s13-10k", "data/studies/val-s2001", days, out, trial, subsample=subsample,
               min_instances_fraction=1 / slices, threshold=0.1, n_clusters=clusters, uncertainty=res, policy=policy)
print("done", out, meta["parameters"], meta["structure"]["nodes"], round(meta["structure_seconds"]), meta["selected"], flush=True)
