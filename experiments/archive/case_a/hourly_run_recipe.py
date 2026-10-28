"""Training-recipe sweep: run_recipe.py SHARD SHARDS -> this shard's share of
{6h, 4h, hourly} x K {64, 128, 256} x lr {3e-3, 1e-3, 3e-4} x floor scale {1, 3, 10} x {500, 2000} days x trials 0-2,
in data/fits/explore-recipe/<res>-K<k>-lr<lr>-f<f>/days-d/trial-t."""
import itertools, sys
from pathlib import Path
from tpm_for_investment_planning.case_a.model import TRAINING, fit_run

shard, shards = map(int, sys.argv[1:3])
jobs = list(itertools.product((500, 2000), ("6h", "4h", "hourly"), (64, 128, 256), (3e-3, 1e-3, 3e-4), (1, 3, 10), range(3)))
for days, res, k, lr, floor, trial in jobs[shard::shards]:
    out = Path(f"data/fits/explore-recipe/{res}-K{k}-lr{lr:g}-f{floor}/days-{days}/trial-{trial}")
    if not (out / "fit.json").exists():
        fit_run("data/studies/train-s13-10k", "data/studies/val-s2001", days, out, trial, k, res,
                policy=dict(TRAINING, learning_rate=lr), floor_scale=floor)
        print("done", out, flush=True)
