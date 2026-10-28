"""Component pruning test (21 Oct 2026): for the capacity screen's C = 512 / 1,024 fits, how many components survive if
each query may lose at most a share delta of its mass at every design, and the resulting largest relative risk change.
Writes data/experiments/pruning/pruning.csv. Run from a checkout of main: uv run python data/experiments/pruning/prune.py"""
import glob
import numpy as np, pandas as pd, torch
from scipy.special import logsumexp
from tpm import categorical_mixture_parameters
from tpm_for_investment_planning.case_a.milp import load_fit

rows = []
for c in (512, 1024):
    for f in sorted(glob.glob(f"data/fits/explore-capacity/C{c}-mae/days-*/trial-*/fit.json")):
        model, *_ = load_fit(f.rsplit("/", 1)[0])
        with torch.no_grad():
            p = categorical_mixture_parameters(model)
            logw = torch.log_softmax(p["mixture_logits"], 0).numpy()
            tb, ts, ty = (torch.log_softmax(l, 1).numpy() for l in p["category_logits"])
        den = logw[:, None, None] + tb[:, :, None] + ts[:, None, :]  # C x batteries x panels: log share in P(design)
        num = den + ty[:, 1][:, None, None]                           # log share in P(design, failure)
        rden, rnum = np.exp(den - logsumexp(den, 0)), np.exp(num - logsumexp(num, 0))
        risk = np.exp(logsumexp(num, 0) - logsumexp(den, 0))
        order = np.argsort(np.maximum(rden.max((1, 2)), rnum.max((1, 2))))
        for delta in (0.001, 0.01, 0.05):
            dd, dn, keep = np.zeros(rden.shape[1:]), np.zeros(rnum.shape[1:]), np.ones(c, bool)
            for k in order:
                if (dd + rden[k]).max() > delta or (dn + rnum[k]).max() > delta:
                    break
                dd += rden[k]; dn += rnum[k]; keep[k] = False
            pruned = np.exp(logsumexp(num[keep], 0) - logsumexp(den[keep], 0))
            rows.append(dict(C=c, fit=f.split("mae/")[1].rsplit("/", 1)[0], delta=delta, kept=int(keep.sum()),
                             max_relative_risk_change=float(np.abs(pruned / risk - 1).max())))
pd.DataFrame(rows).to_csv("data/experiments/pruning/pruning.csv", index=False)
print(pd.DataFrame(rows).groupby(["C", "delta"]).kept.agg(["min", "max"]))
