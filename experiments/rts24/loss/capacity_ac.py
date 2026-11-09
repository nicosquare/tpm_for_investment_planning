"""RTS-24 AC capacity ablation (1 Nov, supervisor's request): model size against fitting error on the AC labels, for the
shallow mixture (C components), LearnSPN structures (case_b.learned) and random EiNets (2 Nov), all trained on joint NLL + W x NLL(failure | plan).
Same training days as the AC campaign (model.training_days on the 2,000 labelled days), checkpoint on the 100 AC
validation days. Every fit records its parameter count, the training NLL per row and the held-out NLL per row on the
first 200 AC reference days under all 864 plans (truth.py's nested order).

  run SHARD N      fits of JOBS[SHARD::N] (one process per GPU) -> ac/capacity/<model>/days-K/trial-T (risk.csv, fit.json)
  einet SHARD N    the EiNet fits (EINET_JOBS[SHARD::N]), same outputs
  milps SHARD N    TPM MILPs of the shallow fits at K = 1,000 (eps 0.05, 0.10): MILP size and solve time against C
                   (9 Nov rerun: checkpoint on the 2,000 AC validation days, MILPs without group cuts; the 2 Nov run is ac/capacity-val100)
  score            risk error against the AC reference, held-out NLL, decisions by enumerating the model's risk
                   (cheapest plan with model risk <= eps, as the exact-risk MILP) and verdicts -> ac/capacity/scores.csv
"""
import glob, importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tpm_for_investment_planning.case_a.model import TRAINING
from tpm_for_investment_planning.case_b import garver, learned, model, rts24

ROOT = Path("data/case_b/rts24-864")
OUT = ROOT / "ac/capacity"
SIZES, TRIALS, EPS = (200, 1000, 2000), range(3), (0.05, 0.10)
SHALLOW = (8, 16, 32, 64, 128, 256, 512)
# LearnSPN (min_instances_fraction of the 20,000-row subsample, n_clusters); sizes span the shallow range
LEARNSPN = {"f20-c2": (0.20, 2), "f10-c4": (0.10, 4), "f05-c8": (0.05, 8), "f05-c32": (0.05, 32), "f02-c16": (0.02, 16),
            "f01-c32": (0.01, 32)}
BATCH = {"f01-c32": 16384}  # the default 65,536-row batch ran out of GPU memory on the DC instance (learned.py)
JOBS = ([("shallow", c, k, t, 10.0) for c in SHALLOW for k in SIZES for t in TRIALS]
        + [("learnspn", n, k, t, 10.0) for n in LEARNSPN for k in SIZES for t in TRIALS]
        + [("learnspn", n, 1000, t, 0.0) for n in LEARNSPN for t in TRIALS])  # w = 0: the 26 Oct (DC) setting
JOBS = sorted(JOBS, key=lambda j: (j[2], j[0] == "learnspn"))  # small K first: early curves
# EiNet (2 Nov): random top-down Linsum structure of depth 3, lowered to a scalar SPN (sp-tpm.tensorized); widths give
# 276-7,584 parameters. Width 64 (27,456) dropped: refinement evaluates EiNets through SPFlow (no compiled evaluator) and
# fit time grows steeply (width 32: about 1.75 h per fit; 64: an estimated 6-7 h). A separate job list, so the running
# shards keep their partition of JOBS.
EINET = {"d3-w4": (3, 4), "d3-w16": (3, 16), "d3-w32": (3, 32)}
EINET_JOBS = [("einet", n, k, t, 10.0) for k in (200, 1000) for n in EINET for t in TRIALS]


def _campaign():
    spec = importlib.util.spec_from_file_location("ac_campaign", "experiments/rts24/ac/campaign.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def heldout_frame():
    """The first 200 days of the AC reference order under all 864 plans, in ac/campaign.frame's layout."""
    sys.path.insert(0, "experiments/rts24/ac")
    from truth import ORDER
    t = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "ac/truth/shard-*.csv"))).drop_duplicates(["position", "config_index"])
    t = t[t.position.isin(set(ORDER[:200]))]
    assert t.groupby("position").size().eq(864).all() and t.position.nunique() == 200
    u = pd.concat(rts24.day_summaries(0, c) for c in sorted(set(t.position // 500)))
    t["date"] = pd.to_datetime(t.date)
    t["day"] = list(zip(t.seed, t.date))
    t["failure"] = ((t.ac_ratio > 0.01) | (t.unresolved_hours > 0)).astype(float)
    plans = pd.DataFrame(garver.configurations(rts24.CANDIDATES))
    return pd.concat([t.reset_index(drop=True), plans.loc[t.config_index].reset_index(drop=True),
                      u.loc[t.date].reset_index(drop=True)], axis=1)


def einet(rows, depth, width, seed):
    """Random EiNet over [plan levels, failure, uncertainty]; each Gaussian leaf starts at its variable's mean (plus half a
    standard deviation of noise) and standard deviation, since SPFlow's default (0, 1) is far off the demand blocks' scale."""
    from spflow.modules.leaves import Bernoulli, Categorical, Normal
    from spflow.zoo.einet import Einet
    from tpm.tensorized import lower_linsum_einet
    C, first = rts24.CANDIDATES, len(rts24.CANDIDATES) + 1
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(seed)
        leaves = [Categorical([i], out_channels=width, num_repetitions=1, K=m + 1) for i, m in enumerate(C.values())]
        leaves += [Bernoulli([len(C)], out_channels=width, num_repetitions=1),
                   Normal(list(range(first, rows.shape[1])), out_channels=width, num_repetitions=1)]
        m = lower_linsum_einet(Einet(leaves, num_classes=1, num_sums=width, num_leaves=width, depth=depth, num_repetitions=1,
                                     layer_type="linsum", structure="top-down").double())
    finally:
        torch.set_default_dtype(default)
    u = rows[:, first:].double()
    with torch.no_grad():
        for leaf in m.modules():
            if type(leaf).__name__ == "Normal":
                q = [i - first for i in leaf.scope.query]
                shape = (len(q),) + (1,) * (leaf.loc.dim() - 1)
                mu, sd = u[:, q].mean(0).reshape(shape), u[:, q].std(0).reshape(shape)
                leaf.loc.copy_(mu + 0.5 * sd * torch.randn_like(leaf.loc))
                leaf.scale = sd.expand_as(leaf.loc).clone()
    return m


def nll(m, rows, family):
    """Mean negative log-likelihood per row (plan, failure, uncertainty)."""
    from tpm.refinement import _log_likelihood
    m.eval()
    with torch.no_grad():
        values = [(m.log_prob(p) if family == "shallow" else _log_likelihood(m, p, "auto")).double().sum().item()
                  for p in rows.split(16384)]
    return -sum(values) / len(rows)


def fit_one(job, train, validation, test):
    family, size, k, t, w = job
    name = f"{family}-{size}" + ("" if w else "-w0")
    out = OUT / name / f"days-{k}" / f"trial-{t}"
    if (out / "fit.json").exists():
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = model.rows_tensor(train, model.training_days(train, k, t), candidates=rts24.CANDIDATES)
    started = time.perf_counter()
    extra = {}
    if family == "shallow":
        m, best, history = model.fit(rows.to(device), validation, components=size, uncertainty="6h", candidates=rts24.CANDIDATES,
                                     widths=rts24.WIDTHS, conditional_weight=w)
        risk = model.conditional_risk(m, None, rts24.CANDIDATES)
    elif family == "einet":
        m = einet(rows, *EINET[size], seed=t)
        extra = dict(structure=dict(depth=EINET[size][0], width=EINET[size][1]), structure_seconds=time.perf_counter() - started)
        m.to(device)
        best, history = learned.refine(m, rows.to(device), validation, rts24.CANDIDATES, rts24.WIDTHS, conditional_weight=w)
        risk = learned.conditional_risk(m, rts24.CANDIDATES)
    else:
        fraction, clusters = LEARNSPN[size]
        m, configuration = learned.learn_structure(rows, rts24.CANDIDATES, min_instances_fraction=fraction,
                                                   n_clusters=clusters, seed=t)
        extra = dict(learn_spn=configuration, structure=learned.structure_summary(m),
                     structure_seconds=time.perf_counter() - started)
        m.to(device)
        policy = dict(TRAINING, batch_size=BATCH.get(size, TRAINING["batch_size"]))
        best, history = learned.refine(m, rows.to(device), validation, rts24.CANDIDATES, rts24.WIDTHS, policy=policy,
                                       conditional_weight=w)
        risk = learned.conditional_risk(m, rts24.CANDIDATES)
    seconds = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(config_index=range(len(risk)), tpm_p=risk)).to_csv(out / "risk.csv", index=False)
    if family == "shallow":
        torch.save(m.state_dict(), out / "model.pt")
    if family == "shallow":  # what milp.load_fit needs
        extra.update(instance="rts24", components=size, uncertainty="6h", widths=list(rts24.WIDTHS), features="base")
    record = dict(family=family, size=size, days=k, trial=t, conditional_weight=w, rows=len(rows),
                  parameters=sum(p.numel() for p in m.parameters()), fit_seconds=seconds, selected=best,
                  train_nll=nll(m, rows.to(device), family), heldout_nll=nll(m, test.to(device), family),
                  device=device, **extra, history=history)
    (out / "fit.json").write_text(json.dumps(record, indent=1, default=str))
    print(out, record["parameters"], round(seconds), round(record["heldout_nll"], 3), flush=True)


def run(shard, shards, jobs=None):
    import os
    if os.environ.get("GPU_FRACTION"):  # cap this process on a GPU shared with another shard
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_FRACTION"]))
    campaign = _campaign()
    train = campaign.frame("train")
    validation = rts24.empirical_risk(campaign.frame("val"))
    test = model.rows_tensor(heldout_frame(), candidates=rts24.CANDIDATES)
    for job in (jobs or JOBS)[shard::shards]:
        try:
            fit_one(job, train, validation, test)
        except torch.cuda.OutOfMemoryError:  # shared GPU: skip, a later run of the same shard redoes it (resumable)
            print("OOM, skipped", job, flush=True)
            torch.cuda.empty_cache()


def milps(shard, shards):
    """Shallow fits only (the MILP encodes the mixture); model.pt + risk.csv as the campaign's fit folders."""
    from tpm_for_investment_planning.case_b.milp import solve
    folders = sorted(glob.glob(str(OUT / "shallow-*/days-1000/trial-*/fit.json")))
    for f in folders[shard::shards]:
        folder = Path(f).parent
        for eps in EPS:
            path = folder / f"milp-eps{eps:g}.json"
            if not path.exists():
                r = solve(folder, eps, threads=8, time_limit=3600.0, cuts=False, numeric_focus=3)  # global protocol
                path.write_text(json.dumps(r, indent=1))
                print(path, r["status"], round(r["solve_seconds"], 1), flush=True)


def score():
    from tpm_for_investment_planning.case_a.evaluate import wilson
    plans = garver.configurations(rts24.CANDIDATES)
    t = pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "ac/truth/shard-*.csv"))).drop_duplicates(["position", "config_index"])
    t["failure"] = (t.ac_ratio > 0.01) | (t.unresolved_hours > 0)
    per = t.groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(plans)))
    n, p = per["size"].to_numpy(), (per["sum"] / per["size"]).to_numpy()
    lohi = np.array([wilson(int(a), int(b)) for a, b in zip(per["sum"], n)])
    cost = np.array([rts24.transition().cost(x) for x in plans])
    deep = n >= 1000
    rows = []
    for f in sorted(glob.glob(str(OUT / "*/days-*/trial-*/fit.json"))):
        meta = json.loads(Path(f).read_text())
        q = pd.read_csv(Path(f).parent / "risk.csv").sort_values("config_index").tpm_p.to_numpy()
        row = {k: meta[k] for k in ("family", "size", "days", "trial", "conditional_weight", "parameters", "train_nll",
                                    "heldout_nll", "fit_seconds")}
        row.update(depth=(meta.get("structure") or {}).get("depth", 2),
                   # squared error minus the reference's own binomial variance: unbiased for the model's squared error
                   rmse=float(np.sqrt(max(np.mean((q - p) ** 2 - p * (1 - p) / n), 0.0))),
                   mae_1000=float(np.abs(q - p)[deep].mean()), spread=float(q.std()))
        for eps in EPS:
            ok = np.flatnonzero(q <= eps)
            i = ok[np.lexsort((q[ok], cost[ok]))[0]] if len(ok) else None
            row[f"verdict{eps:g}"] = "no plan" if i is None else ("unsafe" if lohi[i, 0] > eps else ("indistinguishable" if lohi[i, 1] > eps else "safe"))
        for eps in EPS:
            m = Path(f).parent / f"milp-eps{eps:g}.json"
            if m.exists():
                r = json.loads(m.read_text())
                row[f"milp_seconds{eps:g}"] = r.get("solve_seconds")
                row.update({f"milp_{k}": v for k, v in (r.get("size") or {}).items()})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "scores.csv", index=False)
    print(out.groupby(["family", "size", "conditional_weight", "days"])[["parameters", "train_nll", "heldout_nll", "rmse", "mae_1000"]]
          .median().round(4).to_string(), flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    {"run": lambda: run(int(sys.argv[2]), int(sys.argv[3])), "einet": lambda: run(int(sys.argv[2]), int(sys.argv[3]), EINET_JOBS),
     "milps": lambda: milps(int(sys.argv[2]), int(sys.argv[3])),
     "score": score}[stage]()
