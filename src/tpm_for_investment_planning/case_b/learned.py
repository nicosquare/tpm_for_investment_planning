"""Case B learned-structure TPM (RTS-24 study, 26 Oct): sp-tpm's LearnSPN structure (RDC splits of the columns, k-means
clustering of the rows) on a row subsample, then joint MLE on all training rows, keeping the checkpoint with the lowest
validation risk MAE; as case_a.learned, with Case B's rows [corridor counts, failure, uncertainty columns].

LearnSPN has no depth limit: depth follows min_instances_slice (slices below it become fully factorized leaves), so
fit_run records the depth and the caller picks min_instances_fraction to stay within the wanted depth.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tpm import TPMFeatureSpec
from tpm.fit import learn_spflow_structure
from tpm.refinement import refine_spn_step, spn_binary_conditional_logs, validate_refinement_spn

from ..case_a.model import TRAINING, cosine_learning_rate
from . import garver, model as mixture


def feature_schema(candidates, continuous: int) -> list[TPMFeatureSpec]:
    return [*(TPMFeatureSpec(c, "categorical", discrete_values=tuple(range(m + 1))) for c, m in candidates.items()),
            TPMFeatureSpec("y", "binary", discrete_values=(0, 1)),
            *(TPMFeatureSpec(f"u{i}", "continuous") for i in range(continuous))]


def learn_structure(rows, candidates, *, subsample=20000, min_instances_fraction=0.01, threshold=0.3, n_clusters=2, seed=0):
    """LearnSPN on up to SUBSAMPLE random rows (CPU); returns a float64 model and the learn_spn kwargs."""
    pick = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))[:subsample]
    sample = rows[pick].cpu().numpy().copy()
    constant = sample.std(0) == 0  # SPFlow's RDC fails on constant columns (see case_a.learned)
    sample[:, constant] += 1e-3 * np.random.default_rng(seed).standard_normal((len(sample), int(constant.sum())))
    first = len(candidates) + 1
    schema = feature_schema(candidates, rows.shape[1] - first)
    names = [spec.feature_name for spec in schema]
    typed = [{n: (int(round(v)) if j < first else float(v)) for j, (n, v) in enumerate(zip(names, r))} for r in sample]
    configuration = dict(min_instances_slice=max(2, int(min_instances_fraction * len(sample))), threshold=threshold,
                         n_clusters=n_clusters)
    torch.manual_seed(seed)
    learned = learn_spflow_structure(typed, feature_schema=schema, fit_configuration=configuration)
    return learned.model.double(), configuration


def structure_summary(model) -> dict:
    """Sum / product / leaf counts and depth (number of sum and product levels on the longest path)."""
    from spflow.modules.products import Product
    from spflow.modules.sums import Sum

    counts, depth = {}, 0

    def walk(module, level):
        nonlocal depth
        kind = type(module).__name__
        if isinstance(module, (Sum, Product)):
            counts[kind] = counts.get(kind, 0) + 1
            depth = max(depth, level + 1)
            for child in module.children():
                walk(child, level + 1)
        else:
            if "leaves" in type(module).__module__:
                counts["leaf"] = counts.get("leaf", 0) + 1
            for child in module.children():
                walk(child, level)

    walk(model, 0)
    return dict(nodes=counts, depth=depth)


def conditional_risk(model, candidates) -> np.ndarray:
    """P(failure | plan) for every plan, in garver.configurations(candidates) order."""
    parameter = next(model.parameters())
    plans = garver.configurations(candidates)
    panel = torch.zeros((len(plans), len(model.scope.query)), dtype=parameter.dtype, device=parameter.device)
    panel[:, :len(candidates)] = torch.tensor([[p[c] for c in candidates] for p in plans], dtype=parameter.dtype)
    with torch.no_grad():
        logs = spn_binary_conditional_logs(model, panel, conditioning_indices=tuple(range(len(candidates))),
                                           target_index=len(candidates))
    return logs[:, 1].exp().cpu().numpy()


def refine(model, rows, validation_risk, candidates, widths, *, policy=TRAINING, conditional_weight=0.0):
    """Joint MLE plus conditional_weight x NLL(failure | plan) (0: joint MLE only); keeps the lowest validation risk MAE checkpoint (earliest on ties)."""
    torch.manual_seed(policy["seed"])
    decisions, event = tuple(range(len(candidates))), len(candidates)
    floors = dict(enumerate(widths, start=event + 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=policy["learning_rate"], betas=policy["betas"], eps=policy["adam_epsilon"])
    generator = torch.Generator(device=rows.device).manual_seed(policy["seed"])
    history, best, best_state = [], None, None

    def validate(update, scores=None):
        nonlocal best, best_state
        model.eval()
        error = float(np.abs(conditional_risk(model, candidates) - validation_risk).mean())
        history.append(dict(update=update, validation_error=error, **(scores or {})))
        if best is None or error < best["validation_error"]:
            best = history[-1]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    validate(0)
    permutation, position = torch.randperm(len(rows), generator=generator, device=rows.device), 0
    for update in range(1, policy["updates"] + 1):
        if position >= len(rows):
            permutation, position = torch.randperm(len(rows), generator=generator, device=rows.device), 0
        batch = rows.index_select(0, permutation[position: position + policy["batch_size"]])
        position += policy["batch_size"]
        optimizer.param_groups[0]["lr"] = cosine_learning_rate(update, policy)
        scores = refine_spn_step(model, optimizer, batch, conditioning_indices=decisions, target_index=event,
                                 conditional_weight=conditional_weight, gaussian_floors=floors, gradient_clip_norm=policy["gradient_clip_norm"])
        if update % policy["validation_interval"] == 0 or update == policy["updates"]:
            validate(update, dict(joint_nll=scores["joint_nll"]))
    model.load_state_dict(best_state)
    return best, history


def fit_run(train_pool, val_pool, days: int, out, trial: int = 0, *, subsample=20000, min_instances_fraction=0.01,
            threshold=0.3, n_clusters=2, policy=TRAINING) -> dict:
    """RTS-24: structure on a subsample of the (K, trial) training rows, joint MLE on all of them; writes risk.csv and
    fit.json (plan columns, config_index, tpm_p, as rts24.fit_run)."""
    from . import rts24
    out, candidates = Path(out), rts24.CANDIDATES_DC
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = rts24.load_pool(train_pool)
    rows = mixture.rows_tensor(train, mixture.training_days(train, days, trial), candidates=candidates)
    validation = rts24.empirical_risk(rts24.load_pool(val_pool), candidates)
    started = time.perf_counter()
    model, configuration = learn_structure(rows, candidates, subsample=subsample, min_instances_fraction=min_instances_fraction,
                                           threshold=threshold, n_clusters=n_clusters, seed=trial)
    structure_seconds, structure = time.perf_counter() - started, structure_summary(model)
    model.to(device)
    admission = validate_refinement_spn(model, feature_count=rows.shape[1])
    initial = float(np.abs(conditional_risk(model, candidates) - validation).mean())
    started = time.perf_counter()
    best, history = refine(model, rows.to(device), validation, candidates, rts24.WIDTHS, policy=policy)
    refine_seconds = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    plans = garver.configurations(candidates)
    pd.DataFrame([{**p, "config_index": k, "tpm_p": r} for k, (p, r) in enumerate(zip(plans, conditional_risk(model, candidates)))]
                 ).to_csv(out / "risk.csv", index=False)
    torch.save(model, out / "model.pt")
    record = dict(instance="rts24", train_pool=str(train_pool), val_pool=str(val_pool), days=days, rows=len(rows), trial=trial,
                  device=device, subsample=min(subsample, len(rows)), learn_spn=configuration, structure=structure,
                  parameters=sum(p.numel() for p in model.parameters()), admission=admission,
                  structure_seconds=structure_seconds, refine_seconds=refine_seconds, structure_only_validation_error=initial,
                  policy=dict(policy), selected=best, history=history)
    (out / "fit.json").write_text(json.dumps(record, indent=1, default=str))
    return record
