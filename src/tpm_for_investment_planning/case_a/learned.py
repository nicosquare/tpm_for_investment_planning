"""Case A learned-structure TPM (study S1): sp-tpm LearnSPN structure, refined by pure joint MLE.

Structure: sp-tpm's learn_spflow_structure (RDC partitioning, k-means clustering) on a row subsample,
kept shallow by a large min_instances_slice (slices below it become fully factorized leaves).
Parameters: Adam with model.TRAINING's cosine schedule on the full training rows, joint NLL only
(refine_spn_step with conditional_weight=0); the checkpoint with the lowest validation risk MAE is kept.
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

from .model import (
    BATTERY, EVENT, SOLAR, TRAINING, _floors, cosine_learning_rate, empirical_risk, load_rows, training_days,
)

DECISIONS = (BATTERY, SOLAR)


def feature_schema(shape: tuple[int, int], continuous: int) -> list[TPMFeatureSpec]:
    """[battery, solar] categorical, y binary, then `continuous` Gaussian columns (identity coordinates)."""
    return [
        TPMFeatureSpec("battery", "categorical", discrete_values=tuple(range(shape[0]))),
        TPMFeatureSpec("solar", "categorical", discrete_values=tuple(range(shape[1]))),
        TPMFeatureSpec("y", "binary", discrete_values=(0, 1)),
        *(TPMFeatureSpec(f"u{i}", "continuous") for i in range(continuous)),
    ]


def learn_structure(rows, shape, *, subsample=20000, min_instances_fraction=0.1, threshold=0.3, n_clusters=2, seed=0):
    """LearnSPN on up to `subsample` random rows (CPU); returns a float64 model and the learn_spn kwargs."""
    pick = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))[:subsample]
    sample = rows[pick].cpu().numpy().copy()
    # Night-hour GHI is constant 0; SPFlow's RDC crashes on constant columns and sp-tpm's fallback then splits
    # every column apart (y independent of the design). Tiny jitter on the structure sample only avoids that.
    constant = sample.std(0) == 0
    sample[:, constant] += 1e-3 * np.random.default_rng(seed).standard_normal((len(sample), int(constant.sum())))
    schema = feature_schema(shape, rows.shape[1] - 3)
    names = [spec.feature_name for spec in schema]
    typed = [{n: (int(v) if j < 3 else float(v)) for j, (n, v) in enumerate(zip(names, r))} for r in sample]
    configuration = dict(min_instances_slice=max(2, int(min_instances_fraction * len(sample))),
                         threshold=threshold, n_clusters=n_clusters)
    torch.manual_seed(seed)
    learned = learn_spflow_structure(typed, feature_schema=schema, fit_configuration=configuration)
    return learned.model.double(), configuration


def structure_summary(model) -> dict:
    """Node counts and max depth by type (depth = sum/product ancestors), and whether y depends on the decisions.

    Leaves factorize over their scope, so y depends on a decision only through a sum whose scope holds both.
    """
    from spflow.modules.leaves import Bernoulli, Categorical, Normal
    from spflow.modules.products import Product
    from spflow.modules.sums import Sum

    def nodes(module):  # nearest sum/product/leaf descendants, looking through Cat and ModuleList
        found = []
        for child in module.children():
            found += [child] if isinstance(child, (Sum, Product, Normal, Bernoulli, Categorical)) else nodes(child)
        return found

    counts, depths, joined = {}, {}, False

    def walk(module, depth):
        nonlocal joined
        kind = "Categorical" if "Categorical" in type(module).__name__ else type(module).__name__
        counts[kind] = counts.get(kind, 0) + 1
        depths[kind] = max(depths.get(kind, 0), depth)
        scope = {int(i) for i in module.scope.query}
        joined |= type(module) is Sum and EVENT in scope and bool(scope & set(DECISIONS))
        if type(module) in (Sum, Product):
            for child in nodes(module):
                walk(child, depth + 1)

    walk(model, 0)
    root = [model] if type(model) is not Product else nodes(model)
    y_factor = next(sorted(int(i) for i in m.scope.query) for m in root if EVENT in m.scope.query)
    return dict(nodes=counts, depth_by_type=depths, max_depth=max(depths.values()),
                y_depends_on_decisions=joined, root_factor_with_y=y_factor)


def conditional_risk(model, shape) -> np.ndarray:
    """P(y=1 | battery, solar) for every design, marginalizing all uncertainty columns."""
    parameter = next(model.parameters())
    b, s = np.meshgrid(range(shape[0]), range(shape[1]), indexing="ij")
    feature_count = len(model.scope.query)
    panel = torch.zeros((b.size, feature_count), dtype=parameter.dtype, device=parameter.device)
    panel[:, BATTERY] = torch.tensor(b.ravel(), dtype=parameter.dtype)
    panel[:, SOLAR] = torch.tensor(s.ravel(), dtype=parameter.dtype)
    with torch.no_grad():
        logs = spn_binary_conditional_logs(model, panel, conditioning_indices=DECISIONS, target_index=EVENT)
    return logs[:, 1].exp().cpu().numpy().reshape(shape)


def refine(model, rows, validation_risk, shape, floors, *, policy=TRAINING):
    """Pure joint MLE (conditional_weight=0); keeps the lowest validation risk MAE checkpoint (earliest on ties)."""
    torch.manual_seed(policy["seed"])
    floors = dict(enumerate(floors, start=3))  # Gaussian width floor per uncertainty column
    optimizer = torch.optim.Adam(model.parameters(), lr=policy["learning_rate"], betas=policy["betas"],
                                 eps=policy["adam_epsilon"])
    generator = torch.Generator(device=rows.device).manual_seed(policy["seed"])
    history, best, best_state = [], None, None

    def validate(update, scores=None):
        nonlocal best, best_state
        model.eval()
        mae = float(np.abs(conditional_risk(model, shape) - validation_risk).mean())
        history.append(dict(update=update, validation_mae=mae, **(scores or {})))
        if best is None or mae < best["validation_mae"]:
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
        scores = refine_spn_step(model, optimizer, batch, conditioning_indices=DECISIONS, target_index=EVENT,
                                 conditional_weight=0.0, gaussian_floors=floors,
                                 gradient_clip_norm=policy["gradient_clip_norm"])
        if update % policy["validation_interval"] == 0 or update == policy["updates"]:
            validate(update, dict(joint_nll=scores["joint_nll"]))
    model.load_state_dict(best_state)
    return best, history


def fit_run(train_dir, val_dir, days: int, out, trial: int = 0, *, subsample=20000, min_instances_fraction=0.1,
            threshold=0.3, n_clusters=2, uncertainty="hourly", policy=TRAINING) -> dict:
    """Learn a shallow structure on a subsample, refine on all DAYS days, write risk.csv and fit.json."""
    train_dir, val_dir, out = str(train_dir), str(val_dir), Path(out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, batteries, solars = load_rows(train_dir, training_days(train_dir, days, trial), uncertainty)
    val_rows, val_batteries, val_solars = load_rows(val_dir, uncertainty=uncertainty)
    assert (batteries, solars) == (val_batteries, val_solars), "pools must share the design grid"
    shape = (len(batteries), len(solars))

    started = time.perf_counter()
    model, configuration = learn_structure(rows, shape, subsample=subsample,
                                           min_instances_fraction=min_instances_fraction, threshold=threshold,
                                           n_clusters=n_clusters, seed=trial)
    structure_seconds = time.perf_counter() - started
    structure = structure_summary(model)
    model.to(device)
    admission = validate_refinement_spn(model, feature_count=rows.shape[1])
    initial_risk = conditional_risk(model, shape)
    started = time.perf_counter()
    best, history = refine(model, rows.to(device), empirical_risk(val_rows, shape), shape, _floors(uncertainty),
                           policy=policy)
    refine_seconds = time.perf_counter() - started

    out.mkdir(parents=True, exist_ok=True)
    risk = conditional_risk(model, shape)
    b, s = np.meshgrid(list(batteries), list(solars), indexing="ij")
    pd.DataFrame({"battery_option_id": b.ravel(), "solar_option_id": s.ravel(), "tpm_p": risk.ravel()}).to_csv(
        out / "risk.csv", index=False)
    record = dict(train_dir=train_dir, val_dir=val_dir, days=days, rows=len(rows), trial=trial,
                  uncertainty=uncertainty, device=device, subsample=min(subsample, len(rows)),
                  min_instances_fraction=min_instances_fraction, learn_spn=configuration, structure=structure,
                  parameters=sum(p.numel() for p in model.parameters()),
                  admission=admission, structure_seconds=structure_seconds, refine_seconds=refine_seconds,
                  structure_only_validation_mae=float(np.abs(initial_risk - empirical_risk(val_rows, shape)).mean()),
                  policy=dict(policy), selected=best, history=history)
    (out / "fit.json").write_text(json.dumps(record, indent=1))
    print(f"S1 days={days} trial={trial} {configuration} structure={structure_seconds:.0f}s "
          f"refine={refine_seconds:.0f}s nodes={structure['nodes']} depth={structure['max_depth']} "
          f"y~design={structure['y_depends_on_decisions']} selected={best}")
    return record
