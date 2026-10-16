"""Case A fixed-structure TPM: a categorical/Gaussian mixture fitted by joint MLE.

Recipe from tpm_for_sp (newsvendor_tpm/training.py, fit_profit50_rows): one sum
over K products with one leaf per column, Lloyd initialization, Adam with a
per-update cosine learning rate, and the checkpoint with the lowest validation
error kept. Columns: battery option, solar option, event y (categorical), daily
GHI and daily site load (Gaussian; the day's uncertainty summary).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch
from tpm import (
    CategoricalMixtureConfig,
    build_categorical_mixture,
    categorical_mixture_step,
    initialize_categorical_mixture,
)

HORIZON_STEPS = 24
BATTERY, SOLAR, EVENT, GHI, LOAD = range(5)

TRAINING = dict(
    updates=1000,
    batch_size=65536,
    microbatch=65536,
    learning_rate=0.003,
    learning_rate_floor=1e-5,
    betas=(0.8, 0.998),
    adam_epsilon=7.071067811865475e-9,
    gradient_clip_norm=10.0,
    validation_interval=25,
    lloyd_iterations=20,
    pseudocount=0.5,
    seed=0,
)


def option_index(option_ids) -> dict[str, int]:
    """Option id -> category index, ordered by the unit count in the id."""
    return {o: i for i, o in enumerate(sorted(set(option_ids), key=lambda o: int(o.split("-")[1])))}


def load_rows(study_dir: str | Path, sample_ids=None):
    """Rows [battery, solar, y, daily GHI kWh/m2, daily load kWh] and the option indices."""
    study_dir = Path(study_dir)
    event = json.loads((study_dir / "manifest.json").read_text())["metadata"]["active_event_target"]
    columns = ["sample_id", "battery_option_id", "solar_option_id", event]
    columns += [f"ghi_{t}" for t in range(HORIZON_STEPS)] + [f"load_{t}" for t in range(HORIZON_STEPS)]
    table = ds.dataset(study_dir / "shards", format="parquet").to_table(columns=columns).to_pandas()
    if sample_ids is not None:
        table = table[table.sample_id.isin(set(sample_ids))]
    batteries, solars = option_index(table.battery_option_id), option_index(table.solar_option_id)
    rows = np.column_stack(
        [
            table.battery_option_id.map(batteries),
            table.solar_option_id.map(solars),
            table[event],
            table[[f"ghi_{t}" for t in range(HORIZON_STEPS)]].sum(axis=1) / 1000.0,
            table[[f"load_{t}" for t in range(HORIZON_STEPS)]].sum(axis=1),
        ]
    ).astype(np.float64)
    return torch.from_numpy(rows), batteries, solars


def training_days(train_dir, days: int, trial: int) -> np.ndarray:
    """Sample ids a (days, trial) run uses: trial 0 the first days, trial t a seed-t draw.

    TPM fits and SAA decisions call this, so both see exactly the same days.
    """
    pool = np.unique(ds.dataset(f"{train_dir}/shards", format="parquet").to_table(columns=["sample_id"])["sample_id"])
    assert days <= len(pool), f"pool has {len(pool)} days"
    return pool[:days] if trial == 0 else np.random.default_rng(trial).choice(pool, days, replace=False)


def empirical_risk(rows: torch.Tensor, shape: tuple[int, int]) -> np.ndarray:
    """Per-configuration event frequency, shape (batteries, solars)."""
    r = rows.cpu().numpy()
    k = np.zeros(shape)
    n = np.zeros(shape)
    np.add.at(k, (r[:, BATTERY].astype(int), r[:, SOLAR].astype(int)), r[:, EVENT])
    np.add.at(n, (r[:, BATTERY].astype(int), r[:, SOLAR].astype(int)), 1)
    return k / n


def model_config(components: int, shape: tuple[int, int]) -> CategoricalMixtureConfig:
    # Gaussian floors at about 1% of each summary's range (GHI ~0-9 kWh/m2, load ~30-130 kWh).
    return CategoricalMixtureConfig(
        components, (BATTERY, SOLAR, EVENT), (*shape, 2), (GHI, LOAD), (0.09, 1.0)
    )


def conditional_risk(model, shape: tuple[int, int]) -> np.ndarray:
    """P(y = 1 | battery, solar) for every configuration, with the fitted denominator."""
    device = next(model.parameters()).device
    b, s = np.meshgrid(range(shape[0]), range(shape[1]), indexing="ij")
    panel = torch.zeros((b.size, 5), dtype=torch.float64, device=device)
    panel[:, BATTERY] = torch.tensor(b.ravel(), dtype=torch.float64)
    panel[:, SOLAR] = torch.tensor(s.ravel(), dtype=torch.float64)
    with torch.no_grad():
        denominator = model.log_prob(panel, observed=(BATTERY, SOLAR))
        panel[:, EVENT] = 1.0
        risk = (model.log_prob(panel, observed=(BATTERY, SOLAR, EVENT)) - denominator).exp()
    return risk.cpu().numpy().reshape(shape)


def cosine_learning_rate(update: int, policy: dict) -> float:
    span = policy["learning_rate"] - policy["learning_rate_floor"]
    return policy["learning_rate_floor"] + 0.5 * span * (
        1 + math.cos(math.pi * (update - 1) / (policy["updates"] - 1))
    )


def fit(rows, validation_risk, *, components, shape, policy=TRAINING):
    """Joint-MLE fit; keeps the checkpoint with the lowest validation risk MAE (earliest on ties)."""
    torch.manual_seed(policy["seed"])
    model = build_categorical_mixture(model_config(components, shape), device=rows.device)
    initialize_categorical_mixture(
        model, rows, seed=policy["seed"], iterations=policy["lloyd_iterations"], pseudocount=policy["pseudocount"]
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=policy["learning_rate"], betas=policy["betas"], eps=policy["adam_epsilon"]
    )
    generator = torch.Generator(device=rows.device).manual_seed(policy["seed"])
    history, best, best_state = [], None, None

    def validate(update):
        nonlocal best, best_state
        mae = float(np.abs(conditional_risk(model, shape) - validation_risk).mean())
        history.append(dict(update=update, validation_mae=mae))
        if best is None or mae < best["validation_mae"]:
            best = history[-1]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    validate(0)
    permutation, position = torch.randperm(len(rows), generator=generator, device=rows.device), 0
    for update in range(1, policy["updates"] + 1):
        if position >= len(rows):
            permutation, position = torch.randperm(len(rows), generator=generator, device=rows.device), 0
        batch = rows.index_select(0, permutation[position : position + policy["batch_size"]])
        position += policy["batch_size"]
        optimizer.param_groups[0]["lr"] = cosine_learning_rate(update, policy)
        model.train()
        categorical_mixture_step(
            model, optimizer, batch, microbatch=policy["microbatch"], gradient_clip_norm=policy["gradient_clip_norm"]
        )
        if update % policy["validation_interval"] == 0 or update == policy["updates"]:
            model.eval()
            validate(update)
    model.load_state_dict(best_state)
    return model, best, history


def fit_run(train_dir, val_dir, days: int, out, trial: int = 0, components: int = 128) -> None:
    """Fit on DAYS days of a training pool (trial 0: first days; t > 0: seeded draw), select on a validation pool.

    Writes risk.csv (per-configuration P(y=1 | x)), fit.json (selected checkpoint,
    history, timing) and model.pt (state dict).
    """
    train_dir, val_dir, out = str(train_dir), str(val_dir), Path(out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, batteries, solars = load_rows(train_dir, training_days(train_dir, days, trial))
    val_rows, val_batteries, val_solars = load_rows(val_dir)
    assert (batteries, solars) == (val_batteries, val_solars), "pools must share the design grid"
    shape = (len(batteries), len(solars))
    started = time.perf_counter()
    model, best, history = fit(
        rows.to(device), empirical_risk(val_rows, shape), components=components, shape=shape
    )
    seconds = time.perf_counter() - started

    out.mkdir(parents=True, exist_ok=True)
    risk = conditional_risk(model, shape)
    b, s = np.meshgrid(list(batteries), list(solars), indexing="ij")
    pd.DataFrame(
        {"battery_option_id": b.ravel(), "solar_option_id": s.ravel(), "tpm_p": risk.ravel()}
    ).to_csv(out / "risk.csv", index=False)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "fit.json").write_text(
        json.dumps(
            dict(train_dir=train_dir, val_dir=val_dir, days=days, rows=len(rows), trial=trial,
                 components=components, device=device, fit_seconds=seconds, selected=best, history=history),
            indent=1,
        )
    )
    print(f"days={days} trial={trial} K={components} rows={len(rows)} {device} {seconds:.1f}s selected={best}")

