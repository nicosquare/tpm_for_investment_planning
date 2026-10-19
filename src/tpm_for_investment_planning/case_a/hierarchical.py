"""S2: a two-level mixture for Case A with structured hourly uncertainty, fitted by joint maximum likelihood.

    p(b, s, y, xi) = sum_k w_k Cat(b|k) Cat(s|k) Cat(y|k) prod_g q_kg(xi_g)
    q_kg(xi_g)     = sum_j v_kgj prod_{h in g} N(xi_h; mu_kgjh, sigma_kgjh)

The 48 hourly columns (24 GHI, 24 load) are split once into G groups by correlation
clustering; each group gets a small inner mixture (J components) inside every top component,
which represents correlated within-day shapes with few top components. Marginalizing xi
integrates every inner mixture to 1, so P(y | b, s) and the MILP use only the top level
(mixture weights and categorical tables), exactly as for sp-tpm's categorical mixture.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tpm import build_categorical_mixture, categorical_mixture_parameters, initialize_categorical_mixture

from .model import (
    BATTERY, EVENT, SOLAR, TRAINING, _floors, cosine_learning_rate, empirical_risk, load_rows, model_config,
    training_days,
)

FIRST_XI = 3  # columns 0..2 are battery, solar, event


def correlation_groups(rows: torch.Tensor, groups: int) -> list[list[int]]:
    """Cluster the uncertainty columns (absolute correlation, average linkage) into column-index groups."""
    xi = rows[:, FIRST_XI:].cpu().numpy()
    corr = np.nan_to_num(np.corrcoef(xi, rowvar=False))
    distance = squareform(1.0 - np.abs(corr), checks=False).clip(min=0.0)
    labels = fcluster(linkage(distance, method="average"), t=groups, criterion="maxclust")
    return [[FIRST_XI + i for i in np.flatnonzero(labels == g)] for g in np.unique(labels)]


class TwoLevelMixture(torch.nn.Module):
    def __init__(self, components: int, cardinalities: tuple[int, ...], groups: list[list[int]], inner: int,
                 floors: tuple[float, ...]):
        super().__init__()
        k = components
        self.groups, self.inner = groups, inner
        self.mixture_logits = torch.nn.Parameter(torch.zeros(k, dtype=torch.float64))
        self.category_logits = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, c, dtype=torch.float64)) for c in cardinalities])
        self.inner_logits = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, inner, dtype=torch.float64)) for _ in groups])
        self.loc = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, inner, len(g), dtype=torch.float64)) for g in groups])
        self.log_scale = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, inner, len(g), dtype=torch.float64)) for g in groups])
        self.log_floor = [torch.tensor([math.log(floors[c - FIRST_XI]) for c in g], dtype=torch.float64) for g in groups]

    def log_prob(self, rows: torch.Tensor, observed_xi: bool = True) -> torch.Tensor:
        terms = torch.log_softmax(self.mixture_logits, 0).expand(len(rows), -1)
        for column, logits in enumerate(self.category_logits):
            terms = terms + torch.log_softmax(logits, 1)[:, rows[:, column].long()].T
        if observed_xi:  # marginalized xi contributes log 1 = 0 in every component
            for g, columns in enumerate(self.groups):
                x = rows[:, columns][:, None, None, :]  # rows x 1 x 1 x |g|
                loc, log_scale = self.loc[g], self.log_scale[g]
                density = (-0.5 * ((x - loc) * torch.exp(-log_scale)) ** 2 - log_scale - 0.5 * math.log(2 * math.pi)).sum(-1)
                terms = terms + torch.logsumexp(torch.log_softmax(self.inner_logits[g], 1) + density, 2)
        return torch.logsumexp(terms, 1)

    def project(self):
        with torch.no_grad():
            for log_scale, floor in zip(self.log_scale, self.log_floor):
                log_scale.copy_(torch.maximum(log_scale, floor.to(log_scale.device)))

    def top_level_parameters(self) -> dict:
        """Same keys as sp-tpm's categorical_mixture_parameters for the decision/event part (MILP input)."""
        return dict(mixture_logits=self.mixture_logits, category_logits=list(self.category_logits))


def initialize(model: TwoLevelMixture, rows: torch.Tensor, components: int, shape, seed: int, policy) -> None:
    """Top level organized by design and event, inner mixtures seeded from each component's own uncertainty data.

    sp-tpm's Lloyd initialization runs on the rows with the uncertainty columns zeroed, so the top-level
    components cluster designs and events (on the full rows the 48 hourly columns would dominate and
    the components would follow weather regimes instead). Each row is then assigned to its most likely
    top component, and each (component, group) inner mixture starts at J of that component's rows with
    the group's spread as scale.
    """
    categorical_only = rows.clone()
    categorical_only[:, FIRST_XI:] = 0.0
    flat = build_categorical_mixture(model_config(components, shape, "hourly"), device=rows.device)
    initialize_categorical_mixture(flat, categorical_only, seed=seed, iterations=policy["lloyd_iterations"],
                                   pseudocount=policy["pseudocount"])
    p = categorical_mixture_parameters(flat)
    generator = torch.Generator(device=rows.device).manual_seed(seed)
    with torch.no_grad():
        model.mixture_logits.copy_(p["mixture_logits"])
        for target, source in zip(model.category_logits, p["category_logits"]):
            target.copy_(source)
        terms = torch.log_softmax(model.mixture_logits, 0).expand(len(rows), -1).clone()
        for column, logits in enumerate(model.category_logits):
            terms += torch.log_softmax(logits, 1)[:, rows[:, column].long()].T
        assignment = terms.argmax(1)
        for g, columns in enumerate(model.groups):
            values = rows[:, columns]
            spread = values.std(0).clamp(min=1e-6)
            for k in range(components):
                members = values[assignment == k]
                pool = members if len(members) else values
                pick = torch.randint(len(pool), (model.inner,), generator=generator, device=rows.device)
                model.loc[g][k].copy_(pool[pick])
                model.log_scale[g][k].copy_(torch.log(spread)[None, :].expand(model.inner, -1))
    model.project()


def conditional_risk(model: TwoLevelMixture, shape) -> np.ndarray:
    device = model.mixture_logits.device
    b, s = np.meshgrid(range(shape[0]), range(shape[1]), indexing="ij")
    panel = torch.zeros((b.size, FIRST_XI), dtype=torch.float64, device=device)
    panel[:, BATTERY] = torch.tensor(b.ravel(), dtype=torch.float64)
    panel[:, SOLAR] = torch.tensor(s.ravel(), dtype=torch.float64)
    with torch.no_grad():
        logw = torch.log_softmax(model.mixture_logits, 0)
        tb, ts, ty = (torch.log_softmax(t, 1) for t in model.category_logits)
        joint = logw[None, :] + tb[:, panel[:, BATTERY].long()].T + ts[:, panel[:, SOLAR].long()].T
        risk = torch.logsumexp(joint + ty[:, 1][None, :], 1) - torch.logsumexp(joint, 1)
    return risk.exp().cpu().numpy().reshape(shape)


def fit(rows, validation_risk, *, components, shape, groups, inner, policy=TRAINING):
    """Joint-MLE fit (Adam, per-update cosine LR); keeps the checkpoint with the lowest validation risk MAE."""
    torch.manual_seed(policy["seed"])
    model = TwoLevelMixture(components, (*shape, 2), correlation_groups(rows, groups), inner, _floors("hourly")).to(rows.device)
    model.log_floor = [f.to(rows.device) for f in model.log_floor]
    initialize(model, rows, components, shape, policy["seed"], policy)
    optimizer = torch.optim.Adam(model.parameters(), lr=policy["learning_rate"], betas=policy["betas"],
                                 eps=policy["adam_epsilon"])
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
        optimizer.zero_grad(set_to_none=True)
        for part in batch.split(policy["microbatch"]):
            (-model.log_prob(part).sum() / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), policy["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        model.project()
        if update % policy["validation_interval"] == 0 or update == policy["updates"]:
            validate(update)
    model.load_state_dict(best_state)
    return model, best, history


def fit_run(train_dir, val_dir, days: int, out, trial: int = 0, components: int = 128, groups: int = 6,
            inner: int = 4, policy=TRAINING) -> dict:
    """Same outputs as case_a.model.fit_run: risk.csv, fit.json, model.pt."""
    out = Path(out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, batteries, solars = load_rows(train_dir, training_days(train_dir, days, trial), "hourly")
    val_rows, _, _ = load_rows(val_dir, uncertainty="hourly")
    shape = (len(batteries), len(solars))
    started = time.perf_counter()
    model, best, history = fit(rows.to(device), empirical_risk(val_rows, shape), components=components, shape=shape,
                               groups=groups, inner=inner, policy=policy)
    seconds = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    b, s = np.meshgrid(list(batteries), list(solars), indexing="ij")
    pd.DataFrame({"battery_option_id": b.ravel(), "solar_option_id": s.ravel(),
                  "tpm_p": conditional_risk(model, shape).ravel()}).to_csv(out / "risk.csv", index=False)
    torch.save(model.state_dict(), out / "model.pt")
    meta = dict(structure="two-level", train_dir=str(train_dir), val_dir=str(val_dir), days=days, rows=len(rows),
                trial=trial, components=components, groups=[[int(c) - FIRST_XI for c in g] for g in model.groups],
                inner=inner, uncertainty="hourly", device=device, fit_seconds=seconds, selected=best, history=history)
    (out / "fit.json").write_text(json.dumps(meta, indent=1))
    return meta


# ---- S2+: three sum levels (top, group, sub-group) ----------------------------------------------------------


def correlation_tree(rows: torch.Tensor, groups: int, subgroups: int) -> list[list[list[int]]]:
    """Column groups from correlation clustering, each split again into up to SUBGROUPS sub-groups."""
    tree = []
    for columns in correlation_groups(rows, groups):
        if len(columns) <= 1 or subgroups <= 1:
            tree.append([columns])
            continue
        xi = rows[:, columns].cpu().numpy()
        corr = np.nan_to_num(np.corrcoef(xi, rowvar=False))
        distance = squareform(1.0 - np.abs(corr), checks=False).clip(min=0.0)
        labels = fcluster(linkage(distance, method="average"), t=min(subgroups, len(columns)), criterion="maxclust")
        tree.append([[columns[i] for i in np.flatnonzero(labels == s)] for s in np.unique(labels)])
    return tree


class ThreeLevelMixture(torch.nn.Module):
    """sum_k w_k Cat(b|k) Cat(s|k) Cat(y|k) prod_g sum_j v_kgj prod_s sum_l u_kgjsl prod_{h in gs} N(xi_h)."""

    def __init__(self, components: int, cardinalities, tree, inner: int, leaves: int, floors):
        super().__init__()
        k = components
        self.tree, self.inner, self.leaves = tree, inner, leaves
        self.mixture_logits = torch.nn.Parameter(torch.zeros(k, dtype=torch.float64))
        self.category_logits = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, c, dtype=torch.float64)) for c in cardinalities])
        self.inner_logits = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, inner, dtype=torch.float64)) for _ in tree])
        flat = [(g, s, cols) for g, subs in enumerate(tree) for s, cols in enumerate(subs)]
        self.flat = flat
        self.leaf_logits = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, inner, leaves, dtype=torch.float64)) for _ in flat])
        self.loc = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, inner, leaves, len(c), dtype=torch.float64)) for _, _, c in flat])
        self.log_scale = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(k, inner, leaves, len(c), dtype=torch.float64)) for _, _, c in flat])
        self.log_floor = [torch.tensor([math.log(floors[c - FIRST_XI]) for c in cols], dtype=torch.float64)
                          for _, _, cols in flat]

    def log_prob(self, rows: torch.Tensor, observed_xi: bool = True) -> torch.Tensor:
        terms = torch.log_softmax(self.mixture_logits, 0).expand(len(rows), -1)
        for column, logits in enumerate(self.category_logits):
            terms = terms + torch.log_softmax(logits, 1)[:, rows[:, column].long()].T
        if observed_xi:
            group_terms = [torch.log_softmax(logits, 1)[None] for logits in self.inner_logits]  # 1 x K x J
            for index, (g, _, columns) in enumerate(self.flat):
                x = rows[:, columns][:, None, None, None, :]  # rows x 1 x 1 x 1 x |gs|
                loc, log_scale = self.loc[index], self.log_scale[index]
                density = (-0.5 * ((x - loc) * torch.exp(-log_scale)) ** 2 - log_scale - 0.5 * math.log(2 * math.pi)).sum(-1)
                group_terms[g] = group_terms[g] + torch.logsumexp(torch.log_softmax(self.leaf_logits[index], 2) + density, 3)
            for g_term in group_terms:
                terms = terms + torch.logsumexp(g_term, 2)
        return torch.logsumexp(terms, 1)

    def project(self):
        with torch.no_grad():
            for log_scale, floor in zip(self.log_scale, self.log_floor):
                log_scale.copy_(torch.maximum(log_scale, floor.to(log_scale.device)))


def initialize_three(model: ThreeLevelMixture, rows, components, shape, seed, policy) -> None:
    """As initialize(): top level on design and event; level-2/3 components seeded from each component's rows."""
    categorical_only = rows.clone()
    categorical_only[:, FIRST_XI:] = 0.0
    flat = build_categorical_mixture(model_config(components, shape, "hourly"), device=rows.device)
    initialize_categorical_mixture(flat, categorical_only, seed=seed, iterations=policy["lloyd_iterations"],
                                   pseudocount=policy["pseudocount"])
    p = categorical_mixture_parameters(flat)
    generator = torch.Generator(device=rows.device).manual_seed(seed)
    with torch.no_grad():
        model.mixture_logits.copy_(p["mixture_logits"])
        for target, source in zip(model.category_logits, p["category_logits"]):
            target.copy_(source)
        terms = torch.log_softmax(model.mixture_logits, 0).expand(len(rows), -1).clone()
        for column, logits in enumerate(model.category_logits):
            terms += torch.log_softmax(logits, 1)[:, rows[:, column].long()].T
        assignment = terms.argmax(1)
        for index, (_, _, columns) in enumerate(model.flat):
            values = rows[:, columns]
            log_spread = torch.log(values.std(0).clamp(min=1e-6))
            for k in range(components):
                members = values[assignment == k]
                pool = members if len(members) else values
                pick = torch.randint(len(pool), (model.inner * model.leaves,), generator=generator, device=rows.device)
                model.loc[index][k].copy_(pool[pick].reshape(model.inner, model.leaves, -1))
                model.log_scale[index][k].copy_(log_spread.expand(model.inner, model.leaves, -1))
    model.project()


def fit_three(rows, validation_risk, *, components, shape, groups, subgroups, inner, leaves, policy=TRAINING):
    """Joint-MLE fit of the three-level mixture; same loop and checkpoint rule as fit()."""
    torch.manual_seed(policy["seed"])
    model = ThreeLevelMixture(components, (*shape, 2), correlation_tree(rows, groups, subgroups), inner, leaves,
                              _floors("hourly")).to(rows.device)
    model.log_floor = [f.to(rows.device) for f in model.log_floor]
    initialize_three(model, rows, components, shape, policy["seed"], policy)
    optimizer = torch.optim.Adam(model.parameters(), lr=policy["learning_rate"], betas=policy["betas"],
                                 eps=policy["adam_epsilon"])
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
        optimizer.zero_grad(set_to_none=True)
        for part in batch.split(policy["microbatch"]):
            (-model.log_prob(part).sum() / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), policy["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        model.project()
        if update % policy["validation_interval"] == 0 or update == policy["updates"]:
            validate(update)
    model.load_state_dict(best_state)
    return model, best, history


def fit_run_three(train_dir, val_dir, days: int, out, trial: int = 0, components: int = 256, groups: int = 6,
                  subgroups: int = 3, inner: int = 4, leaves: int = 4, policy=TRAINING) -> dict:
    out = Path(out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, batteries, solars = load_rows(train_dir, training_days(train_dir, days, trial), "hourly")
    val_rows, _, _ = load_rows(val_dir, uncertainty="hourly")
    shape = (len(batteries), len(solars))
    started = time.perf_counter()
    model, best, history = fit_three(rows.to(device), empirical_risk(val_rows, shape), components=components, shape=shape,
                                     groups=groups, subgroups=subgroups, inner=inner, leaves=leaves, policy=policy)
    seconds = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    b, s = np.meshgrid(list(batteries), list(solars), indexing="ij")
    pd.DataFrame({"battery_option_id": b.ravel(), "solar_option_id": s.ravel(),
                  "tpm_p": conditional_risk(model, shape).ravel()}).to_csv(out / "risk.csv", index=False)
    torch.save(model.state_dict(), out / "model.pt")
    meta = dict(structure="three-level", train_dir=str(train_dir), val_dir=str(val_dir), days=days, rows=len(rows),
                trial=trial, components=components, inner=inner, leaves=leaves, uncertainty="hourly", device=device,
                tree=[[[int(c) - FIRST_XI for c in sub] for sub in group] for group in model.tree],
                fit_seconds=seconds, selected=best, history=history)
    (out / "fit.json").write_text(json.dumps(meta, indent=1))
    return meta
