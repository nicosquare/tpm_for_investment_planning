"""Case A expected unmet energy from the TPM's uncertainty marginal (30 Oct; exploratory, kept only if it helps the
TPM-vs-classifier discussion). Question: is the fitted TPM, with the design and the event marginalized out, a better
scenario model for an expectation in the objective than the K training days themselves?
For each campaign fit (data/fits/sweep-6h-k128-pool10k, 6-hour blocks, C = 128) and trial 0-9:
  empirical  mean unmet energy of every design over the K training days (the SAA-style estimate)
  tpm        N = 4,000 days drawn from p(U) = sum_c pi_c prod_j N(u_j; mu_cj, sigma_cj) (the fit's mixture weights and
             Gaussian leaves), each turned into hourly profiles by its nearest training day (standardized block space)
             rescaled block by block (load to the drawn load, the per-kW PV profile by the drawn/analog GHI ratio),
             then simulated for every design
  truth      mean unmet energy over the 20,000 reference days
The simulator is the PV self-consumption controller of case_a.saa_milp (checked against the pool's unmet energy).
Objective: installed cost + lambda x E[unmet kWh per day], lambda = VOLL x 7,300 days (20 years), VOLL 1 / 3 / 10 $/kWh.
  expectation.py check   simulator against the training pool
  expectation.py run     -> OUT/estimates.csv (K, trial, method, design, estimate) and OUT/truth.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from tpm_for_investment_planning.case_a.model import training_days
from tpm_for_investment_planning.case_a.saa_milp import instance

CAMPAIGN, TRAIN, REF = Path("data/fits/sweep-6h-k128-pool10k"), "data/studies/train-s13-10k", "data/studies/reference"
OUT = CAMPAIGN / "expectation"
DAYS, TRIALS, N, BLOCK = (50, 100, 200, 500, 1000, 2000), range(10), 4000, 6
VOLL, HORIZON_DAYS = (1.0, 3.0, 10.0), 7300


def inputs(study, ids=None):
    """Hourly load (kW), per-kW PV profile and GHI (kWh/m2) of each day, one row per sample id (sorted, or ids' order)."""
    cols = ["sample_id", "solar_capacity_kw"] + [f"{c}_{h}" for c in ("load", "pv_generation", "ghi") for h in range(24)]
    t = ds.dataset(f"{study}/shards", format="parquet").to_table(
        columns=cols, filter=ds.field("configuration_index") == 0).to_pandas().set_index("sample_id").sort_index()
    if ids is not None:
        t = t.loc[list(ids)]
    get = lambda c: t[[f"{c}_{h}" for h in range(24)]].to_numpy()
    return get("load"), get("pv_generation") / t.solar_capacity_kw.to_numpy()[:, None], get("ghi") / 1000.0


def simulate(load, pv, inst):
    """Unmet energy (kWh) of every day and design, shape (days, batteries, solars)."""
    b, s, eta, cap = inst["batteries"], inst["solars"], inst["eta"], inst["cap"]
    E = np.array([o["capacity_kwh"] for o in b])[None, :, None]
    Pc = np.array([o["max_charge_kw"] for o in b])[None, :, None]
    Pd = np.array([o["max_discharge_kw"] for o in b])[None, :, None]
    S = np.array([o["capacity_kw"] for o in s])[None, None, :]
    e = np.broadcast_to(0.5 * E, (len(load), len(b), len(s))).copy()
    unmet = np.zeros_like(e)
    for h in range(24):
        r = load[:, h, None, None] - pv[:, h, None, None] * S
        c = np.minimum(np.minimum(np.maximum(-r, 0), Pc), (E - e) / eta)
        d = np.minimum(np.minimum(np.maximum(r, 0), Pd), eta * e)
        unmet += np.maximum(0, np.maximum(r, 0) - d - cap)
        e = e + eta * c - d / eta
    return unmet


def blocks(load, ghi):
    """The TPM's uncertainty columns: GHI then load summed over 6-hour blocks."""
    return np.hstack([ghi.reshape(len(ghi), -1, BLOCK).sum(2), load.reshape(len(load), -1, BLOCK).sum(2)])


def tpm_days(fit, load, pv, ghi, n, rng):
    """n days drawn from the fit's uncertainty marginal, as hourly (load, per-kW PV) via rescaled nearest training days."""
    sd = torch.load(fit, map_location="cpu")
    w = torch.softmax(sd["logits"].reshape(-1), 0).double().numpy()
    gauss = sorted({int(k.split(".")[3]) for k in sd if k.endswith(".loc")})
    mu = np.stack([sd[f"inputs.inputs.inputs.{j}.loc"].reshape(-1).double().numpy() for j in gauss], 1)
    sigma = np.stack([sd[f"inputs.inputs.inputs.{j}.log_scale"].reshape(-1).double().exp().numpy() for j in gauss], 1)
    c = rng.choice(len(w), n, p=w / w.sum())
    u = np.maximum(rng.normal(mu[c], sigma[c]), 0)
    days = blocks(load, ghi)
    scale = days.std(0) + 1e-9
    nearest = np.argmin((((u[:, None, :] - days[None]) / scale) ** 2).sum(2), 1)
    k = days.shape[1] // 2
    ratio = lambda drawn, analog: np.where(analog > 1e-6, drawn / np.maximum(analog, 1e-6), 1.0)
    pv_scale = np.repeat(ratio(u[:, :k], days[nearest, :k]), BLOCK, 1)
    load_scale = np.repeat(ratio(u[:, k:], days[nearest, k:]), BLOCK, 1)
    return load[nearest] * load_scale, pv[nearest] * pv_scale


def check():
    inst = instance(TRAIN)
    ids = training_days(TRAIN, 200, 0)
    load, pv, _ = inputs(TRAIN, ids)
    sim = simulate(load, pv, inst)
    t = ds.dataset(f"{TRAIN}/shards", format="parquet").to_table(
        columns=["sample_id", "battery_option_id", "solar_option_id", "unmet_energy_kwh"],
        filter=ds.field("sample_id").isin(list(ids))).to_pandas()
    bi = {o["option_id"]: i for i, o in enumerate(inst["batteries"])}
    si = {o["option_id"]: i for i, o in enumerate(inst["solars"])}
    pos = {d: i for i, d in enumerate(ids)}
    mine = sim[t.sample_id.map(pos), t.battery_option_id.map(bi), t.solar_option_id.map(si)]
    err = np.abs(mine - t.unmet_energy_kwh.to_numpy())
    print(f"simulator vs pool on {len(t)} day-designs: max |error| {err.max():.2e} kWh, mean unmet {t.unmet_energy_kwh.mean():.3f}")
    assert err.max() < 1e-6 * max(1.0, t.unmet_energy_kwh.max()), "simulator does not reproduce the pool"


def design_frame(inst, values):
    b, s = np.meshgrid(range(len(inst["batteries"])), range(len(inst["solars"])), indexing="ij")
    return pd.DataFrame(dict(battery_option_id=[inst["batteries"][i]["option_id"] for i in b.ravel()],
                             solar_option_id=[inst["solars"][j]["option_id"] for j in s.ravel()],
                             cost=[inst["batteries"][i]["installed_cost"] + inst["solars"][j]["installed_cost"]
                                   for i, j in zip(b.ravel(), s.ravel())], estimate=values.ravel()))


def run():
    inst = instance(TRAIN)
    OUT.mkdir(exist_ok=True)
    if not (OUT / "truth.csv").exists():
        load, pv, _ = inputs(REF)
        total = sum(simulate(load[i:i + 2000], pv[i:i + 2000], inst).sum(0) for i in range(0, len(load), 2000))
        design_frame(inst, total / len(load)).to_csv(OUT / "truth.csv", index=False)
    truth = truth_values(inst)
    path, rows = OUT / "estimates.csv", []
    done = set(map(tuple, pd.read_csv(path)[["days", "trial"]].drop_duplicates().to_numpy())) if path.exists() else set()
    pool = inputs(TRAIN)
    sorted_ids = np.unique(ds.dataset(f"{TRAIN}/shards", format="parquet").to_table(
        columns=["sample_id"], filter=ds.field("configuration_index") == 0)["sample_id"].to_numpy())
    for k in DAYS:
        for t in TRIALS:
            if (k, t) in done:
                continue
            rows_k = np.searchsorted(sorted_ids, training_days(TRAIN, k, t))  # inputs() sorts by sample id
            load, pv, ghi = (a[rows_k] for a in pool)
            emp = simulate(load, pv, inst).mean(0)
            tpm = simulate(*tpm_days(CAMPAIGN / f"days-{k}/trial-{t}/model.pt", load, pv, ghi, N,
                                     np.random.default_rng(t)), inst).mean(0)
            for method, v in (("empirical", emp), ("tpm", tpm)):
                rows.append(design_frame(inst, v).assign(days=k, trial=t, method=method))
            print(k, t, f"MAE empirical {np.abs(emp - truth).mean():.3f} tpm {np.abs(tpm - truth).mean():.3f}",
                  flush=True)
            pd.concat(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            rows = []


def truth_values(inst):
    t = pd.read_csv(OUT / "truth.csv")
    return t.estimate.to_numpy().reshape(len(inst["batteries"]), len(inst["solars"]))


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
