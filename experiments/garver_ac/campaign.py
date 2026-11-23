"""G1-AC campaign. Global protocol (8 Nov): TPM-AC trial t trains on the DC campaign's trial-t days (trial 0 the first K,
trial t a seed-t draw over the 6,938-day pool, as model.training_days), 30 trials at K 10-1,000, AC labels of every one
of those days (labels.py, merged by merge_labels.py) -> data/case_b/ac/protocol-fits/days-K/trial-T. The 21 Oct
campaign (trial 0 plus 30 draws from the first 1,000 days) stays in full-campaign/.
Former description: TPM-AC trained on AC labels of all 96 plans on the DC campaign's trial-0 days.

The DC campaign's trial 0 uses the first K days of the training pool (load seed 10), so the AC labels of the first
1,000 days (labels.py) give TPM-AC exactly the same days and plan coverage as TPM-DC and SAA-DC trial 0.
Subcommands (run from the repo root):
  status          contiguous labelled training days (all 96 plans), and whether the 100 validation days are complete
  fit K [T]       TPM-AC on trial T's K days (``positions``; C = 128, 6-hour uncertainty), checkpoint chosen on the AC
                  validation days -> data/case_b/ac/full-campaign/days-K/trial-T (its MILPs: pipeline.py milps)
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("data/case_b/ac")
OUT = ROOT / "protocol-fits"
POOL_DAYS = 6938  # training pool size (days in position order)
TAU, PLANS, SIZES = 0.01, 96, (10, 20, 50, 100, 200, 500, 1000)


def labels():
    return pd.concat(pd.read_csv(f) for f in glob.glob(str(ROOT / "full/shard-*.csv"))).drop_duplicates(["pool", "position", "config_index"])


def complete(table, pool):
    """Positions of a pool with all 96 plans labelled."""
    counts = table[table.pool == pool].groupby("position").config_index.nunique()
    return set(counts[counts == PLANS].index)


def status():
    table = labels()
    train, val = complete(table, "train"), complete(table, "val")
    contiguous = next(i for i in range(1001) if i not in train) if 0 in train else 0
    print(f"contiguous={contiguous} val_complete={int(len(val) == 100)} unresolved={int(table.unresolved_hours.sum())}")


def frame(table, pool, seed):
    from tpm_for_investment_planning.case_b import garver, model
    plans = garver.configurations()
    rows = []
    for position, group in table[table.pool == pool].groupby("position"):
        u = model._day_summaries(seed, position // 500, 500, "6h").iloc[position % 500].to_dict()
        for _, r in group.iterrows():
            # an unresolved hour (OPF never converged) counts as a failure day: conservative, and none so far
            rows.append(dict(position=position, config_index=int(r.config_index), **plans[int(r.config_index)],
                             failure=float(r.ac_ratio > TAU or r.unresolved_hours > 0), **u))
    return pd.DataFrame(rows)


def positions(days, trial):
    """Training days of a (days, trial) fit, the DC campaign's (model.training_days on the 6,938-day pool, whose days
    are in position order): trial 0 the first days, trial t a seed-t draw."""
    return list(range(days)) if trial == 0 else sorted(np.random.default_rng(trial).choice(POOL_DAYS, days, replace=False).tolist())


def fit(days, trial=0):
    import torch
    from tpm_for_investment_planning.case_b import garver, model
    out = OUT / f"days-{days}" / f"trial-{trial}"
    if (out / "fit.json").exists():
        return
    table = labels()
    chosen = positions(days, trial)
    val_days = complete(table, "val")
    assert set(chosen) <= complete(table, "train") and len(val_days) >= 6000, "labels incomplete"
    # checkpoint selection on every labelled validation day (8 Nov; 6,937 of the 6,938-day pool, as the DC fits): the
    # first 100 days used before are one winter, whose failure rates differ from the year's by about 0.16 per plan
    table_val = table[(table.pool == "val") & table.position.isin(val_days)]
    validation = frame(table_val, "val", 20).groupby("config_index").failure.mean().reindex(range(PLANS)).to_numpy()
    train = frame(table[(table.pool == "train") & table.position.isin(chosen)], "train", 10)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = model.rows_tensor(train).to(device)
    fitted, best, history = model.fit(rows, validation, components=128, uncertainty="6h")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(fitted.state_dict(), out / "model.pt")
    risk = model.conditional_risk(fitted)
    configs = garver.configurations()
    pd.DataFrame([{**c, "config_index": k, "tpm_p": p} for k, (c, p) in enumerate(zip(configs, risk))]).to_csv(out / "risk.csv", index=False)
    (out / "fit.json").write_text(json.dumps(dict(physics="ac", days=days, trial=trial, rows=len(rows), components=128, features="base",
                                                  uncertainty="6h", selection="mae", device=device, selected=best, history=history), indent=1))
    print(f"fit days={days} trial={trial}: {len(rows)} rows on {device}, selected {best}", flush=True)


if __name__ == "__main__":
    command, args = sys.argv[1], [int(a) for a in sys.argv[2:]]
    {"status": status, "fit": fit}[command](*args)
