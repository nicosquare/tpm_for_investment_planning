"""Fit the Case A TPM on N days of a training pool, selecting on a validation pool.

Usage: case_a_fit.py TRAIN_DIR VAL_DIR DAYS OUTPUT_DIR [TRIAL [COMPONENTS]]
Trial 0 uses the first DAYS sample ids; trial t > 0 draws DAYS of the pool's
days with seed t. Writes risk.csv (per-configuration P(y=1 | x)), fit.json
(selected checkpoint, history, timing) and model.pt (state dict).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from tpm_for_investment_planning.case_a_tpm import conditional_risk, empirical_risk, fit, load_rows


def main() -> None:
    train_dir, val_dir, days, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    trial = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    components = int(sys.argv[6]) if len(sys.argv) > 6 else 128
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool = np.unique(ds.dataset(f"{train_dir}/shards", format="parquet").to_table(columns=["sample_id"])["sample_id"])
    assert days <= len(pool), f"pool has {len(pool)} days"
    sample_ids = pool[:days] if trial == 0 else np.random.default_rng(trial).choice(pool, days, replace=False)

    rows, batteries, solars = load_rows(train_dir, sample_ids)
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


if __name__ == "__main__":
    main()
