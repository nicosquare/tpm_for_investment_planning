"""Merge the Garver AC label shards (7 Nov) into data/case_b/ac/full/shard-merged.csv, one row per (pool, position, plan).
The 21 Oct shards (shard-0..2) were written with columns [..., date, config_index, ...]; rows appended to them on 6-7 Nov
by labels.py carry [..., config_index, date, ...] under that header, so in those rows the two are swapped back here.
Days both machines labelled (srv-01 forwards, cn-06 backwards, labels.py TAG) are kept once. The raw shards move to
full/raw/; campaign.py reads full/shard-*.csv, so it sees the merged file only. A later round (8 Nov: validation days)
merges the new shards into the existing merged file and files them under raw/<round>/.
"""
import sys
from pathlib import Path

import pandas as pd

from labels import JOBS  # noqa: E402  (run from experiments/garver_ac's parent with that folder on the path)

FULL = Path("data/case_b/ac/full")
COLUMNS = ["pool", "seed", "position", "config_index", "date", "ac_ratio", "unresolved_hours"]

frames = []
for f in sorted(FULL.glob("shard-*.csv")):
    t = pd.read_csv(f, dtype=str)
    swapped = ~t.config_index.str.fullmatch(r"\d+")  # a date in config_index: an appended row under the old header
    t.loc[swapped, ["config_index", "date"]] = t.loc[swapped, ["date", "config_index"]].to_numpy()
    frames.append(t[COLUMNS])
    print(f.name, len(t), "rows,", int(swapped.sum()), "swapped back")
t = pd.concat(frames)
t[["seed", "position", "config_index", "unresolved_hours"]] = t[["seed", "position", "config_index", "unresolved_hours"]].astype(int)
t["ac_ratio"] = t.ac_ratio.astype(float)
t = t.drop_duplicates(["pool", "position", "config_index"]).sort_values(["pool", "position", "config_index"])
per_day = t.groupby(["pool", "position"]).config_index.nunique()
need = {(p, q) for p, _, q in JOBS}
assert set(per_day.index) >= need and (per_day == 96).all(), "missing or incomplete days"
tmp = FULL / "merged.tmp"
t.to_csv(tmp, index=False)
raw = FULL / "raw" / (sys.argv[1] if len(sys.argv) > 1 else "")
raw.mkdir(parents=True, exist_ok=True)
for f in FULL.glob("shard-*.csv"):
    if f.name != "shard-merged.csv":
        f.rename(raw / f.name)
tmp.rename(FULL / "shard-merged.csv")
print(f"merged: {len(per_day)} days x 96 plans = {len(t)} rows ({len(need)} needed)")
