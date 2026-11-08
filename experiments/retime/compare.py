"""Re-time analysis (8 Nov): every TPM solve with and without the group cuts under the protocol (3,600 s, 8 threads, one
thread per physical core, AMD EPYC 7742), and the re-timed solves with cuts against the canonical decisions.
  compare.py  -> data/retime/tpm_compare.csv (one row per fit and level) and a summary per campaign
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path("data/retime")
TPM = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/campaign",
       "rts24-dc": "data/case_b/rts24-864/campaign-w10", "rts24-ac": "data/case_b/rts24-864/ac/campaign"}


def plan(r):
    m = (r or {}).get("milp") or {}
    return json.dumps(m.get("plan") or ([m["battery_option_id"], m["solar_option_id"]] if m else None), sort_keys=True)


rows = []
for case, root in TPM.items():
    for f in sorted((OUT / "tpm-cuts" / case).glob("days-*/trial-*/*.json")):
        rel = f.relative_to(OUT / "tpm-cuts" / case)
        g = OUT / "tpm-nocuts" / case / rel
        if not g.exists():
            continue
        cut, plain = json.loads(f.read_text()), json.loads(g.read_text())
        canon_path = Path(root) / rel
        canon = json.loads(canon_path.read_text()) if canon_path.exists() else None
        rows.append(dict(campaign=case, days=int(rel.parts[0][5:]), trial=int(rel.parts[1][6:]), name=rel.stem,
                         level="eps" if "eps" in rel.stem else "margin", cuts_status=cut["status"], nocuts_status=plain["status"],
                         cuts_seconds=cut["solve_seconds"], nocuts_seconds=plain["solve_seconds"],
                         same_plan=plan(cut) == plan(plain), reproduces_canonical=None if canon is None else plan(cut) == plan(canon)))
d = pd.DataFrame(rows)
d.to_csv(OUT / "tpm_compare.csv", index=False)
pd.set_option("display.width", 200)
print(d.groupby(["campaign", "level"]).agg(
    solves=("trial", "size"), same_plan=("same_plan", "mean"), canonical=("reproduces_canonical", "mean"),
    cuts_limit=("cuts_status", lambda s: (s == 9).sum()), nocuts_limit=("nocuts_status", lambda s: (s == 9).sum()),
    cuts_median=("cuts_seconds", "median"), nocuts_median=("nocuts_seconds", "median"),
    cuts_max=("cuts_seconds", "max"), nocuts_max=("nocuts_seconds", "max")).round(3).to_string())
diff = d[~d.same_plan | (d.reproduces_canonical == False)]  # noqa: E712
print(f"\n{len(diff)} solves where the plans differ (cuts vs no cuts, or cuts vs canonical):")
print(diff.to_string())
