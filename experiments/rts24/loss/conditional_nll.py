"""Joint NLL per row on 200 validation days (all plans) of every C = 128 fit at 1,000 days: campaign (w = 0) and
conditional/w*; also the plan-and-weather part (joint minus the failure term). -> conditional/nll.csv"""
import glob, json
from pathlib import Path

import pandas as pd
import torch
from tpm import build_categorical_mixture

from tpm_for_investment_planning.case_b import model, rts24

ROOT = Path("data/case_b/rts24")
val = rts24.load_pool(ROOT / "val-s20")
rows = model.rows_tensor(val, sorted(val.day.unique())[:200], candidates=rts24.CANDIDATES_DC)
event, decisions = len(rts24.CANDIDATES_DC), tuple(range(len(rts24.CANDIDATES_DC)))
out = []
for folder in sorted(glob.glob(str(ROOT / "campaign/days-1000/trial-[0-4]"))) + sorted(glob.glob(str(ROOT / "conditional/w*/trial-*"))):
    meta = json.loads(Path(folder, "fit.json").read_text())
    m = build_categorical_mixture(model.model_config(128, uncertainty="6h", candidates=rts24.CANDIDATES_DC, widths=rts24.WIDTHS), device="cpu")
    m.load_state_dict(torch.load(Path(folder, "model.pt"), map_location="cpu"))
    with torch.no_grad():
        joint = -m.log_prob(rows).mean().item()
        conditional = -(m.log_prob(rows, observed=(*decisions, event)) - m.log_prob(rows, observed=decisions)).mean().item()
    out.append(dict(w=meta.get("conditional_weight", 0.0), trial=meta["trial"], joint_nll=joint, failure_nll=conditional,
                    rest_nll=joint - conditional))
out = pd.DataFrame(out)
out.to_csv(ROOT / "conditional/nll.csv", index=False)
print(out.round(3).to_string())
print(out.groupby("w")[["joint_nll", "failure_nll", "rest_nll"]].median().round(3).to_string())
