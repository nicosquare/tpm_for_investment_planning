"""Fix probe (27 Oct): Garver TPM with joint NLL + 10 x NLL(failure | plan, the day's uncertainty), K 100 / 500,
trials 0-4 -> data/shift/fix/b/w10u/days-K/trial-t (the shift test then conditions these fits)."""
import sys
from pathlib import Path
from tpm_for_investment_planning.case_b import model
k, t = int(sys.argv[1]), int(sys.argv[2])
out = Path(f"data/shift/fix/b/w10u/days-{k}/trial-{t}")
if not (out / "fit.json").exists():
    meta = model.fit_run("data/case_b/train-s10", "data/case_b/val-s20", k, out, t, uncertainty="6h", conditional_weight=10.0,
                         condition_on_uncertainty=True)
    print(out, meta["selected"], round(meta["fit_seconds"]), flush=True)
