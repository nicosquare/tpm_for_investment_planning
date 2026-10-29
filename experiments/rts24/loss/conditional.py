"""RTS-24 training-objective check (26 Oct): C = 128 mixture on the campaign's 1,000-day trials 0-4 with joint NLL
+ w x conditional NLL of failure given the plan (sp-tpm categorical_mixture_step, OEL PR #62); joint term kept whole.
  fit W T   -> conditional/w<W>/trial-T (as rts24.fit_run)
  score     error and decisions against the exact truth, with the w = 0 campaign fits (learned.score)
"""
import glob, sys
from pathlib import Path

from tpm_for_investment_planning.case_b import rts24
from learned import ROOT, score

OUT = ROOT / "conditional"

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "fit":
        w, t = float(sys.argv[2]), int(sys.argv[3])
        out = OUT / f"w{w:g}" / f"trial-{t}"
        if not (out / "fit.json").exists():
            meta = rts24.fit_run(ROOT / "train-s10", ROOT / "val-s20", 1000, out, trial=t, conditional_weight=w, candidates=rts24.CANDIDATES_DC)
            h = meta["selected"]
            print(out, h, round(meta["fit_seconds"]), flush=True)
    elif stage == "score":
        score(sorted(glob.glob(str(OUT / "*/trial-*"))) + sorted(glob.glob(str(ROOT / "campaign/days-1000/trial-[0-4]"))), OUT / "scores.csv")
