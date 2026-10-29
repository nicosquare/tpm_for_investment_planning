"""RTS-24 learned-structure check (26 Oct): LearnSPN structures (case_b.learned) on the campaign's 1,000-day trials 0-4,
then joint MLE with the lowest-validation-error checkpoint; scored against the exact truth like capacity.py.
  fit NAME T    NAME in CONFIGS -> learned/NAME/trial-T (risk.csv, fit.json, model.pt)
  score         error against the exact truth for every learned fit (decisions by enumerating the model's risk)
Outcome: every structure ignores the plan (error 0.045, as a constant risk); see notes/runs.md.
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from tpm_for_investment_planning.case_b import garver, learned, rts24

ROOT, EPS = Path("data/case_b/rts24"), (0.01, 0.05, 0.10)
OUT = ROOT / "learned"
# min_instances_fraction, n_clusters: depth 6 / 3.1k parameters; depth 8 / 6.4k (C = 128 has about 6k); depth 7 / 23.6k
CONFIGS = {"f05-c32": (0.05, 32), "f02-c16": (0.02, 16), "f01-c32": (0.01, 32)}
BATCH = {"f01-c32": 16384}  # the default 65,536-row batch runs out of GPU memory


def score(folders, csv):
    """Error against the exact truth and decisions (enumerating the model's risk, as the MILP: cheapest plan with model
    risk <= eps, ties to the lowest model risk) for every fit folder; model name: the folder's parent (C128: campaign)."""
    from tpm_for_investment_planning.case_a.evaluate import wilson
    plans = garver.configurations(rts24.CANDIDATES_DC)
    truth = rts24.load_pool(ROOT / "truth-s0").groupby("config_index").failure.agg(["sum", "size"]).reindex(range(len(plans)))
    p = (truth["sum"] / truth["size"]).to_numpy()
    lohi = np.array([wilson(int(a), int(b)) for a, b in zip(truth["sum"], truth["size"])])
    cost = np.array([rts24.transition().cost(x) for x in plans])
    rows = []
    for folder in folders:
        if not Path(folder, "fit.json").exists():
            continue
        meta = json.loads(Path(folder, "fit.json").read_text())
        model_p = pd.read_csv(Path(folder, "risk.csv")).sort_values("config_index").tpm_p.to_numpy()
        row = dict(model="C128" if "campaign" in folder else Path(folder).parent.name, trial=int(folder.rsplit("-", 1)[1]),
                   mae=np.abs(model_p - p).mean(), min_model_p=model_p.min(), update=meta["selected"]["update"])
        for eps in EPS:
            ok = np.flatnonzero(model_p <= eps)
            i = ok[np.lexsort((model_p[ok], cost[ok]))[0]] if len(ok) else None
            row[f"eps{eps:g}"] = "no plan" if i is None else ("unsafe" if lohi[i, 0] > eps else ("indist." if lohi[i, 1] > eps else "safe"))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(csv, index=False)
    print(out.round(4).to_string(), flush=True)
    print(out.groupby("model")[["mae", "min_model_p", "update"]].median().round(4).to_string(), flush=True)
    return out


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "fit":
        from tpm_for_investment_planning.case_a.model import TRAINING
        name, t = sys.argv[2], int(sys.argv[3])
        out = OUT / name / f"trial-{t}"
        if not (out / "fit.json").exists():
            fraction, clusters = CONFIGS[name]
            policy = dict(TRAINING, batch_size=BATCH.get(name, TRAINING["batch_size"]))
            r = learned.fit_run(ROOT / "train-s10", ROOT / "val-s20", 1000, out, trial=t, min_instances_fraction=fraction,
                                n_clusters=clusters, policy=policy)
            print(out, r["structure"], r["parameters"], round(r["structure_only_validation_error"], 4), r["selected"]["update"],
                  round(r["selected"]["validation_error"], 4), round(r["structure_seconds"] + r["refine_seconds"]), flush=True)
    elif stage == "score":
        score(sorted(glob.glob(str(OUT / "*/trial-*"))) + sorted(glob.glob(str(ROOT / "campaign/days-1000/trial-[0-4]"))), OUT / "scores.csv")
