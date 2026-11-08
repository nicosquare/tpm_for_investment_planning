"""Analysis of the protocol re-time (data/retime, 8 Nov): every re-solved decision against the campaign's, solve times
and time limits under the common budget (3,600 s, 8 threads, one thread per physical core, AMD EPYC 7742).
  analyze.py -> data/retime/analysis/{tpm.csv, saa.csv} and printed summaries
Decision of a solve: TPM, the MILP's plan (Case A: battery and solar option; Case B: corridor counts), also checked
against enumerating the fitted model; SAA, its plan; conservative SAA (RTS-24 trials), the chosen plan. "canonical" is
the campaign's file for the same fit or training scenarios (absent for the trials the protocol added).
"""
import glob, json, math
from pathlib import Path

import pandas as pd

from retime import SAA, SAA_EXTRA, TPM

OUT, EPS = Path("data/retime"), (0.01, 0.05, 0.10)
A = Path("data/retime/analysis")


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def plan(r):
    """A comparable plan key of a TPM, SAA or conservative-SAA result (None: no plan)."""
    if not r:
        return None
    m = r.get("milp") or r.get("choice") or r
    if m.get("plan"):
        return json.dumps(m["plan"], sort_keys=True)
    if m.get("battery_option_id"):
        return f"{m['battery_option_id']}+{m['solar_option_id']}"
    return None


def enum_ok(r):
    """Does the MILP's cost equal enumeration's (None when enumeration is not recorded)?"""
    e, m = r.get("enumerated"), r.get("milp")
    if "enumerated" not in r:
        return None
    if e is None:  # no plan meets eps under the model
        return m is None
    return m is not None and abs(m["cost"] - e["cost"]) < 0.5  # costs are whole numbers; the MILP reports them to ~1e-5


def tpm_rows():
    rows = []
    for f in glob.glob(str(OUT / "tpm-*/*/days-*/trial-*/*.json")):
        p = Path(f)
        method, case, k, t, name = p.parts[-5], p.parts[-4], int(p.parts[-3][5:]), int(p.parts[-2][6:]), p.stem
        r, c = load(f), load(Path(TPM[case]) / p.parts[-3] / p.parts[-2] / f"{name}.json")
        rows.append(dict(method=method, case=case, days=k, trial=t, name=name, status=r["status"], seconds=r["solve_seconds"],
                         plan=plan(r), enum_ok=enum_ok(r), canonical_status=c and c["status"],
                         canonical_seconds=c and c["solve_seconds"], canonical_plan=plan(c), canonical_exists=c is not None))
    return pd.DataFrame(rows)


def canonical_count(case, k, t, count):
    for e in EPS:
        if math.floor(e * k + 1e-9) == count:
            c = load(f"{SAA[case]}/days-{k}/trial-{t}/saa-eps{e:g}.json")
            if c:
                return c
    return load(f"{SAA_EXTRA[case]}/days-{k}/trial-{t}/saa-f{count}.json")


def saa_rows():
    rows = []
    for f in glob.glob(str(OUT / "saa/*/days-*/trial-*/*.json")):
        p = Path(f)
        case, k, t, name = p.parts[-4], int(p.parts[-3][5:]), int(p.parts[-2][6:]), p.stem
        r = load(f)
        if case == "rts24-dc":
            for eps in EPS:
                for kind in ("saa", "saac"):
                    key = f"{kind}-eps{eps:g}"
                    x, c = r[key], load(f"{SAA[case]}/days-{k}/trial-{t}/{key}.json")
                    rows.append(dict(method="saa" if kind == "saa" else "saa-c", case=case, days=k, trial=t, name=key,
                                     status=x.get("status"), seconds=x.get("solve_seconds"), plan=plan(x),
                                     canonical_status=c and c.get("status"), canonical_seconds=c and c.get("solve_seconds"),
                                     canonical_plan=plan(c), canonical_exists=c is not None))
        elif name.startswith("count-"):
            c = canonical_count(case, k, t, int(name[6:]))
            rows.append(dict(method="saa", case=case, days=k, trial=t, name=name, status=r["status"], seconds=r["solve_seconds"],
                             plan=plan(r), canonical_status=c and c["status"], canonical_seconds=c and c["solve_seconds"],
                             canonical_plan=plan(c), canonical_exists=c is not None))
    return pd.DataFrame(rows)


def compare(d):
    both = d[d.canonical_exists]
    same = both.plan.fillna("none") == both.canonical_plan.fillna("none")
    diff = both[~same]
    why = pd.Series("both optimal, other plan", index=diff.index)
    why[(diff.status == 9) & (diff.canonical_status != 9)] = "re-time at the limit"
    why[(diff.status != 9) & (diff.canonical_status == 9)] = "campaign at the limit"
    why[(diff.status == 9) & (diff.canonical_status == 9)] = "both at the limit"
    return same, why


if __name__ == "__main__":
    A.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    for label, d in (("tpm", tpm_rows()), ("saa", saa_rows())):
        d.to_csv(A / f"{label}.csv", index=False)
        same, why = compare(d)
        d["same_plan"] = same.reindex(d.index)
        g = d.groupby(["method", "case"])
        summary = pd.DataFrame({"solves": g.size(), "with canonical": g.canonical_exists.sum(),
                                "same plan": g.same_plan.apply(lambda s: s.dropna().astype(bool).sum()),
                                "at limit": g.status.apply(lambda s: (s == 9).sum()),
                                "canonical at limit": g.canonical_status.apply(lambda s: (s == 9).sum()),
                                "median s": g.seconds.median().round(1), "max s": g.seconds.max().round(0)})
        if "enum_ok" in d:
            summary["matches enumeration"] = g.enum_ok.apply(lambda s: f"{int(s.dropna().astype(bool).sum())}/{s.notna().sum()}")
        print(f"\n== {label}\n{summary.to_string()}")
        print(f"differences by cause:\n{why.groupby([d.loc[why.index, 'method'], d.loc[why.index, 'case'], why]).size().to_string()}")
