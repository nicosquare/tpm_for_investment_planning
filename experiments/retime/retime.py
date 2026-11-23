"""Re-time every solve of the paper under one protocol (5 Nov): Gurobi 3,600 s, 8 threads, one thread per physical core,
the same machine type for every method (ciai CPU nodes, AMD EPYC 7742). Decisions are re-solved, not copied, so the
re-time also checks them. Methods:
  tpm-cuts     TPM MILP as the campaigns (group cuts, exact-risk check, tie-break in Case B)
  tpm-nocuts   the same without the group cuts, NumericFocus 3 (see experiments/nocuts/)
  saa          every SAA solve of the campaigns and of conservative SAA (Case A and Garver: one file per failure-day
               count; RTS-24: the campaign's conservative() per trial, which solves its counts and validates on K days)
Jobs are claimed through lock files, so any number of workers on any node share one queue (longest recorded first).
  retime.py work CPUS [big]  one worker pinned to CPUS (e.g. 2-9), until the queue is empty; only "big" workers take the
                             RTS-24 SAA trials with K >= 200 (14+ GB each; an allocation has 50 GB)
  retime.py status           jobs done / claimed / left per method and campaign
  retime.py release          drop claims without a result (after a worker died; run only when no worker runs)
Outputs: data/retime/<method>/<campaign>/days-K/trial-T/<name>.json, with host, cpus and wall seconds added.
"""
import glob, json, os, socket, sys, time
from pathlib import Path

OUT, EPS, LIMIT, THREADS = Path(os.environ.get("RETIME_OUT", "data/retime")), (0.01, 0.05, 0.10), 3600.0, 8
ONLY = set(filter(None, os.environ.get("RETIME_CASES", "").split(",")))  # e.g. case-a for the GEP repricing (23 Nov)
# Global protocol (notes/experiments.md 0.0, 6 Nov): K 10-1,000; TPM 30 trials; SAA and conservative SAA 30 trials up
# to K = 100, 5 from 200. Garver AC joins after its refit on the DC trial scenarios.
SIZES = (10, 20, 50, 100, 200, 500, 1000)
TPM = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/campaign",
       "rts24-dc": "data/case_b/rts24-864/campaign-w10", "rts24-ac": "data/case_b/rts24-864/ac/campaign",
       "garver-ac": "data/case_b/ac/protocol/ac", "garver-ac-dc": "data/case_b/ac/protocol/dc"}  # Garver AC: 8 Nov refit
# Garver AC sweeps eps 0.01-0.10 for TPM-AC and TPM-DC; after the group cuts were dropped (8 Nov) new cases, and the
# RTS-24 AC refit's remaining jobs, are solved without them only
EPS_OF = {"garver-ac": tuple(round(0.01 * i, 2) for i in range(1, 11)), "garver-ac-dc": tuple(round(0.01 * i, 2) for i in range(1, 11))}
NOCUTS_ONLY = ("garver-ac", "garver-ac-dc", "rts24-ac")
MARGIN, MARGIN_ALPHAS = ("case-a", "garver-dc", "rts24-dc", "rts24-ac", "garver-ac"), (0.0025, 0.005, 0.0125, 0.025)  # rts24-ac: 8 Nov (AC validation labels)
SAA = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/campaign", "rts24-dc": "data/case_b/rts24-864/campaign"}
SAA_EXTRA = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/conservative-saa"}  # saa-f<count>.json


def saa_trials(k):
    return range(30) if k <= 100 else range(5)


def counts(k):
    """Failure-day counts SAA and conservative SAA need at K: floor(alpha K) for alpha in {eps/4, eps/2, eps}."""
    import math
    return sorted({math.floor(f * e * k + 1e-9) for e in EPS for f in (0.25, 0.5, 1.0)})


def recorded_count(case, k, t, c):
    """Recorded solve seconds of the campaign's solve with c failure days (saa-eps or saa-f file), 0 if none."""
    import math
    for e in EPS:
        if math.floor(e * k + 1e-9) == c:
            r = recorded(f"{SAA[case]}/days-{k}/trial-{t}/saa-eps{e:g}.json")
            if r:
                return r
    return recorded(f"{SAA_EXTRA[case]}/days-{k}/trial-{t}/saa-f{c}.json")


def recorded(path):
    try:
        return float(json.loads(Path(path).read_text()).get("solve_seconds") or 0)
    except (OSError, ValueError):
        return 0.0


def jobs():
    """(job id, method, campaign, source path, name, expected seconds), longest expected first."""
    out = []
    for method in ("tpm-nocuts",):  # group cuts dropped (8 Nov); the tpm-cuts re-time is done and kept
        for case, root in TPM.items():
            for fit in sorted(glob.glob(f"{root}/days-*/trial-*/fit.json")):
                folder = Path(fit).parent
                if int(folder.parent.name[5:]) not in SIZES:
                    continue
                if method == "tpm-cuts" and case in NOCUTS_ONLY:
                    continue
                names = [f"milp-eps{eps:g}" for eps in EPS_OF.get(case, EPS)]
                if case in MARGIN:  # the TPM with margin's stricter levels (experiments/margin/margin.py)
                    names += [f"milp-alpha{a:g}" for a in MARGIN_ALPHAS]
                for name in names:
                    out.append((f"{method}/{case}/{folder.parent.name}/{folder.name}/{name}", method, case, str(folder), name,
                                recorded(folder / f"{name}.json") * (4 if method == "tpm-nocuts" else 1)))
    for case, root in SAA.items():
        for k in SIZES:
            for t in saa_trials(k):
                folder = f"{root}/days-{k}/trial-{t}"
                if case == "rts24-dc":  # one job per trial: the campaign's conservative() over the three eps
                    expected = sum(recorded(x) for x in Path(folder).glob("saa*-eps*.json")) or 3600.0 * (k >= 100)
                    out.append((f"saa/{case}/days-{k}/trial-{t}/trial", "saa", case, folder + "/x", "trial", expected))
                else:
                    for c in counts(k):
                        out.append((f"saa/{case}/days-{k}/trial-{t}/count-{c}", "saa", case, folder + "/x", f"count-{c}",
                                    recorded_count(case, k, t, c)))
    out = [j for j in out if not ONLY or j[2] in ONLY]
    return sorted(out, key=lambda j: -j[5])


def claim(job_id):
    lock = OUT / "claims" / (job_id.replace("/", "__") + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def solve_tpm(case, folder, name, cuts):
    eps = float(name.split("eps")[1] if "eps" in name else name.split("alpha")[1])
    if case == "case-a":
        from tpm_for_investment_planning.case_a.milp import solve
    else:
        from tpm_for_investment_planning.case_b.milp import solve
    return solve(folder, eps, threads=THREADS, time_limit=LIMIT, cuts=cuts, numeric_focus=0 if cuts else 3)


def solve_saa(case, source, name):
    import math
    p = Path(source)
    k, t = int(p.parent.parent.name[5:]), int(p.parent.name[6:])
    if case == "case-a":
        from tpm_for_investment_planning.case_a import saa_milp
        from tpm_for_investment_planning.case_a.model import training_days
        train = "data/studies/train-s13-10k"
        load, pv = saa_milp.scenario_inputs(train, training_days(train, k, t))
        alpha = (int(name[6:]) + 0.5) / k  # any alpha with floor(alpha K) = count, as conservative_saa.py
        return saa_milp.solve(load, pv, alpha, saa_milp.instance(train), time_limit=LIMIT, threads=THREADS)
    if case == "garver-dc":
        from tpm_for_investment_planning.case_b import saa
        from tpm_for_investment_planning.case_b.model import load_pool, saa_inputs, training_days
        loads, cf = saa_inputs(training_days(load_pool("data/case_b/train-s10"), k, t))
        alpha = (int(name[6:]) + 0.5) / k
        return saa.solve(loads, cf, alpha, time_limit=LIMIT, threads=THREADS)
    # rts24-dc: the campaign's SAA stage for one trial (experiments/rts24/campaign.py), at the protocol's budget
    import importlib.util
    import numpy as np
    from tpm_for_investment_planning.case_b import rts24, saa
    spec = importlib.util.spec_from_file_location("rts24_campaign", "experiments/rts24/campaign.py")
    c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
    net = rts24.transition()
    val_days = [(20, d) for chunk in range(4) for d in rts24.day_summaries(20, chunk).index]
    loads, avail = c.inputs(c.training_days(k, t), 10)
    pick = np.random.default_rng(1000 + t).choice(len(val_days), k, replace=False)
    val_loads, val_avail = c.inputs([val_days[i] for i in sorted(pick)], 20)
    solved, out = {}, {}
    for eps in EPS:
        r = saa.conservative(loads, None, val_loads, val_avail, eps, solved=solved, net=net, availability=avail,
                             threads=THREADS, time_limit=LIMIT)
        out[f"saa-eps{eps:g}"], out[f"saac-eps{eps:g}"] = solved[int(math.floor(eps * k + 1e-9))], r
    return out


def big(job_id):
    return job_id.startswith("saa/rts24-dc/") and int(job_id.split("/")[2][5:]) >= 200


def work(cpus, big_ok):
    host = socket.gethostname()
    queue = jobs()
    if big_ok:  # big workers start with the big jobs, so they are spread over the big workers
        queue = [j for j in queue if big(j[0])] + [j for j in queue if not big(j[0])]
    for job_id, method, case, source, name, _ in queue:
        if big(job_id) and not big_ok:
            continue
        path = OUT / (job_id + ".json")
        if path.exists() or not claim(job_id):
            continue
        started = time.perf_counter()
        r = solve_saa(case, source, name) if method == "saa" else solve_tpm(case, source, name, method == "tpm-cuts")
        r = dict(r, retime=dict(host=host, cpus=cpus, threads=THREADS, time_limit=LIMIT, wall_seconds=time.perf_counter() - started))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(r, indent=1, default=str))
        tmp.replace(path)
        print(f"{host} {job_id} status={r.get('status')} {r['retime']['wall_seconds']:.0f}s", flush=True)


def status():
    import collections
    done, claimed, total = collections.Counter(), collections.Counter(), collections.Counter()
    for job_id, method, case, *_ in jobs():
        key = (method, case)
        total[key] += 1
        done[key] += (OUT / (job_id + ".json")).exists()
        claimed[key] += (OUT / "claims" / (job_id.replace("/", "__") + ".lock")).exists()
    for key in sorted(total):
        print(f"{key[0]:11s} {key[1]:10s} done {done[key]:5d}  running {claimed[key] - done[key]:3d}  of {total[key]:5d}")


def release():
    for lock in (OUT / "claims").glob("*.lock"):
        if not (OUT / (lock.stem.replace("__", "/") + ".json")).exists():
            lock.unlink()
            print("released", lock.stem.replace("__", "/"))


if __name__ == "__main__":
    {"work": lambda: work(sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == "big"), "status": status,
     "release": release}[sys.argv[1]]()
