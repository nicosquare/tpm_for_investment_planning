"""Solve every TPM and SAA instance of the paper under one protocol: Gurobi with a 3,600 s limit and 8 threads, one
thread per physical core, the same machine type for every method (AMD EPYC 7742 in the paper). Run after each case's
pools, reference and fits stages (experiments/<case>/pipeline.py), and before its selection and scoring stages.

Jobs (K in 10-1,000):
  TPM   the exact-risk MILP of every fit, without group cuts (NumericFocus 3), at each eps -> FIT/milp-eps<eps>.json,
        and at the reliability margin's stricter levels eps/4 and eps/2 -> FIT/milp-alpha<alpha>.json
  SAA   GEP and Garver: one MILP per failure-day count floor(alpha K) that SAA or conservative SAA needs (alpha in
        eps/4, eps/2, eps) -> saa-eps<eps>.json where the count is floor(eps K), else saa-f<count>.json;
        RTS-24: plain and conservative SAA of a trial in one job -> saa-eps<eps>.json and saac-eps<eps>.json
Each result is written under the file name the selection and scoring stages read. Jobs are claimed through lock files,
so any number of workers on any number of nodes share one queue.

  solve.py work CPUS [big]  one worker pinned to CPUS (e.g. 0-7) until the queue is empty; only "big" workers take
                            the RTS-24 SAA trials with K >= 200 (14+ GB of memory each)
  solve.py status           jobs done / running / total per kind and case
  solve.py release          drop the claims of jobs without a result (after a worker died; only when none runs)
Set SOLVE_CASES (e.g. case-a,garver-dc) to restrict the queue to some cases.
"""
import glob, json, math, os, socket, sys, time
from pathlib import Path

CLAIMS, EPS, LIMIT, THREADS = Path("data/solve/claims"), (0.01, 0.05, 0.10), 3600.0, 8
ONLY = set(filter(None, os.environ.get("SOLVE_CASES", "").split(",")))
SIZES = (10, 20, 50, 100, 200, 500, 1000)
TPM = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/campaign",
       "rts24-dc": "data/case_b/rts24-864/campaign-w10", "rts24-ac": "data/case_b/rts24-864/ac/campaign",
       "garver-ac": "data/case_b/ac/protocol/ac", "garver-ac-dc": "data/case_b/ac/protocol/dc"}
PERCENT = tuple(round(0.01 * i, 2) for i in range(1, 11))  # every percent: Garver's eps sweep (Fig. 5)
EPS_OF = {"garver-ac": PERCENT, "garver-ac-dc": PERCENT}
SAA_EPS = {"garver-dc": PERCENT}
MARGIN, MARGIN_ALPHAS = ("case-a", "garver-dc", "rts24-dc", "rts24-ac", "garver-ac"), (0.0025, 0.005, 0.0125, 0.025)
SAA = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/campaign", "rts24-dc": "data/case_b/rts24-864/campaign"}
SAA_EXTRA = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/conservative-saa"}  # saa-f<count>.json


def saa_trials(k):
    return range(30) if k <= 100 else range(5)


def counts(case, k):
    """Failure-day counts SAA and conservative SAA need at K: floor(alpha K) for alpha in {eps/4, eps/2, eps}."""
    return sorted({math.floor(f * e * k + 1e-9) for e in SAA_EPS.get(case, EPS) for f in (0.25, 0.5, 1.0)})


def saa_targets(case, k, t, c):
    """Where the solve with c failure days is read: saa-eps<eps> for each eps with floor(eps K) = c, else saa-f<c>."""
    hits = [e for e in SAA_EPS.get(case, EPS) if math.floor(e * k + 1e-9) == c]
    folder = f"days-{k}/trial-{t}"
    return [Path(SAA[case]) / folder / f"saa-eps{e:g}.json" for e in hits] or [Path(SAA_EXTRA[case]) / folder / f"saa-f{c}.json"]


def jobs():
    """(job id, kind, case, source folder, name, target files)."""
    out = []
    for case, root in TPM.items():
        for fit in sorted(glob.glob(f"{root}/days-*/trial-*/fit.json")):
            folder = Path(fit).parent
            if int(folder.parent.name[5:]) not in SIZES:
                continue
            names = [f"milp-eps{eps:g}" for eps in EPS_OF.get(case, EPS)]
            if case in MARGIN:
                names += [f"milp-alpha{a:g}" for a in MARGIN_ALPHAS]
            for name in names:
                out.append((f"tpm/{case}/{folder.parent.name}/{folder.name}/{name}", "tpm", case, folder, name, [folder / f"{name}.json"]))
    for case, root in SAA.items():
        for k in SIZES:
            for t in saa_trials(k):
                folder = Path(root) / f"days-{k}/trial-{t}"
                if case == "rts24-dc":
                    targets = [folder / f"{p}-eps{e:g}.json" for e in EPS for p in ("saa", "saac")]
                    out.append((f"saa/{case}/days-{k}/trial-{t}", "saa", case, folder, "trial", targets))
                else:
                    for c in counts(case, k):
                        out.append((f"saa/{case}/days-{k}/trial-{t}/count-{c}", "saa", case, folder, f"count-{c}", saa_targets(case, k, t, c)))
    return [j for j in out if not ONLY or j[2] in ONLY]


def done(job):
    return all(p.exists() for p in job[5])


def claim(job_id):
    lock = CLAIMS / (job_id.replace("/", "__") + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def solve_tpm(case, folder, name):
    eps = float(name.split("eps")[1] if "eps" in name else name.split("alpha")[1])
    if case == "case-a":
        from tpm_for_investment_planning.case_a.milp import solve
    else:
        from tpm_for_investment_planning.case_b.milp import solve
    return {name: solve(folder, eps, threads=THREADS, time_limit=LIMIT, cuts=False, numeric_focus=3)}


def solve_saa(case, folder, name):
    k, t = int(folder.parent.name[5:]), int(folder.name[6:])
    if case == "case-a":
        from tpm_for_investment_planning.case_a import saa_milp
        from tpm_for_investment_planning.case_a.model import training_days
        train = "data/studies/train-s13-10k"
        load, pv = saa_milp.scenario_inputs(train, training_days(train, k, t))
        c = int(name[6:])  # any alpha with floor(alpha K) = c
        return {name: dict(saa_milp.solve(load, pv, (c + 0.5) / k, saa_milp.instance(train), time_limit=LIMIT, threads=THREADS), failure_days_allowed=c)}
    if case == "garver-dc":
        from tpm_for_investment_planning.case_b import saa
        from tpm_for_investment_planning.case_b.model import load_pool, saa_inputs, training_days
        loads, cf = saa_inputs(training_days(load_pool("data/case_b/train-s10"), k, t))
        c = int(name[6:])
        return {name: dict(saa.solve(loads, cf, (c + 0.5) / k, time_limit=LIMIT, threads=THREADS), failure_days_allowed=c)}
    # rts24-dc: plain and conservative SAA of one trial (the inputs of experiments/rts24/campaign.py)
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


def write(job, results, protocol):
    """Each target gets its result: TPM and RTS-24 by file stem, GEP/Garver SAA the count's single result."""
    single = next(iter(results.values())) if len(results) == 1 else None
    for target in job[5]:
        data = results.get(target.stem, single)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(data, protocol=protocol), indent=1, default=str))
        tmp.replace(target)


def big(job):
    return job[1] == "saa" and job[2] == "rts24-dc" and int(job[0].split("/")[2][5:]) >= 200


def work(cpus, big_ok):
    host = socket.gethostname()
    queue = jobs()
    if big_ok:  # big workers start with the big jobs, so those spread over the big workers
        queue = [j for j in queue if big(j)] + [j for j in queue if not big(j)]
    for job in queue:
        if (big(job) and not big_ok) or done(job) or not claim(job[0]):
            continue
        started = time.perf_counter()
        results = (solve_saa if job[1] == "saa" else solve_tpm)(job[2], job[3], job[4])
        protocol = dict(host=host, cpus=cpus, threads=THREADS, time_limit=LIMIT, wall_seconds=time.perf_counter() - started)
        write(job, results, protocol)
        print(f"{host} {job[0]} {protocol['wall_seconds']:.0f}s", flush=True)


def status():
    import collections
    finished, claimed, total = collections.Counter(), collections.Counter(), collections.Counter()
    for job in jobs():
        key = (job[1], job[2])
        total[key] += 1
        finished[key] += done(job)
        claimed[key] += (CLAIMS / (job[0].replace("/", "__") + ".lock")).exists() and not done(job)
    for key in sorted(total):
        print(f"{key[0]:4s} {key[1]:13s} done {finished[key]:5d}  running {claimed[key]:3d}  of {total[key]:5d}")


def release():
    finished = {j[0] for j in jobs() if done(j)}
    for lock in CLAIMS.glob("*.lock"):
        if lock.stem.replace("__", "/") not in finished:
            lock.unlink()
            print("released", lock.stem.replace("__", "/"))


if __name__ == "__main__":
    {"work": lambda: work(sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == "big"), "status": status,
     "release": release}[sys.argv[1]]()
