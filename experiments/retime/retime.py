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

OUT, EPS, LIMIT, THREADS = Path("data/retime"), (0.01, 0.05, 0.10), 3600.0, 8
TPM = {"case-a": "data/fits/sweep-6h-k128-pool10k", "garver-dc": "data/case_b/campaign",
       "garver-ac": "data/case_b/ac/tiebreak/ac", "rts24-dc": "data/case_b/rts24-864/campaign-w10",
       "rts24-ac": "data/case_b/rts24-864/ac/campaign"}
MARGIN, MARGIN_ALPHAS = ("case-a", "garver-dc", "rts24-dc"), (0.0025, 0.005, 0.0125, 0.025)
SAA = {"case-a": ["data/fits/sweep-6h-k128-pool10k/days-*/trial-*/saa-eps*.json", "data/fits/sweep-6h-k128-pool10k/days-*/trial-*/saa-f*.json"],
       "garver-dc": ["data/case_b/campaign/days-*/trial-*/saa-eps*.json", "data/case_b/conservative-saa/days-*/trial-*/saa-f*.json"],
       "rts24-dc": ["data/case_b/rts24-864/campaign/days-*/trial-*/saa-eps0.01.json"]}  # RTS-24: one job per trial


def recorded(path):
    try:
        return float(json.loads(Path(path).read_text()).get("solve_seconds") or 0)
    except (OSError, ValueError):
        return 0.0


def jobs():
    """(job id, method, campaign, source path, name, expected seconds), longest expected first."""
    out = []
    for method in ("tpm-cuts", "tpm-nocuts"):
        for case, root in TPM.items():
            for fit in sorted(glob.glob(f"{root}/days-*/trial-*/fit.json")):
                folder = Path(fit).parent
                names = [f"milp-eps{eps:g}" for eps in EPS]
                if case in MARGIN:  # the TPM with margin's stricter levels (experiments/margin/margin.py)
                    names += [f"milp-alpha{a:g}" for a in MARGIN_ALPHAS]
                for name in names:
                    out.append((f"{method}/{case}/{folder.parent.name}/{folder.name}/{name}", method, case, str(folder), name,
                                recorded(folder / f"{name}.json") * (4 if method == "tpm-nocuts" else 1)))
    for case, patterns in SAA.items():
        for pattern in patterns:
            for f in sorted(glob.glob(pattern)):
                p = Path(f)
                if case == "rts24-dc":
                    expected = sum(recorded(x) for x in p.parent.glob("saa*-eps*.json"))
                    out.append((f"saa/{case}/{p.parent.parent.name}/{p.parent.name}/trial", "saa", case, str(p), "trial", expected))
                else:
                    out.append((f"saa/{case}/{p.parent.parent.name}/{p.parent.name}/{p.stem}", "saa", case, str(p), p.stem, recorded(p)))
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
        alpha = float(name[7:]) if name.startswith("saa-eps") else (int(name[5:]) + 0.5) / k  # saa-f<count>: as conservative_saa.py
        return saa_milp.solve(load, pv, alpha, saa_milp.instance(train), time_limit=LIMIT, threads=THREADS)
    if case == "garver-dc":
        from tpm_for_investment_planning.case_b import saa
        from tpm_for_investment_planning.case_b.model import load_pool, saa_inputs, training_days
        loads, cf = saa_inputs(training_days(load_pool("data/case_b/train-s10"), k, t))
        alpha = float(name[7:]) if name.startswith("saa-eps") else (int(name[5:]) + 0.5) / k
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
