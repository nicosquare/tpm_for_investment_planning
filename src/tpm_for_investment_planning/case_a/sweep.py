"""TPM fit sweep over training sizes and trials on GPUs claimed as they free up.

The scheduler polls ``nvidia-smi`` and claims up to ``max_gpus`` GPUs whose
compute processes all belong to the current user (none from anyone else) and
that have at least ``MIN_FREE_MIB`` free. Each claimed GPU gets one
long-lived worker that keeps it (CUDA context open) and runs fits back to back
until no job is left. Jobs are ``OUTPUT_DIR/days-N/trial-T`` folders claimed
atomically through a ``claim`` file holding the worker's GPU; ``fit.json``
marks a finished job, so an interrupted sweep can be relaunched.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

MIN_FREE_MIB = 8000
CORES_PER_WORKER = 3
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def job_dirs(output_dir, days, trials) -> list[Path]:
    """Smallest training sizes first, so early results arrive soon."""
    return [Path(output_dir) / f"days-{d}" / f"trial-{t}" for d in sorted(days) for t in trials]


def free_gpus(max_utilization: int | None = None) -> list[str]:
    """UUIDs of GPUs with at least MIN_FREE_MIB free and used by no other user, or, with ``max_utilization``, used by
    others below that utilization (%)."""

    def query(*args):
        result = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        return [[field.strip() for field in line.split(",")] for line in result.stdout.strip().splitlines()]

    def owner(pid: str) -> int | None:
        try:
            return os.stat(f"/proc/{pid}").st_uid
        except OSError:  # not visible here: treat as another user's
            return None

    others = {uuid for uuid, pid in query("--query-compute-apps=gpu_uuid,pid") if owner(pid) != os.getuid()}
    return [uuid for uuid, free, used in query("--query-gpu=uuid,memory.free,utilization.gpu") if int(free) >= MIN_FREE_MIB
            and (uuid not in others or (max_utilization is not None and int(used) < max_utilization))]


def claim(job: Path, worker: str) -> bool:
    job.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(job / "claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(descriptor, worker.encode())
    os.close(descriptor)
    return True


def release_unfinished(jobs, worker: str | None = None) -> None:
    """Drop claims without a result: all of them, or only those of one dead worker."""
    for job in jobs:
        path = job / "claim"
        if path.exists() and not (job / "fit.json").exists() and (worker is None or path.read_text() == worker):
            path.unlink()


def run_worker(train_dir, val_dir, output_dir, days, trials, components, uncertainty="daily") -> None:
    """Inside one GPU worker: claim and fit jobs until none is left."""
    from .model import fit_run

    worker = os.environ["CUDA_VISIBLE_DEVICES"]
    for job in job_dirs(output_dir, days, trials):
        if claim(job, worker):
            fit_run(train_dir, val_dir, int(job.parent.name[5:]), job, int(job.name[6:]), components, uncertainty)


def run_sweep(train_dir, val_dir, output_dir, days, trials, components, *, max_gpus=3, cores=range(70, 79), poll_seconds=60,
              uncertainty="daily"):
    jobs = job_dirs(output_dir, days, trials)
    release_unfinished(jobs)  # a relaunch starts with no live worker
    log_dir = Path(output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cores = list(cores)
    workers: dict[str, tuple[subprocess.Popen, list[int]]] = {}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so `kill` runs the cleanup below
    try:
        _schedule(jobs, workers, train_dir, val_dir, output_dir, days, trials, components, max_gpus, cores, poll_seconds,
                  log_dir, uncertainty)
    finally:  # stopping the scheduler stops its GPU workers too (they would otherwise keep running)
        for process, _ in workers.values():
            if process.poll() is None:
                process.terminate()
    print(f"{time.strftime('%H:%M:%S')} sweep complete: {len(jobs)} fits", flush=True)


def _schedule(jobs, workers, train_dir, val_dir, output_dir, days, trials, components, max_gpus, cores, poll_seconds,
              log_dir, uncertainty):
    while not all((job / "fit.json").exists() for job in jobs):
        for uuid, (process, _) in list(workers.items()):
            if process.poll() is not None:
                if process.returncode != 0:
                    print(f"worker on {uuid} exited with {process.returncode}; releasing its job", flush=True)
                    release_unfinished(jobs, uuid)
                del workers[uuid]
        unclaimed = any(not (job / "claim").exists() for job in jobs)
        if unclaimed and len(workers) < max_gpus:
            used_cores = {core for _, worker_cores in workers.values() for core in worker_cores}
            for uuid in [uuid for uuid in free_gpus() if uuid not in workers][: max_gpus - len(workers)]:
                worker_cores = [core for core in cores if core not in used_cores][:CORES_PER_WORKER]
                used_cores.update(worker_cores)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, **{name: "1" for name in THREAD_VARIABLES})
                command = ["taskset", "-c", ",".join(map(str, worker_cores)), sys.executable, "-m",
                           "tpm_for_investment_planning.case_a.cli", "sweep-worker", str(train_dir), str(val_dir),
                           str(output_dir), ",".join(map(str, days)), ",".join(map(str, trials)), str(components), uncertainty]
                log = open(log_dir / f"worker-{uuid}.log", "a")
                workers[uuid] = (subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), worker_cores)
                print(f"{time.strftime('%H:%M:%S')} claimed {uuid} on cores {worker_cores}", flush=True)
        if not workers and not unclaimed:
            raise RuntimeError("claimed jobs have no result and no worker is alive")
        time.sleep(poll_seconds)
