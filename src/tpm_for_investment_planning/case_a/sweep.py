"""TPM fit sweep over training sizes and trials on GPUs claimed as they free up.

The scheduler polls ``nvidia-smi`` and claims up to ``max_gpus`` GPUs that have
no compute process and almost no memory in use. Each claimed GPU gets one
long-lived worker that keeps it (CUDA context open) and runs fits back to back
until no job is left. Jobs are ``OUTPUT_DIR/days-N/trial-T`` folders claimed
atomically through a ``claim`` file holding the worker's GPU; ``fit.json``
marks a finished job, so an interrupted sweep can be relaunched.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

FREE_MEMORY_MIB = 500
CORES_PER_WORKER = 3
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def job_dirs(output_dir, days, trials) -> list[Path]:
    """Smallest training sizes first, so early results arrive soon."""
    return [Path(output_dir) / f"days-{d}" / f"trial-{t}" for d in sorted(days) for t in trials]


def free_gpus() -> list[str]:
    """UUIDs of GPUs with no compute process and less than FREE_MEMORY_MIB in use."""

    def query(*args):
        result = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        return [[field.strip() for field in line.split(",")] for line in result.stdout.strip().splitlines()]

    busy = {row[0] for row in query("--query-compute-apps=gpu_uuid") if row and row[0]}
    return [uuid for uuid, used in query("--query-gpu=uuid,memory.used") if uuid not in busy and int(used) < FREE_MEMORY_MIB]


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


def run_worker(train_dir, val_dir, output_dir, days, trials, components) -> None:
    """Inside one GPU worker: claim and fit jobs until none is left."""
    from .model import fit_run

    worker = os.environ["CUDA_VISIBLE_DEVICES"]
    for job in job_dirs(output_dir, days, trials):
        if claim(job, worker):
            fit_run(train_dir, val_dir, int(job.parent.name[5:]), job, int(job.name[6:]), components)


def run_sweep(train_dir, val_dir, output_dir, days, trials, components, *, max_gpus=3, cores=range(70, 79), poll_seconds=60):
    jobs = job_dirs(output_dir, days, trials)
    release_unfinished(jobs)  # a relaunch starts with no live worker
    log_dir = Path(output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cores = list(cores)
    workers: dict[str, tuple[subprocess.Popen, list[int]]] = {}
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
            for uuid in free_gpus()[: max_gpus - len(workers)]:
                worker_cores = [core for core in cores if core not in used_cores][:CORES_PER_WORKER]
                used_cores.update(worker_cores)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, **{name: "1" for name in THREAD_VARIABLES})
                command = ["taskset", "-c", ",".join(map(str, worker_cores)), sys.executable, "-m",
                           "tpm_for_investment_planning.case_a.cli", "sweep-worker", str(train_dir), str(val_dir),
                           str(output_dir), ",".join(map(str, days)), ",".join(map(str, trials)), str(components)]
                log = open(log_dir / f"worker-{uuid}.log", "a")
                workers[uuid] = (subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), worker_cores)
                print(f"{time.strftime('%H:%M:%S')} claimed {uuid} on cores {worker_cores}", flush=True)
        if not workers and not unclaimed:
            raise RuntimeError("claimed jobs have no result and no worker is alive")
        time.sleep(poll_seconds)
    print(f"{time.strftime('%H:%M:%S')} sweep complete: {len(jobs)} fits", flush=True)
