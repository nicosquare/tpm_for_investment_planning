"""Compute resources for the experiment pipelines (experiments/): CPU-core pinning, single-threaded math libraries, and
the GPU for the next fit. Replaces the per-script ``taskset`` lines and ``data/case_b/ac/pick_gpu.py``.

On shared machines every process keeps to the cores it is given; numerical libraries run single-threaded unless a
stage says otherwise (solver threads are set per solve)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def cores(spec: str | None) -> list[int] | None:
    """'70-72,75' -> [70, 71, 72, 75]; None or '' -> None (no pinning)."""
    if not spec:
        return None
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def run(command: list[str], *, cores_spec: str | None = None, gpu: str | None = None, log: str | Path | None = None,
        threads: int = 1) -> int:
    """Run ``command`` pinned to ``cores_spec`` (none: unpinned), with math libraries at ``threads`` threads and
    ``CUDA_VISIBLE_DEVICES`` = ``gpu`` ('' hides every GPU); output appended to ``log``. Returns the exit code."""
    env = dict(os.environ, **{v: str(threads) for v in THREAD_VARS})
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    pinned = cores(cores_spec)
    stream = open(log, "a") if log else None
    try:
        return subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT if stream else None,
                              preexec_fn=(lambda: os.sched_setaffinity(0, pinned)) if pinned else None).returncode
    finally:
        if stream:
            stream.close()


def _query(*args):
    out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    return [[f.strip() for f in line.split(",")] for line in out.strip().splitlines()]


def _owner(pid):
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None


def pick_gpu(min_free_mib: int = 8000, max_others_load: float = 50.0) -> str | None:
    """A GPU for the next fit, or None: at least ``min_free_mib`` free and either no other user's process, another
    user's load below ``max_others_load`` % averaged over 5 s (one reading catches short spikes), or already running
    one of my processes (whose own load would otherwise lock it out); fewest of my processes first, then least loaded."""
    try:
        samples = []
        for _ in range(5):
            samples.append({u: (int(used), int(free)) for u, used, free in _query("--query-gpu=uuid,utilization.gpu,memory.free")})
            time.sleep(1)
        apps = _query("--query-compute-apps=gpu_uuid,pid")
    except (OSError, subprocess.CalledProcessError):  # no nvidia-smi: CPU-only machine
        return None
    mine = Counter(u for u, pid in apps if _owner(pid) == os.getuid())
    others = {u for u, pid in apps if _owner(pid) != os.getuid()}
    load = {u: sum(s[u][0] for s in samples) / len(samples) for u in samples[0]}
    ok = [u for u in load if samples[-1][u][1] >= min_free_mib and (u not in others or load[u] < max_others_load or mine[u])]
    return min(ok, key=lambda u: (mine[u], load[u])) if ok else None


def wait_for_gpu(poll_seconds: int = 60, allow_cpu: bool = False) -> str:
    """Block until ``pick_gpu`` finds one; with ``allow_cpu`` and no GPU at all on the machine, return '' (CPU)."""
    while True:
        gpu = pick_gpu()
        if gpu:
            return gpu
        if allow_cpu and not _has_gpus():
            return ""
        time.sleep(poll_seconds)


def _has_gpus() -> bool:
    try:
        return bool(_query("--query-gpu=uuid"))
    except (OSError, subprocess.CalledProcessError):
        return False


def uv(*args: str) -> list[str]:
    """``uv run --all-groups case-a|case-b ...`` for the package CLIs, else ``uv run --all-groups python -W ignore ARGS``
    (a script path, or -c CODE)."""
    return ["uv", "run", "--all-groups", *(args if args[0].startswith("case-") else ("python", "-W", "ignore", *args))]


if __name__ == "__main__":  # python -m tpm_for_investment_planning.resources gpu: print a GPU or exit 1
    if sys.argv[1:] == ["gpu"]:
        g = pick_gpu()
        print(g or "")
        sys.exit(0 if g else 1)
