"""Core specs and pinned runs of the experiment pipelines."""
import os

from tpm_for_investment_planning import resources


def test_core_spec_and_pinned_run(tmp_path):
    assert resources.cores("70-72,75") == [70, 71, 72, 75] and resources.cores("") is None
    first = sorted(os.sched_getaffinity(0))[0]
    log = tmp_path / "out.log"
    code = resources.run(["python", "-c", "import os; print(sorted(os.sched_getaffinity(0)), os.environ['OMP_NUM_THREADS'])"],
                         cores_spec=str(first), log=log)
    assert code == 0 and log.read_text().strip() == f"[{first}] 1"


def test_uv_commands():
    assert resources.uv("case-b", "evaluate", "x") == ["uv", "run", "--all-groups", "case-b", "evaluate", "x"]
    assert resources.uv("experiments/a.py", "1")[3:] == ["python", "-W", "ignore", "experiments/a.py", "1"]
    assert resources.uv("-c", "print(1)")[3:] == ["python", "-W", "ignore", "-c", "print(1)"]
