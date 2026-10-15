"""Sweep jobs are claimed once and released only when unfinished."""

from tpm_for_investment_planning.case_a.sweep import claim, job_dirs, release_unfinished


def test_claims_are_exclusive_and_only_unfinished_claims_are_released(tmp_path):
    jobs = job_dirs(tmp_path, [200, 50], [0, 1])
    assert [j.relative_to(tmp_path).as_posix() for j in jobs][:2] == ["days-50/trial-0", "days-50/trial-1"]

    assert claim(jobs[0], "gpu-a") and not claim(jobs[0], "gpu-b")
    assert claim(jobs[1], "gpu-b") and claim(jobs[2], "gpu-a")
    (jobs[2] / "fit.json").write_text("{}")

    release_unfinished(jobs, "gpu-a")  # gpu-a died: its unfinished job is freed, its finished one kept
    assert not (jobs[0] / "claim").exists()
    assert (jobs[1] / "claim").exists() and (jobs[2] / "claim").exists()

    release_unfinished(jobs)  # relaunch: every unfinished claim is freed
    assert not (jobs[1] / "claim").exists() and (jobs[2] / "claim").exists()
