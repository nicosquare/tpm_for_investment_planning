"""Offline checks that the OEL submodule and sp-tpm resolve."""


def test_package_imports():
    import tpm_for_investment_planning  # noqa: F401


def test_oel_planning_and_sp_tpm_import():
    from open_energy_lab.planning import workflow
    from tpm.conditional_mio import attach_conditional_mio_pair

    assert callable(workflow.run_planning_study)
    assert callable(attach_conditional_mio_pair)
