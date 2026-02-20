"""Integration test for autocalibration test job."""

from flowanalyzer.autocalibration.jobs import job_autocalibration_test_ops


def test_job_autocalibration_test_ops_exists() -> None:
    """Test that job_autocalibration_test_ops is defined."""
    assert job_autocalibration_test_ops is not None
    assert hasattr(job_autocalibration_test_ops, "execute_in_process")


def test_job_autocalibration_test_ops_name() -> None:
    """Test that job has correct name."""
    assert job_autocalibration_test_ops.name == "21_job_autocalibration_test_ops"
