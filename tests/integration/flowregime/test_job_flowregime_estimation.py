"""Integration tests for flowregime estimation job."""

from flowanalyzer.flowregime.jobs import job_flowregime_estimation_ops
from flowanalyzer.utils.filenames import Jobnames


def test_job_flowregime_estimation_ops_definition():
    """Test that job is properly defined with correct name."""
    assert job_flowregime_estimation_ops is not None
    assert hasattr(job_flowregime_estimation_ops, "name")
    assert job_flowregime_estimation_ops.name == Jobnames.flowregime_estimation_ops


def test_job_flowregime_estimation_ops_has_expected_ops():
    """Test that job contains expected ops."""
    ops = list(job_flowregime_estimation_ops.graph.node_dict.keys())

    expected_ops = [
        "collect_datahandler_files_op",
        "extract_direct_signal_magnitudes_op",
    ]

    for expected_op in expected_ops:
        assert expected_op in ops, f"Expected op '{expected_op}' not found in job"


def test_job_flowregime_estimation_ops_has_two_ops():
    """Test that job contains exactly 2 ops."""
    ops = list(job_flowregime_estimation_ops.graph.node_dict.keys())
    assert len(ops) == 2, f"Expected 2 ops, got {len(ops)}: {ops}"


def test_job_flowregime_estimation_ops_has_description():
    """Test that job has a description."""
    assert job_flowregime_estimation_ops.description is not None
    assert len(job_flowregime_estimation_ops.description) > 0
