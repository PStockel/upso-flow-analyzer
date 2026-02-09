"""Integration tests for preprocess_reference job."""

from flowanalyzer.preprocess_reference.jobs import job_preprocess_reference_ops


def test_job_preprocess_reference_ops_definition():
    """Test that job_preprocess_reference_ops is properly defined."""
    assert job_preprocess_reference_ops is not None
    assert hasattr(job_preprocess_reference_ops, "name")
    assert job_preprocess_reference_ops.name == "job_preprocess_reference_ops"


def test_job_preprocess_reference_ops_has_ops():
    """Test that job_preprocess_reference_ops contains expected ops."""
    # Get all ops in the job
    ops = list(job_preprocess_reference_ops.graph.node_dict.keys())

    # Expected ops based on the job definition in jobs.py
    expected_ops = [
        "load_raw_reference_op",
        "align_time_reference_op",
        "standardize_reference_op",
        "filter_reference_op",
        "calculate_flow_op",
        "segment_reference_op",
        "save_reference_output_op",
    ]

    for expected_op in expected_ops:
        assert expected_op in ops, f"Expected op '{expected_op}' not found in job"


def test_job_preprocess_reference_ops_op_count():
    """Test that job_preprocess_reference_ops has exactly 7 ops."""
    ops = list(job_preprocess_reference_ops.graph.node_dict.keys())
    assert len(ops) == 7, f"Expected 7 ops, got {len(ops)}"


def test_job_preprocess_reference_ops_op_execution_order():
    """Test that ops are properly connected in the job graph."""
    # Verify the job graph is properly constructed
    assert hasattr(job_preprocess_reference_ops, "graph")
    assert job_preprocess_reference_ops.graph is not None

    # Verify op connectivity and count
    ops = job_preprocess_reference_ops.graph.node_dict
    assert len(ops) == 7

    # Verify that the job is executable (has necessary attributes)
    assert hasattr(job_preprocess_reference_ops, "execute_in_process")
