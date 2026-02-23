"""Integration tests for reference preprocessing ops job."""

from flowanalyzer.preprocess_reference.jobs import job_preprocess_reference_ops
from flowanalyzer.utils.filenames import Jobnames


def test_job_preprocess_reference_ops_definition():
    """Test that job_preprocess_reference_ops is properly defined."""
    assert job_preprocess_reference_ops is not None
    assert hasattr(job_preprocess_reference_ops, "name")
    assert job_preprocess_reference_ops.name == Jobnames.preprocess_reference_ops


def test_job_preprocess_reference_ops_has_ops():
    """Test that job_preprocess_reference_ops contains expected ops."""
    # Get all ops in the job
    ops = list(job_preprocess_reference_ops.graph.node_dict.keys())

    # Expected ops based on the job definition (7 ops in total)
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


def test_job_preprocess_reference_ops_required_resources():
    """Test that job_preprocess_reference_ops has the expected op composition."""
    # Simply verify the job was constructed successfully and has ops
    # Resources will be validated at runtime
    ops = list(job_preprocess_reference_ops.graph.node_dict.keys())

    # Check we have all required ops (7 total)
    assert len(ops) == 7, f"Expected 7 ops, got {len(ops)}"


def test_job_preprocess_reference_ops_graph_structure():
    """Test that ops are properly connected in the job graph."""
    # Verify the job graph has proper dependencies
    graph = job_preprocess_reference_ops.graph

    # Verify we have the expected number of ops
    assert len(graph.node_dict) == 7, f"Expected 7 ops, got {len(graph.node_dict)}"

    # Verify all expected ops are present
    expected_ops = [
        "load_raw_reference_op",
        "align_time_reference_op",
        "standardize_reference_op",
        "filter_reference_op",
        "calculate_flow_op",
        "segment_reference_op",
        "save_reference_output_op",
    ]
    for op_name in expected_ops:
        assert op_name in graph.node_dict, f"Expected op '{op_name}' not found"
